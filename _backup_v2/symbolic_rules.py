import torch
import numpy as np
import config
from environment import WAITING, PLACED, capacities, occupied

NEG_INF = -1e9


def construct_state_tensor(state, step_in_window=0):
    """
    Constructs the state vector supplied to NeSy_RL:
    - Per patient: [is_waiting, is_placed, w_p/365, g_p1..g_pN/50]   (MAX_PATIENTS x (3+N))
      Patients that have not arrived (or have left) are all-zero, so future arrivals are not leaked.
    - Current bed capacities c_n(t) / B                                  (N)
    - 7-day expected capacity c_n + o_n (1 - e^(-7 mu)), / B             (N)
    - 7-day expected arrival volume lambda * 7 relative to total beds    (1)
    - Position inside the lookahead window                               (1)
    """
    status = state["status"]
    waiting = (status == WAITING).astype(np.float32)
    placed = (status == PLACED).astype(np.float32)
    active = waiting + placed
    patient_feats = np.concatenate([
        waiting[:, None],
        placed[:, None],
        (state["wait"] * waiting / 365.0)[:, None],
        state["prefs"][:, 1:] * active[:, None] / 50.0,
    ], axis=1)

    caps = capacities(state).astype(np.float32)
    exp_caps = caps + occupied(state) * config.BED_RELEASE_PROB_7DAY_VAL
    global_feats = np.concatenate([
        caps / config.BEDS_PER_HOME,
        exp_caps / config.BEDS_PER_HOME,
        [config.EXPECTED_ARRIVALS_7DAY_VAL / config.TOTAL_BEDS],
        [step_in_window / config.LOOKAHEAD_HORIZON],
    ]).astype(np.float32)

    return torch.from_numpy(np.concatenate([patient_feats.ravel(), global_feats])).unsqueeze(0)


def symbolic_mask_row(loc, caps):
    """
    M_pn(t) for one patient with location l_p = loc and residual capacities caps:
      M_pn = 0  if n != 0 and n != l_p and c_n(t) <= 0   (Capacity Enforcement)
      M_pn = 0  if l_p != 0 and n == 0                   (Non-Returnability Rule)
      M_pn = 1  otherwise
    Staying in the current bed (n = l_p) consumes no new capacity, so it is never
    blocked by the capacity rule; otherwise a placed patient in a full home would have
    an all-zero row (both "stay" and "home" masked) and no valid action.
    """
    row = np.ones(config.NUM_HOMES + 1, dtype=np.float32)
    full = np.flatnonzero(caps <= 0) + 1
    row[full[full != loc]] = 0.0
    if loc != 0:
        row[0] = 0.0
    return row


def compute_symbolic_mask(state, caps=None):
    """
    Symbolic masking layer M(t) of shape (MAX_PATIENTS, N+1) using c_n(t) at the start
    of the epoch. Padding rows (patients not yet arrived / already left) only allow the
    no-op action 0 so their log-probability is exactly zero.
    """
    caps = capacities(state) if caps is None else caps
    mask = np.zeros((config.MAX_PATIENTS, config.NUM_HOMES + 1), dtype=np.float32)
    status = state["status"]
    for p in np.flatnonzero((status == WAITING) | (status == PLACED)):
        mask[p] = symbolic_mask_row(int(state["loc"][p]), caps)
    mask[(status != WAITING) & (status != PLACED), 0] = 1.0
    return mask


def apply_action_mask(logits, mask):
    """Overrides invalid entries (mask == 0) with -infinity before Softmax."""
    return torch.where(mask == 1.0, logits, torch.tensor(NEG_INF, device=logits.device))


def decode_allocation(logits, state, rng=None, greedy=True):
    """
    Capacity-aware sequential decoding (symbolic layer on top of the actor logits).
    M_pn(t) is evaluated per patient with the RESIDUAL capacity c_n(t) - (beds already
    assigned earlier in this epoch). With the static c_n(t) alone, every patient could pick
    the same home and sum_p x_pn <= c_n(t) would be violated.

    Order: waiting patients by descending wait time, then placed patients (stay/transfer).
    Returns (actions, per-patient masks); the joint log-probability
    sum_p log softmax(apply_action_mask(logits_p, mask_p))[a_p] is exact for PPO.
    """
    masks = compute_symbolic_mask(state)
    actions = np.zeros(config.MAX_PATIENTS, dtype=np.int64)
    caps = capacities(state).copy()

    status = state["status"]
    waiting = np.flatnonzero(status == WAITING)
    placed = np.flatnonzero(status == PLACED)
    order = np.concatenate([waiting[np.argsort(-state["wait"][waiting], kind="stable")], placed])

    for p in order:
        loc = int(state["loc"][p])
        row = symbolic_mask_row(loc, caps)
        masks[p] = row

        z = np.where(row == 1.0, logits[p], NEG_INF)
        if greedy:
            a = int(np.argmax(z))
        else:
            probs = np.exp(z - z.max())
            probs /= probs.sum()
            a = int(rng.choice(len(probs), p=probs))
        actions[p] = a
        if a != 0 and a != loc:
            caps[a - 1] -= 1

    return actions, masks


def utility_function(state, penalty_K=config.REPLACEMENT_PENALTY_K):
    """
    Chapter 5 utility u_pn(l_p, w_p) for every patient p and destination n, shape (P, N+1):
      u_pn = 0                              if n = l_p           (stay put / keep waiting)
      u_pn = g_pn + 0.1 * w_p               if l_p = 0, n != 0   (home -> facility)
      u_pn = g_pn - g_{p,l_p} - K           if l_p != 0, n != 0, n != l_p  (transfer)
    combining waiting time w_p and preferences g_pn. Inactive (padding) rows are zero.
    """
    P = config.MAX_PATIENTS
    lp = state["loc"]
    g = state["prefs"].astype(np.float64)
    active = (state["status"] == WAITING) | (state["status"] == PLACED)

    u = np.zeros((P, config.NUM_HOMES + 1), dtype=np.float64)
    home = active & (lp == 0)
    u[home, 1:] = g[home, 1:] + config.WAIT_UTILITY_WEIGHT * state["wait"][home, None]
    placed = active & (lp != 0)
    u[placed, 1:] = g[placed, 1:] - g[placed, lp[placed]][:, None] - penalty_K
    u[np.arange(P), lp] = 0.0
    return u


def calculate_chapter5_reward(actions, state):
    """
    Immediate reward of the actor for allocation x^t:
        R_t = sum_p sum_n u_pn(l_p, w_p) * x_pn^t
    (minus abandonment penalties only if config.ABANDONMENT_IN_REWARD is True; that
    term is added by the caller after the clock advances).
    """
    u = utility_function(state)
    return float(u[np.arange(len(actions)), actions].sum())
