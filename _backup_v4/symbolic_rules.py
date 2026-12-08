import torch
import numpy as np
import config
from environment import (
    WAITING, PLACED, capacities, announced_releases, expected_capacity_7day,
    preferred_home, temporary_mask,
)

NEG_INF = -1e9

NUM_URGENCY = len(config.URGENCY_LEVELS)
PATIENT_FEATS = 4 + NUM_URGENCY + 2 * config.NUM_HOMES + (config.NUM_HOMES + 1)
HOME_FEATS = 3 + config.DISCHARGE_NOTICE_DAYS
GLOBAL_FEATS = 2


def construct_state_tensor(state, step_in_window=0):
    """
    Flat state vector supplied to NeSy_RL = [patient block | home block | global block]:
    - Patient p (MAX_PATIENTS x PATIENT_FEATS): is_waiting, is_placed, is_temporary, w_p/365,
      urgency one-hot, g_p1..g_pN/100, preferred-home one-hot, location one-hot.
      Inactive patients are all-zero, so future arrivals are not leaked.
    - Home n (N x HOME_FEATS): c_n(t)/B, announced releases for the next NOTICE days /B,
      expected 7-day capacity /B, mean length of stay /60.
    - Global: lambda*7 relative to total beds, position inside the lookahead window.
    """
    P, N = config.MAX_PATIENTS, config.NUM_HOMES
    status = state["status"]
    waiting = (status == WAITING).astype(np.float32)
    placed = (status == PLACED).astype(np.float32)
    active = waiting + placed

    urgency = np.zeros((P, NUM_URGENCY), dtype=np.float32)
    urgency[np.arange(P), state["urgency"]] = 1.0
    loc = np.zeros((P, N + 1), dtype=np.float32)
    loc[np.arange(P), state["loc"]] = 1.0
    preferred = np.zeros((P, N), dtype=np.float32)
    preferred[np.arange(P), preferred_home(state) - 1] = 1.0
    patient = np.concatenate([
        waiting[:, None],
        placed[:, None],
        temporary_mask(state).astype(np.float32)[:, None],
        (state["wait"] * waiting / 365.0)[:, None],
        urgency * active[:, None],
        state["prefs"][:, 1:] * active[:, None] / 100.0,
        preferred * active[:, None],
        loc * placed[:, None],
    ], axis=1)

    B = config.BEDS_PER_HOME
    home = np.concatenate([
        capacities(state)[:, None] / B,
        announced_releases(state) / B,
        expected_capacity_7day(state)[:, None] / B,
        config.MEAN_LENGTH_OF_STAY_PER_HOME[:, None] / 60.0,
    ], axis=1)

    glob = np.array([config.EXPECTED_ARRIVALS_7DAY_VAL / config.TOTAL_BEDS,
                     step_in_window / config.LOOKAHEAD_HORIZON])

    flat = np.concatenate([patient.ravel(), home.ravel(), glob]).astype(np.float32)
    return torch.from_numpy(flat).unsqueeze(0)


def split_state_tensor(s):
    """Inverse of construct_state_tensor for a batch: (patients, homes, global)."""
    P, N = config.MAX_PATIENTS, config.NUM_HOMES
    a = P * PATIENT_FEATS
    b = a + N * HOME_FEATS
    return (s[:, :a].view(-1, P, PATIENT_FEATS),
            s[:, a:b].view(-1, N, HOME_FEATS),
            s[:, b:])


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


def decision_order(state):
    """
    Symbolic priority for sequential decoding:
    1. temporary residents (transfer list) by urgency desc, so a freed bed at their
       preferred home is offered to them first (the actor may still choose to stay);
    2. waiting patients by (urgency desc, wait desc);
    3. permanently placed patients.
    """
    status = state["status"]
    temp = np.flatnonzero(temporary_mask(state))
    perm = np.flatnonzero((status == PLACED) & ~temporary_mask(state))
    waiting = np.flatnonzero(status == WAITING)
    temp = temp[np.argsort(-state["urgency"][temp], kind="stable")]
    waiting = waiting[np.lexsort((-state["wait"][waiting], -state["urgency"][waiting]))]
    return np.concatenate([temp, waiting, perm])


def decode_allocation(logits, state, rng=None, greedy=True, forced_actions=None):
    """
    Capacity-aware sequential decoding (symbolic layer on top of the actor logits).
    M_pn(t) is evaluated per patient with the RESIDUAL capacity c_n(t) - (beds already
    assigned earlier in this epoch). With the static c_n(t) alone, every patient could pick
    the same home and sum_p x_pn <= c_n(t) would be violated.

    If forced_actions is given (e.g. the BIP plan, for behaviour cloning), those actions are
    replayed instead of sampled, and the matching per-patient masks are returned.
    Returns (actions, per-patient masks); the joint log-probability
    sum_p log softmax(apply_action_mask(logits_p, mask_p))[a_p] is exact for PPO.
    """
    masks = compute_symbolic_mask(state)
    actions = np.zeros(config.MAX_PATIENTS, dtype=np.int64)
    caps = capacities(state).copy()

    for p in decision_order(state):
        loc = int(state["loc"][p])
        row = symbolic_mask_row(loc, caps)
        masks[p] = row

        if forced_actions is not None:
            a = int(forced_actions[p])
        else:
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
    Utility u_pn for every patient p and destination n, shape (P, N+1), combining waiting
    time w_p, preferences g_pn, urgency class k_p and the preferred home n*_p:
    Waiting patients (l_p = 0):
      u_pn = g_pn + 0.1 w_p + b_k + B_pref * 1{n = n*_p}   n != 0  (admission; temporary if n != n*_p)
      u_p0 = -c_k                                          (keep waiting one more day)
    Placed patients (l_p != 0):
      u_p,l_p = 0                     if l_p = n*_p      (permanent placement)
      u_p,l_p = -c_temp               if l_p != n*_p     (one more day in a temporary bed)
      u_p,n*  = g_pn* - g_pl_p + B_pref - K_temp         (transfer temporary -> preferred home)
      u_pn    = g_pn - g_pl_p - K                         (any other transfer; prohibitive)
    with b_k = URGENCY_ADMISSION_BONUS, c_k = URGENCY_WAITING_COST, B_pref = PREFERRED_HOME_BONUS,
    K_temp = TEMP_TRANSFER_COST, c_temp = TEMPORARY_DAILY_COST. Inactive rows are zero.
    """
    P = config.MAX_PATIENTS
    rows = np.arange(P)
    lp = state["loc"]
    g = state["prefs"].astype(np.float64)
    k = state["urgency"]
    n_star = preferred_home(state)
    bonus = np.asarray(config.URGENCY_ADMISSION_BONUS)[k]
    wait_cost = np.asarray(config.URGENCY_WAITING_COST)[k]

    u = np.zeros((P, config.NUM_HOMES + 1), dtype=np.float64)
    home = state["status"] == WAITING
    u[home, 1:] = g[home, 1:] + config.WAIT_UTILITY_WEIGHT * state["wait"][home, None] + bonus[home, None]
    u[rows[home], n_star[home]] += config.PREFERRED_HOME_BONUS
    u[home, 0] = -wait_cost[home]

    placed = np.flatnonzero(state["status"] == PLACED)
    u[placed, 1:] = g[placed, 1:] - g[placed, lp[placed]][:, None] - penalty_K
    u[placed, lp[placed]] = 0.0
    temp = np.flatnonzero(temporary_mask(state))
    u[temp, lp[temp]] = -config.TEMPORARY_DAILY_COST
    u[temp, n_star[temp]] = (g[temp, n_star[temp]] - g[temp, lp[temp]]
                             + config.PREFERRED_HOME_BONUS - config.TEMP_TRANSFER_COST)
    return u


def calculate_chapter5_reward(actions, state):
    """
    Immediate reward of the actor for allocation x^t:
        R_t = sum_p sum_n u_pn(l_p, w_p, k_p) * x_pn^t
    i.e. admission utility (preference + waiting time + urgency bonus) minus the daily
    waiting cost of every patient left in the queue. Abandonment penalties are added by
    the caller only if config.ABANDONMENT_IN_REWARD is True.
    """
    u = utility_function(state)
    return float(u[np.arange(len(actions)), actions].sum())
