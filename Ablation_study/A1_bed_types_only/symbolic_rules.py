import torch
import numpy as np
import config
from environment import (
    WAITING, PLACED, capacities, expected_discharges, expected_arrivals_preferring, expected_capacity_7day,
    preferred_home, temporary_mask, early_transfer_mask, typed_capacities, compatible_capacities,
)

NEG_INF = -1e9

NUM_URGENCY = len(config.URGENCY_LEVELS)
PATIENT_FEATS = 4 + NUM_URGENCY + 2 * config.NUM_HOMES + (config.NUM_HOMES + 1) + 2
HOME_FEATS = 7
GLOBAL_FEATS = 1


def construct_state_tensor(state):
    """
    Flat state vector supplied to NeSy_RL = [patient block | home block | global block]:
    - Patient p (MAX_PATIENTS x PATIENT_FEATS): is_waiting, is_placed, is_temporary, w_p/365,
      urgency one-hot, g_p1..g_pN/100, preferred-home one-hot, location one-hot,
      early-transfer window still open (temporary residents placed <= 5 days ago),
      care type (1 = psychogeriatric).
      Inactive patients are all-zero, so future arrivals are not leaked.
    - Home n (N x HOME_FEATS): free somatic / PG / flexible beds /B, E[discharges tomorrow] /B,
      E[7-day capacity] = c_n + E[discharges in 7 days] /B (from planned rehabilitation ends and,
      in long-term homes, each resident's elapsed stay; no hidden discharge days are used),
      E[arrivals preferring n in 7 days] = lambda * 7 * pi_n /B, mean length of stay /60.
    - Global: lambda*7 relative to total beds. (No "days left" feature: the waiting list is a
      continuing process, so the policy must not believe the world ends after a window.)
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
        early_transfer_mask(state).astype(np.float32)[:, None],
        (state["care"] == config.PG).astype(np.float32)[:, None] * active[:, None],
    ], axis=1)

    B = config.BEDS_PER_HOME
    home = np.concatenate([
        typed_capacities(state) / B,                 # free somatic / PG / flexible beds
        expected_discharges(state, 1)[:, None] / B,  # from planned rehab ends + elapsed stays
        expected_capacity_7day(state)[:, None] / B,
        expected_arrivals_preferring(config.LOOKAHEAD_HORIZON)[:, None] / B,
        config.MEAN_LENGTH_OF_STAY_PER_HOME[:, None] / 60.0,
    ], axis=1)

    glob = np.array([config.EXPECTED_ARRIVALS_7DAY_VAL / config.TOTAL_BEDS])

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


def symbolic_mask_row(loc, caps, n_star, priority=False):
    """
    M_pn(t) for one patient with location l_p = loc, preferred home n*_p = n_star and
    residual capacities caps (status: waiting if l_p = 0, permanent if l_p = n*_p,
    temporary otherwise):
      M_pn = 0  if n != 0, n != l_p and c_n(t) <= 0         (Capacity Enforcement)
      M_pn = 0  if l_p != 0 and n = 0                       (Non-Returnability: no NH -> home)
      M_pn = 0  if l_p != 0, l_p != n*_p, n != l_p, n != n*_p (No temporary -> temporary move)
      M_pn = 0  if l_p = n*_p and n != l_p                  (Permanent placement is final)
      M_pn = 1  otherwise
    Allowed moves: home -> any NH with a free bed (temporary, or permanent if n = n*_p);
    temporary NH -> preferred NH (permanent); otherwise stay. Staying in the current bed
    consumes no new capacity, so it is never blocked by the capacity rule.
    With priority=True (TRANSFER_PRIORITY, used in sequential decoding where temporary
    residents are decided first): a temporary resident whose preferred home still has a free
    bed MUST transfer there, so freed preferred beds go to the transfer list before waiting
    patients. The BIP enforces the same rule with a constraint (bip_solver.py).
    """
    row = np.zeros(config.NUM_HOMES + 1, dtype=np.float32)
    if loc == 0:
        row[0] = 1.0
        row[1:] = (caps > 0).astype(np.float32)
    else:
        row[loc] = 1.0
        if loc != n_star and caps[n_star - 1] > 0:
            row[n_star] = 1.0
            if priority:
                row[loc] = 0.0
    return row


def compute_symbolic_mask(state, typed=None):
    """
    Symbolic masking layer M(t) of shape (MAX_PATIENTS, N+1) using c_n(t) at the start
    of the epoch. Padding rows (patients not yet arrived / already left) only allow the
    no-op action 0 so their log-probability is exactly zero.
    """
    typed = typed_capacities(state) if typed is None else typed
    n_star = preferred_home(state)
    mask = np.zeros((config.MAX_PATIENTS, config.NUM_HOMES + 1), dtype=np.float32)
    status = state["status"]
    for p in np.flatnonzero((status == WAITING) | (status == PLACED)):
        caps = compatible_capacities(typed, int(state["care"][p]))   # bed-type rule
        mask[p] = symbolic_mask_row(int(state["loc"][p]), caps, int(n_star[p]))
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
    typed = typed_capacities(state).copy()
    n_star = preferred_home(state)

    for p in decision_order(state):
        loc, care = int(state["loc"][p]), int(state["care"][p])
        caps = compatible_capacities(typed, care)   # bed-type rule: own type + flexible beds
        # Transfer priority is enforced when the policy decides; replayed BIP actions (behaviour
        # cloning) keep the plain mask, because the BIP may pick a different temporary resident.
        row = symbolic_mask_row(loc, caps, int(n_star[p]),
                                priority=config.TRANSFER_PRIORITY and forced_actions is None)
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
            # same rule as apply_allocation: a bed of the patient's own type first, else flexible
            if typed[a - 1, care] > 0:
                typed[a - 1, care] -= 1
            else:
                typed[a - 1, config.BED_FLEX] -= 1

    return actions, masks


def utility_function(state):
    """
    Utility u_pn for every patient p and destination n, shape (P, N+1), combining waiting
    time w_p, the single preferred home n*_p (g_pn = 0 for every other home) and urgency k_p:
    Waiting patients (l_p = 0):
      u_pn* = g_pn* + 0.1 w_p + b_k + B_pref          (permanent placement at the preferred NH)
      u_pn  = 0.1 w_p + b_k            n != 0, n*     (temporary placement in any NH with space)
      u_p0  = -c_k                                    (one more day on the waiting list)
    Temporary residents (l_p != 0, l_p != n*_p):
      u_p,l_p = -c_temp                               (one more day in the temporary NH)
      u_p,n*  = g_pn* + B_pref - K_temp               (transfer to the preferred NH)
      with K_temp = EARLY_TRANSFER_COST (< TEMP_TRANSFER_COST) if the temporary placement
      started at most EARLY_TRANSFER_WINDOW_DAYS days ago
    Permanent residents (l_p = n*_p): u_p,l_p = 0.
    Moves forbidden by the symbolic mask (NH -> home, temporary -> temporary, leaving a
    permanent placement) get utility -K so the BIP never selects them either.
    Inactive (padding) rows are zero.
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
    u[home, 1:] = config.WAIT_UTILITY_WEIGHT * state["wait"][home, None] + bonus[home, None]
    u[rows[home], n_star[home]] += g[rows[home], n_star[home]] + config.PREFERRED_HOME_BONUS
    u[home, 0] = -wait_cost[home]

    placed = np.flatnonzero(state["status"] == PLACED)
    u[placed, :] = -config.REPLACEMENT_PENALTY_K
    u[placed, lp[placed]] = 0.0
    temp = np.flatnonzero(temporary_mask(state))
    u[temp, lp[temp]] = -np.asarray(config.TEMPORARY_DAILY_COST_PER_URGENCY)[k[temp]]
    transfer_cost = np.where(early_transfer_mask(state)[temp], config.EARLY_TRANSFER_COST, config.TEMP_TRANSFER_COST)
    u[temp, n_star[temp]] = g[temp, n_star[temp]] + config.PREFERRED_HOME_BONUS - transfer_cost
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
