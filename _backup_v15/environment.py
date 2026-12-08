import numpy as np
import config

# Patient status codes
NOT_ARRIVED, WAITING, PLACED, LEFT = 0, 1, 2, 3

# Bed slot codes (any value >= 0 is the index of the tracked patient in that bed)
EMPTY, BACKGROUND = -1, -2
NEVER = np.iinfo(np.int32).max


def initial_state():
    """
    Builds the t0 system state as a dict of numpy arrays:
    - status/loc/wait/prefs/urgency for MAX_PATIENTS (P1..P100 queued, P101.. not yet arrived)
    - slots[n, b]: bed b of home n is EMPTY, a BACKGROUND resident, or a tracked patient
    """
    P, N, B = config.MAX_PATIENTS, config.NUM_HOMES, config.BEDS_PER_HOME
    state = {
        "status": np.full(P, NOT_ARRIVED, dtype=np.int8),
        "loc": np.zeros(P, dtype=np.int64),
        "wait": np.zeros(P, dtype=np.float32),
        "arrival_day": np.full(P, NEVER, dtype=np.int64),
        "placed_day": np.full(P, NEVER, dtype=np.int64),  # day of the (temporary) admission
        "prefs": np.zeros((P, N + 1), dtype=np.float32),
        "urgency": np.zeros(P, dtype=np.int64),
        "slots": np.full((N, B), BACKGROUND, dtype=np.int64),
        "day": 1,
    }
    k = config.NUM_PATIENTS
    state["status"][:k] = WAITING
    state["wait"][:k] = config.INIT_PATIENT_WAIT_TIMES.numpy()
    state["arrival_day"][:k] = 0
    state["prefs"][:k] = config.INIT_PATIENT_PREFERENCES.numpy()
    state["urgency"][:k] = config.INIT_PATIENT_URGENCY
    for n in range(N):
        state["slots"][n, : int(config.INIT_BED_CAPACITIES[n])] = EMPTY
    return state


def copy_state(state):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()}


def preferred_home(state):
    """n*_p: each patient's preferred home (1..N)."""
    return np.argmax(state["prefs"][:, 1:], axis=1) + 1


def temporary_mask(state):
    """Placed patients whose current home is not their preferred home (still on the transfer list)."""
    return (state["status"] == PLACED) & (state["loc"] != preferred_home(state))


def early_transfer_mask(state):
    """
    Temporary residents still inside the early-transfer window: placed at most
    EARLY_TRANSFER_WINDOW_DAYS days ago, so a transfer to n* today costs EARLY_TRANSFER_COST.
    """
    days_in_temp = state["day"] - state["placed_day"]
    return temporary_mask(state) & (days_in_temp <= config.EARLY_TRANSFER_WINDOW_DAYS)


def capacities(state):
    """c_n(t): number of free beds per home."""
    return (state["slots"] == EMPTY).sum(axis=1)


def occupied(state):
    return config.BEDS_PER_HOME - capacities(state)


def expected_discharges(state, days):
    """
    E[Departures_n(days)] = o_n(t) * (1 - e^(-days * mu_n)): expected beds freed in home n
    within `days` days, from the known discharge rate mu_n (no advance notice of who leaves).
    """
    return occupied(state) * (1.0 - np.exp(-days * config.MU_PER_HOME))


def expected_arrivals_preferring(days):
    """E[new patients preferring home n within `days` days] = lambda * days * pi_n."""
    return config.LAMBDA_ARRIVAL * days * np.asarray(config.PREFERRED_HOME_PROBS)


def expected_capacity_7day(state, horizon=config.LOOKAHEAD_HORIZON):
    """E[Capacity_n(t0..t0+H)] = c_n(t0) + E[Departures_n(H days)] = c_n + o_n (1 - e^(-H mu_n))."""
    return capacities(state) + expected_discharges(state, horizon)


def sample_future_arrivals(state, rng, start_day, num_days):
    """
    Assigns Poisson(lambda) arrivals per day to the not-yet-arrived pool slots and draws
    their preferences and urgency class. Used both for the true world and for lookahead
    scenarios (where the true future is unknown and must be resampled).
    """
    pool = np.flatnonzero(state["status"] == NOT_ARRIVED)
    state["arrival_day"][pool] = NEVER
    cursor = 0
    for d in range(start_day, start_day + num_days):
        count = min(rng.poisson(config.LAMBDA_ARRIVAL * config.DELTA_DAYS), len(pool) - cursor)
        idx = pool[cursor: cursor + count]
        state["arrival_day"][idx] = d
        state["prefs"][idx] = config.sample_preferences(rng, count)
        state["urgency"][idx] = config.sample_urgency(rng, count)
        cursor += count


def sample_exogenous(rng, num_days):
    """Uniform draws that drive discharges and abandonments (common random numbers)."""
    return {
        "u_dep": rng.random((num_days, config.NUM_HOMES, config.BEDS_PER_HOME)),
        "u_ab": rng.random((num_days, config.MAX_PATIENTS)),
    }


def make_world(seed, num_days):
    """The 'true' stochastic future shared by every policy being compared."""
    rng = np.random.default_rng(seed)
    state = initial_state()
    sample_future_arrivals(state, rng, start_day=2, num_days=num_days)
    return state, sample_exogenous(rng, num_days)


def apply_allocation(state, actions):
    """
    Executes the day's decisions x_pn^t:
    - waiting patients with n != 0 are admitted to the lowest free bed of home n;
    - placed patients with n != l_p are transferred; their old bed is released only after
      all moves, so it is not reused within the same epoch (matches the BIP capacity rows).
    Returns (admitted, transferred) patient lists.
    """
    def take_bed(p, n):
        free = np.flatnonzero(state["slots"][n - 1] == EMPTY)
        if len(free) == 0:
            raise RuntimeError(f"Capacity violated: P{p + 1} -> NH{n}")
        state["slots"][n - 1, free[0]] = p

    admitted = np.flatnonzero((state["status"] == WAITING) & (actions != 0)).tolist()
    transferred = np.flatnonzero((state["status"] == PLACED) & (actions != state["loc"])).tolist()
    released = []
    for p in admitted:
        take_bed(p, int(actions[p]))
        state["status"][p] = PLACED
        state["placed_day"][p] = state["day"]
    for p in transferred:
        released.append(np.argwhere(state["slots"] == p)[0])
        take_bed(p, int(actions[p]))
    for n, b in released:
        state["slots"][n, b] = EMPTY
    state["loc"][admitted + transferred] = actions[admitted + transferred]
    return admitted, transferred


def advance_day(state, exo, d):
    """
    Advances the clock by Delta = 1 day using exogenous draws exo[*][d]:
    waiting times grow, waiting patients may abandon (rate theta(w) = theta_0 (1 + w/30), rising
    with waiting time), every occupied bed of home n is released with probability
    1 - e^(-mu_n) (no advance notice), and new patients
    arrive (Poisson, rate lambda) for the next decision epoch.
    """
    waiting = state["status"] == WAITING
    state["wait"][waiting] += config.DELTA_DAYS

    abandoned = np.flatnonzero(waiting & (exo["u_ab"][d] < config.daily_abandon_prob(state["wait"])))
    state["status"][abandoned] = LEFT
    penalty = len(abandoned) * config.ABANDONMENT_PENALTY

    departs = (state["slots"] != EMPTY) & (exo["u_dep"][d] < config.DAILY_DISCHARGE_PROB_PER_HOME[:, None])
    for p in state["slots"][departs]:
        if p >= 0:
            state["status"][p] = LEFT
            state["loc"][p] = 0
    state["slots"][departs] = EMPTY
    freed = int(departs.sum())

    state["day"] += 1

    arrivals = np.flatnonzero((state["status"] == NOT_ARRIVED) & (state["arrival_day"] == state["day"]))
    state["status"][arrivals] = WAITING
    state["wait"][arrivals] = 0.0

    return {
        "freed": freed,
        "abandoned": abandoned.tolist(),
        "penalty": penalty,
        "arrivals": arrivals.tolist(),
    }
