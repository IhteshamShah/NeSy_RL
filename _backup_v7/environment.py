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
    - leave_day[n, b]: day at whose end an announced discharge releases the bed (NEVER if none)
    """
    P, N, B = config.MAX_PATIENTS, config.NUM_HOMES, config.BEDS_PER_HOME
    state = {
        "status": np.full(P, NOT_ARRIVED, dtype=np.int8),
        "loc": np.zeros(P, dtype=np.int64),
        "wait": np.zeros(P, dtype=np.float32),
        "arrival_day": np.full(P, NEVER, dtype=np.int64),
        "prefs": np.zeros((P, N + 1), dtype=np.float32),
        "urgency": np.zeros(P, dtype=np.int64),
        "slots": np.full((N, B), BACKGROUND, dtype=np.int64),
        "leave_day": np.full((N, B), NEVER, dtype=np.int64),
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


def capacities(state):
    """c_n(t): number of free beds per home."""
    return (state["slots"] == EMPTY).sum(axis=1)


def occupied(state):
    return config.BEDS_PER_HOME - capacities(state)


def announced_releases(state):
    """
    releases[n, k] = beds of home n that become free at the start of day t+1+k
    (k = 0..DISCHARGE_NOTICE_DAYS-1), i.e. discharges already announced.
    """
    out = np.zeros((config.NUM_HOMES, config.DISCHARGE_NOTICE_DAYS), dtype=np.int64)
    for k in range(config.DISCHARGE_NOTICE_DAYS):
        out[:, k] = (state["leave_day"] == state["day"] + k).sum(axis=1)
    return out


def unannounced_occupied(state):
    return ((state["slots"] != EMPTY) & (state["leave_day"] == NEVER)).sum(axis=1)


def expected_capacity_7day(state, horizon=config.LOOKAHEAD_HORIZON):
    """
    E[Capacity_n(t0..t0+H)] = c_n(t0) + announced releases
                              + unannounced occupied beds * (1 - e^(-(H - notice) mu_n)).
    """
    window = max(horizon - config.DISCHARGE_NOTICE_DAYS, 0)
    release_prob = 1.0 - np.exp(-window * config.MU_PER_HOME)
    return capacities(state) + announced_releases(state).sum(axis=1) + unannounced_occupied(state) * release_prob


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
    """Uniform draws that drive discharge announcements and abandonments (common random numbers)."""
    return {
        "u_dep": rng.random((num_days, config.NUM_HOMES, config.BEDS_PER_HOME)),
        "u_ab": rng.random((num_days, config.MAX_PATIENTS)),
    }


def announce_discharges(state, u_dep):
    """Occupied, not-yet-announced beds draw a discharge with prob 1 - e^(-mu_n)."""
    p = config.DAILY_DISCHARGE_PROB_PER_HOME[:, None]
    new = (state["slots"] != EMPTY) & (state["leave_day"] == NEVER) & (u_dep < p)
    state["leave_day"][new] = state["day"] + config.DISCHARGE_NOTICE_DAYS - 1
    return new


def make_world(seed, num_days):
    """The 'true' stochastic future shared by every policy being compared."""
    rng = np.random.default_rng(seed)
    state = initial_state()
    # Discharges already announced at t0 (as if the process had been running)
    for k in range(config.DISCHARGE_NOTICE_DAYS):
        u = rng.random((config.NUM_HOMES, config.BEDS_PER_HOME))
        new = (state["slots"] != EMPTY) & (state["leave_day"] == NEVER) & (u < config.DAILY_DISCHARGE_PROB_PER_HOME[:, None])
        state["leave_day"][new] = state["day"] + k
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
        state["leave_day"][n - 1, free[0]] = NEVER

    admitted = np.flatnonzero((state["status"] == WAITING) & (actions != 0)).tolist()
    transferred = np.flatnonzero((state["status"] == PLACED) & (actions != state["loc"])).tolist()
    released = []
    for p in admitted:
        take_bed(p, int(actions[p]))
        state["status"][p] = PLACED
    for p in transferred:
        released.append(np.argwhere(state["slots"] == p)[0])
        take_bed(p, int(actions[p]))
    for n, b in released:
        state["slots"][n, b] = EMPTY
        state["leave_day"][n, b] = NEVER
    state["loc"][admitted + transferred] = actions[admitted + transferred]
    return admitted, transferred


def advance_day(state, exo, d):
    """
    Advances the clock by Delta = 1 day using exogenous draws exo[*][d]:
    waiting times grow, waiting patients may abandon, beds whose announced discharge
    falls today are released, new discharges are announced DISCHARGE_NOTICE_DAYS ahead,
    and new patients arrive for the next decision epoch.
    """
    waiting = state["status"] == WAITING
    state["wait"][waiting] += config.DELTA_DAYS

    abandoned = np.flatnonzero(waiting & (exo["u_ab"][d] < config.DAILY_ABANDON_PROB))
    state["status"][abandoned] = LEFT
    penalty = len(abandoned) * config.ABANDONMENT_PENALTY

    departs = (state["slots"] != EMPTY) & (state["leave_day"] <= state["day"])
    for p in state["slots"][departs]:
        if p >= 0:
            state["status"][p] = LEFT
            state["loc"][p] = 0
    state["slots"][departs] = EMPTY
    state["leave_day"][departs] = NEVER
    freed = int(departs.sum())

    state["day"] += 1
    announce_discharges(state, exo["u_dep"][d])

    arrivals = np.flatnonzero((state["status"] == NOT_ARRIVED) & (state["arrival_day"] == state["day"]))
    state["status"][arrivals] = WAITING
    state["wait"][arrivals] = 0.0

    return {
        "freed": freed,
        "abandoned": abandoned.tolist(),
        "penalty": penalty,
        "arrivals": arrivals.tolist(),
    }
