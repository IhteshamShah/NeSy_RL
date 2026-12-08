import numpy as np
from scipy.stats import gamma
import config

# Patient status codes
NOT_ARRIVED, WAITING, PLACED, LEFT = 0, 1, 2, 3

# Bed slot codes (any value >= 0 is the index of the tracked patient in that bed)
EMPTY, BACKGROUND = -1, -2
NEVER = np.iinfo(np.int32).max


def initial_state():
    """
    Builds the t0 system state as a dict of numpy arrays:
    - status/loc/wait/prefs/urgency/care for MAX_PATIENTS (P1..P100 queued, P101.. not yet arrived)
    - slots[n, b]: bed b of home n is EMPTY, a BACKGROUND resident, or a tracked patient
    - bed_type[n, b]: somatic / PG / flexible (fixed)
    - bed_since[n, b], bed_end[n, b]: admission day of the bed's resident and the day the bed
      is free again. bed_end is known for the rehabilitation home (planned discharge) and
      hidden from the planner for long-term homes (only bed_since may be used there).
    - los_u[p, n]: uniform draw fixing p's length of stay if admitted to home n (common
      random numbers: the same patient in the same home stays equally long under every policy)
    Which beds are free at t0 and the background residents' stays are set by make_world.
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
        "care": np.zeros(P, dtype=np.int64),
        "los_u": np.full((P, N), 0.5),
        "slots": np.full((N, B), BACKGROUND, dtype=np.int64),
        "bed_type": np.array([[t for t, c in enumerate(row) for _ in range(c)]
                              for row in config.BED_TYPE_COUNTS], dtype=np.int64),
        "bed_since": np.full((N, B), NEVER, dtype=np.int64),
        "bed_end": np.full((N, B), NEVER, dtype=np.int64),
        "day": 1,
    }
    k = config.NUM_PATIENTS
    state["status"][:k] = WAITING
    state["wait"][:k] = config.INIT_PATIENT_WAIT_TIMES.numpy()
    state["arrival_day"][:k] = 0
    state["prefs"][:k] = config.INIT_PATIENT_PREFERENCES.numpy()
    state["urgency"][:k] = config.INIT_PATIENT_URGENCY
    state["care"][:k] = config.INIT_PATIENT_CARE
    return state


# ---------------------------------------------------------------------------------------------
# Lengths of stay: rehabilitation (planned, uniform) and long-term care (Gamma, shape > 1)
# ---------------------------------------------------------------------------------------------
def _scale(n):
    return config.MEAN_LENGTH_OF_STAY_PER_HOME[n - 1] / config.LONG_TERM_LOS_SHAPE


def _exp_days(n, u):
    """Point 2 off: memoryless stay, whole days >= 1 (daily discharge prob 1 - e^(-1/mean))."""
    mean = config.MEAN_LENGTH_OF_STAY_PER_HOME[n - 1]
    return np.maximum(1, np.ceil(-mean * np.log1p(-np.asarray(u, dtype=np.float64)))).astype(np.int64)


def los_days(n, u):
    """Length of stay (whole days, >= 1) in home n for uniform draw(s) u."""
    u = np.asarray(u, dtype=np.float64)
    if not config.ENABLE_REALISTIC_LOS:
        return _exp_days(n, u)
    if n == config.REHAB_HOME:
        lo, hi = config.REHAB_LOS_RANGE
        return lo + np.floor(u * (hi - lo + 1)).astype(np.int64)
    return np.maximum(1, np.ceil(gamma.ppf(u, config.LONG_TERM_LOS_SHAPE, scale=_scale(n)))).astype(np.int64)


def residual_end(n, since, day, u):
    """
    Long-term home n: discharge day of a resident admitted on `since` who is still there on
    `day`, drawn from L | L > elapsed with L ~ Gamma (inverse CDF of the conditional law).
    """
    if not config.ENABLE_REALISTIC_LOS:   # memoryless: elapsed stay carries no information
        return day + _exp_days(n, u)
    a = np.asarray(day - since, dtype=np.float64)
    F = gamma.cdf(a, config.LONG_TERM_LOS_SHAPE, scale=_scale(n))
    L = gamma.ppf(F + np.asarray(u) * (1.0 - F), config.LONG_TERM_LOS_SHAPE, scale=_scale(n))
    return np.maximum(since + np.ceil(L).astype(np.int64), day + 1)


def init_beds(state, rng):
    """
    t0 beds: INIT_BED_CAPACITIES[n] randomly chosen beds of home n are free; every other bed
    holds a background resident part-way through a stay. For long-term homes the stay is drawn
    length-biased (Gamma(shape + 1)) with a uniform elapsed part, which is the stationary
    picture of a home that has been running for a long time.
    """
    N, B, day = config.NUM_HOMES, config.BEDS_PER_HOME, state["day"]
    for n in range(1, N + 1):
        free = rng.choice(B, size=int(config.INIT_BED_CAPACITIES[n - 1]), replace=False)
        state["slots"][n - 1, free] = EMPTY
        occ = np.flatnonzero(state["slots"][n - 1] == BACKGROUND)
        if not config.ENABLE_REALISTIC_LOS:
            state["bed_since"][n - 1, occ] = day
            state["bed_end"][n - 1, occ] = day + _exp_days(n, rng.random(len(occ)))
            continue
        if n == config.REHAB_HOME:
            L = los_days(n, rng.random(len(occ)))
            elapsed = np.floor(rng.random(len(occ)) * L).astype(np.int64)
        else:
            L = rng.gamma(config.LONG_TERM_LOS_SHAPE + 1.0, _scale(n), size=len(occ))
            elapsed = np.floor(rng.random(len(occ)) * L).astype(np.int64)
            L = np.ceil(L).astype(np.int64)
        state["bed_since"][n - 1, occ] = day - elapsed
        state["bed_end"][n - 1, occ] = np.maximum(day - elapsed + L, day + 1)


def resample_hidden(state, rng):
    """
    Lookahead scenarios must not use hidden information: redraw every patient's length-of-stay
    draws and the discharge day of every long-term resident from L | L > elapsed. Planned
    rehabilitation discharges (known in reality) are kept.
    """
    state["los_u"] = rng.random(state["los_u"].shape)
    for n in range(1, config.NUM_HOMES + 1):
        if n == config.REHAB_HOME and config.ENABLE_REALISTIC_LOS:
            continue
        occ = np.flatnonzero(state["slots"][n - 1] != EMPTY)
        if len(occ):
            state["bed_end"][n - 1, occ] = residual_end(
                n, state["bed_since"][n - 1, occ], state["day"], rng.random(len(occ)))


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


def typed_capacities(state):
    """Free beds per home and bed type, shape (N, 3): [somatic, PG, flexible]."""
    free = state["slots"] == EMPTY
    return np.stack([(free & (state["bed_type"] == t)).sum(axis=1) for t in range(3)], axis=1)


def compatible_capacities(typed, care):
    """Free beds a patient of care type `care` may use in each home: own type + flexible."""
    return typed[:, care] + typed[:, config.BED_FLEX]


def capacities(state):
    """c_n(t): number of free beds per home (all types)."""
    return (state["slots"] == EMPTY).sum(axis=1)


def occupied(state):
    return config.BEDS_PER_HOME - capacities(state)


def discharge_probs(state, days):
    """
    P(bed (n, b) is free again within `days` days), shape (N, B), using only information a
    planner has: the planned discharge day in the rehabilitation home, and the elapsed stay
    with the Gamma length-of-stay law in long-term homes:
        P = (F(a + days) - F(a)) / (1 - F(a)),   a = days already spent.
    """
    occ = state["slots"] != EMPTY
    day = state["day"]
    prob = np.zeros(occ.shape)
    for n in range(1, config.NUM_HOMES + 1):
        i = n - 1
        if not config.ENABLE_REALISTIC_LOS:
            prob[i] = 1.0 - np.exp(-days / config.MEAN_LENGTH_OF_STAY_PER_HOME[i])
        elif n == config.REHAB_HOME:
            prob[i] = (state["bed_end"][i] <= day + days)
        else:
            a = (day - state["bed_since"][i]).astype(np.float64)
            F0 = gamma.cdf(a, config.LONG_TERM_LOS_SHAPE, scale=_scale(n))
            F1 = gamma.cdf(a + days, config.LONG_TERM_LOS_SHAPE, scale=_scale(n))
            prob[i] = (F1 - F0) / np.maximum(1.0 - F0, 1e-12)
    return prob * occ


def expected_discharges_typed(state, days):
    """Expected beds freed within `days` days per home and bed type, shape (N, 3)."""
    prob = discharge_probs(state, days)
    return np.stack([(prob * (state["bed_type"] == t)).sum(axis=1) for t in range(3)], axis=1)


def expected_discharges(state, days):
    """E[Departures_n(days)]: expected beds freed in home n within `days` days."""
    return discharge_probs(state, days).sum(axis=1)


def expected_arrivals_preferring(days):
    """E[new patients preferring home n within `days` days] = lambda * days * pi_n."""
    return config.LAMBDA_ARRIVAL * days * np.asarray(config.PREFERRED_HOME_PROBS)


def expected_capacity_7day(state, horizon=config.LOOKAHEAD_HORIZON):
    """E[Capacity_n(t0..t0+H)] = c_n(t0) + E[Departures_n(H days)]."""
    return capacities(state) + expected_discharges(state, horizon)


def sample_future_arrivals(state, rng, start_day, num_days):
    """
    Assigns Poisson(lambda) arrivals per day to the not-yet-arrived pool slots and draws
    their preferences, urgency class and care type. Used both for the true world and for lookahead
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
        state["care"][idx] = config.sample_care_type(rng, count)
        cursor += count


def sample_exogenous(rng, num_days):
    """Uniform draws that drive abandonments (common random numbers). Discharges follow from
    bed_end, which is fixed by each resident's length of stay."""
    return {"u_ab": rng.random((num_days, config.MAX_PATIENTS))}


def make_world(seed, num_days):
    """The 'true' stochastic future shared by every policy being compared."""
    rng = np.random.default_rng(seed)
    state = initial_state()
    init_beds(state, rng)
    state["los_u"] = rng.random(state["los_u"].shape)
    sample_future_arrivals(state, rng, start_day=2, num_days=num_days)
    return state, sample_exogenous(rng, num_days)


def apply_allocation(state, actions):
    """
    Executes the day's decisions x_pn^t:
    - waiting patients with n != 0 are admitted to a free bed of home n of their own care
      type, or else a flexible bed; the stay length follows from los_u[p, n];
    - placed patients with n != l_p are transferred; their old bed is released only after
      all moves, so it is not reused within the same epoch (matches the BIP capacity rows).
    Returns (admitted, transferred) patient lists.
    """
    def take_bed(p, n):
        i, empty = n - 1, state["slots"][n - 1] == EMPTY
        free = np.flatnonzero(empty & (state["bed_type"][i] == state["care"][p]))
        if len(free) == 0:
            free = np.flatnonzero(empty & (state["bed_type"][i] == config.BED_FLEX))
        if len(free) == 0:
            raise RuntimeError(f"Capacity violated: P{p + 1} -> NH{n}")
        b = free[0]
        state["slots"][i, b] = p
        state["bed_since"][i, b] = state["day"]
        state["bed_end"][i, b] = state["day"] + int(los_days(n, state["los_u"][p, i]))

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
        state["bed_since"][n, b] = state["bed_end"][n, b] = NEVER
    state["loc"][admitted + transferred] = actions[admitted + transferred]
    return admitted, transferred


def advance_day(state, exo, d):
    """
    Advances the clock by Delta = 1 day using exogenous draws exo[*][d]:
    waiting times grow, waiting patients may abandon (rate theta(w) = theta_0 (1 + w/30), rising
    with waiting time), residents whose stay ends leave (bed_end reached), and new patients
    arrive (Poisson, rate lambda) for the next decision epoch.
    """
    waiting = state["status"] == WAITING
    state["wait"][waiting] += config.DELTA_DAYS

    abandoned = np.flatnonzero(waiting & (exo["u_ab"][d] < config.daily_abandon_prob(state["wait"])))
    state["status"][abandoned] = LEFT
    penalty = len(abandoned) * config.ABANDONMENT_PENALTY

    departs = (state["slots"] != EMPTY) & (state["bed_end"] <= state["day"] + 1)
    for p in state["slots"][departs]:
        if p >= 0:
            state["status"][p] = LEFT
            state["loc"][p] = 0
    state["slots"][departs] = EMPTY
    state["bed_since"][departs] = state["bed_end"][departs] = NEVER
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
