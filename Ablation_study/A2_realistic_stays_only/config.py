import torch
import numpy as np

# =====================================================================
# ABLATION SWITCHES (Ablation_study): each realistic feature can be turned off on its own
#   point 1  ENABLE_BED_TYPES       somatic / PG / flexible beds (off: every bed is flexible)
#   point 2  ENABLE_REALISTIC_LOS   planned rehab stays + Gamma long-term stays
#                                   (off: memoryless exponential stays, no planned discharges)
#   point 4  ENABLE_URGENT_HOSPITAL 20% high urgency waiting at 25/day
#                                   (off: 10% high urgency waiting at 5/day)
# =====================================================================
ABLATION_NAME = "A2_realistic_stays_only"
ENABLE_BED_TYPES = False
ENABLE_REALISTIC_LOS = True
ENABLE_URGENT_HOSPITAL = False

# Set random seed for reproducible execution across models
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =====================================================================
# 1. TIME HORIZON & SYSTEM SCALE
# =====================================================================
SIMULATION_DAYS = 14    # Days executed in the real (evaluation) simulation in main.py
DELTA_DAYS = 1          # Decision epoch length Delta (rolling horizon step)
LOOKAHEAD_HORIZON = 7   # Rolling planning window: every day NeSy_RL looks 7 days ahead, executes
                        # only today's decisions, and re-plans tomorrow (it is NOT an episode end)
NUM_PATIENTS = 100      # Patients already queued at t0 (P = 100)
NUM_HOMES = 4           # Nursing home facilities (N = 4)
TOTAL_BEDS = 80         # Aggregate regional capacity
BEDS_PER_HOME = TOTAL_BEDS // NUM_HOMES

# =====================================================================
# 2. CALIBRATED DOMAIN RATES
# =====================================================================
# Service / Discharge Rate (mu_n): exponential LOS, heterogeneous per home
# (NH1 short-stay/rehab ... NH4 long-stay), averaging ~30 days.
MEAN_LENGTH_OF_STAY_PER_HOME = np.array([18.0, 26.0, 34.0, 42.0])
MU_PER_HOME = 1.0 / MEAN_LENGTH_OF_STAY_PER_HOME
MEAN_LENGTH_OF_STAY = 30.0
MU = 1.0 / MEAN_LENGTH_OF_STAY
DAILY_DISCHARGE_PROB_PER_HOME = 1.0 - np.exp(-MU_PER_HOME * DELTA_DAYS)

# --- REALISTIC LENGTHS OF STAY (point 2) ---
# NH1 is a short-stay REHABILITATION home: every stay is planned, 12-24 days (uniform), and
# the planned discharge day is known from admission on (it is part of the state).
# NH2-NH4 are LONG-TERM care: length of stay ~ Gamma(shape=2) with the means above. The
# chance of leaving rises with the time already spent, so a resident's elapsed stay is
# informative, but the actual discharge day is NOT known in advance: the planner only knows
# the distribution and each resident's elapsed stay. The BIP uses only the beds free now.
REHAB_HOME = 1
REHAB_LOS_RANGE = (12, 24)            # inclusive, days
LONG_TERM_LOS_SHAPE = 2.0             # Gamma shape (> 1: discharge risk grows with stay)

# --- CARE TYPES AND BED TYPES (point 1) ---
# Patients need SOMATIC (physical) or PSYCHOGERIATRIC (dementia) care. Each bed is SOMATIC,
# PSYCHOGERIATRIC (PG) or FLEXIBLE (can serve either). A patient may only take a bed of their
# own type or a flexible bed; dedicated beds are used before flexible ones.
CARE_TYPES = ["somatic", "PG"]
CARE_TYPE_PROBS = [0.6, 0.4]
SOMATIC, PG = 0, 1
BED_SOMATIC, BED_PG, BED_FLEX = 0, 1, 2
BED_TYPE_COUNTS = [      # beds per home: (somatic, PG, flexible), each row sums to BEDS_PER_HOME
    (14, 2, 4),          # NH1 rehabilitation: mostly somatic
    (8, 8, 4),
    (6, 10, 4),
    (8, 8, 4),
] if ENABLE_BED_TYPES else [(0, 0, BEDS_PER_HOME)] * NUM_HOMES   # point 1 off: all beds flexible

# Abandonment hazard grows with waiting time w_p (patience runs out the longer one waits):
#   theta(w) = THETA_0 * (1 + w / ABANDON_WAIT_SCALE)      per day
#   P(abandon today | w) = 1 - e^(-theta(w) * Delta)
# THETA_0 = 1/1460: about 0.07%/day for a new arrival, 0.27%/day after 90 days,
# 0.48%/day after 180 days (the old constant rate was 1/730, about 0.14%/day for everyone).
THETA_0 = 1.0 / 1460.0
ABANDON_WAIT_SCALE = 30.0      # the hazard rises by THETA_0 for every 30 days waited


def daily_abandon_prob(wait):
    """P(a waiting patient with waiting time w leaves the list today) = 1 - e^(-theta(w) Delta)."""
    theta = THETA_0 * (1.0 + np.asarray(wait, dtype=np.float64) / ABANDON_WAIT_SCALE)
    return 1.0 - np.exp(-theta * DELTA_DAYS)

# Arrival Rate (lambda): Offered load rho = 1.20 (Overloaded System)
OFFERED_LOAD_RHO = 1.20
LAMBDA_ARRIVAL = OFFERED_LOAD_RHO * TOTAL_BEDS * MU  # ~3.2 arrivals/day

# Pool of future arrivals (P101, P102, ...) pre-allocated so tensors keep a fixed size
EVAL_DAYS = 14          # Days per world in the multi-seed evaluation (evaluate.py)
EVAL_SEEDS = 40         # Number of independent worlds in the evaluation
TRAIN_EPISODE_DAYS = 14     # Length of a PPO training rollout (truncated with a value bootstrap)
TRAIN_WARMUP_MAX_DAYS = 7   # Each rollout starts after 0..7 BIP-run days, so later-day states are seen
ARRIVAL_POOL = int(np.ceil(2.0 * LAMBDA_ARRIVAL * max(SIMULATION_DAYS + LOOKAHEAD_HORIZON,
                                                      EVAL_DAYS + LOOKAHEAD_HORIZON,
                                                      TRAIN_WARMUP_MAX_DAYS + TRAIN_EPISODE_DAYS)))
MAX_PATIENTS = NUM_PATIENTS + ARRIVAL_POOL

# 7-day bed release probability per occupied bed: 1 - e^(-7 mu_n)
BED_RELEASE_PROB_7DAY_PER_HOME = 1.0 - np.exp(-LOOKAHEAD_HORIZON * MU_PER_HOME)
EXPECTED_ARRIVALS_7DAY_VAL = LAMBDA_ARRIVAL * LOOKAHEAD_HORIZON

# =====================================================================
# 3. REWARD & PENALTY CONSTANTS
# =====================================================================
REPLACEMENT_PENALTY_K = 1000.0  # Utility assigned to moves forbidden by the symbolic rules
ABANDONMENT_PENALTY = 100.0     # Penalty when an unplaced patient leaves the queue
WAIT_UTILITY_WEIGHT = 0.1       # v_U = 0.1 * w_p
# --- URGENCY CLASSES (index 0=low, 1=high) ---
URGENCY_LEVELS = ["low", "high"]
URGENCY_PROBS = [0.8, 0.2] if ENABLE_URGENT_HOSPITAL else [0.9, 0.1]   # Class mix of arriving (and initial) patients
URGENCY_ADMISSION_BONUS = [0.0, 80.0]            # Added to u_pn when admitted
# Small penalty for every day on the waiting list, scaled by urgency class
WAITING_DAILY_PENALTY = 1.0
URGENCY_WAITING_MULTIPLIER = [3.0, 25.0] if ENABLE_URGENT_HOSPITAL else [3.0, 5.0]  # high 25/day = waiting in a hospital bed (point 4)
URGENCY_WAITING_COST = [WAITING_DAILY_PENALTY * m for m in URGENCY_WAITING_MULTIPLIER]  # c_k per day

# --- PREFERENCES: each patient has exactly ONE preferred home n*_p ---
PREFERRED_HOME_PREF_RANGE = (60, 91)   # g_{p n*}; every other home has g_pn = 0
# Skewed demand: 3 in 4 patients prefer NH4 (longest stays, so its beds rarely free up).
# Preferred beds become scarce, which makes temporary placement + transfer a real decision.
PREFERRED_HOME_PROBS = [0.05, 0.10, 0.10, 0.75]

# --- TEMPORARY PLACEMENT & TRANSFER TO THE PREFERRED HOME ---
# A patient admitted to a non-preferred home is placed TEMPORARILY and stays on the transfer
# list; once a bed frees at the preferred home they can be transferred there PERMANENTLY.
PREFERRED_HOME_BONUS = 40.0     # Extra utility when (finally) placed at the preferred home
TEMP_TRANSFER_COST = 5.0        # Cost of a transfer temporary -> preferred home
# Smaller transfer cost when the transfer happens within EARLY_TRANSFER_WINDOW_DAYS days of
# the initial temporary placement (days counted as decision day - placement day).
EARLY_TRANSFER_WINDOW_DAYS = 5
EARLY_TRANSFER_COST = 5.0       # equal to TEMP_TRANSFER_COST: the 5-day window currently has no effect
# Cost per day a patient stays in a temporary (non-preferred) bed, by urgency class (low, high)
TEMPORARY_DAILY_COST_PER_URGENCY = [2.0, 1.0]
# Transfer priority (symbolic rule): a bed that is free at home n goes first to temporary
# residents who prefer n (transfer to their permanent home), before any waiting patient.
TRANSFER_PRIORITY = True

# Immediate reward R_t = sum_p u_pn(l_p, w_p) x_pn - ABANDONMENT_PENALTY * (#patients who leave
# the waiting list that day). Used in PPO training, in the lookahead scores and in evaluation.
ABANDONMENT_IN_REWARD = True

# =====================================================================
# 4. NeSy_RL HYPERPARAMETERS
# =====================================================================
TRAIN_EPISODES = 6400    # Training rollouts of TRAIN_EPISODE_DAYS days (200 updates x 32 episodes)
EPISODES_PER_UPDATE = 32 # Episodes collected per PPO update (larger batch = less noisy gradient)
LEARNING_RATE = 3e-4     # Learning rate for Actor-Critic
GAMMA = 0.99             # Discount factor
GAE_LAMBDA = 0.95        # Generalized Advantage Estimation factor
CLIP_EPSILON = 0.2       # PPO clipping parameter
PPO_EPOCHS = 4           # Policy updates per rollout batch
ENTROPY_COEF = 0.01
LOG_EVERY_UPDATES = 20
REWARD_SCALE = 10000.0   # Rewards divided by this in training: bootstrapped values ~ daily reward / (1 - gamma)
BC_EPISODES = 300        # Warm start: behaviour-cloning episodes imitating the BIP
BC_EPOCHS = 60
BC_LEARNING_RATE = 3e-4 # Warm-start learning rate (1e-3 made the imitation loss rise)
PPO_LEARNING_RATE = 5e-5 # Fine-tuning learning rate after the warm start
# Variance reduction: each training episode is also played by the BIP on the SAME start state
# and the SAME random events; PPO is trained on the daily reward difference r_t - r_t(BIP).
# BIP's rewards do not depend on the agent's actions, so the best policy is unchanged, but the
# luck of the world (discharges, arrivals, abandonments) largely cancels out.
PPO_BIP_BASELINE = True

# Rolling-horizon lookahead (MPC) over the trained policy
ROLLOUT_SAMPLED_CANDIDATES = 6  # Day-1 plans sampled from the PPO actor
ROLLOUT_SCENARIOS = 32          # Sampled 7-day futures per candidate (shared across candidates)
# Base policy that plays days 2..H inside each lookahead scenario: "bip" (stable, accurate
# valuation of the day-1 decision) or "actor" (the trained PPO policy).
ROLLOUT_BASE_POLICY = "bip"
# A candidate replaces the BIP plan only if its paired mean gain over the BIP plan exceeds
# ROLLOUT_MIN_Z standard errors (guards against picking plans that only look better by noise).
ROLLOUT_MIN_Z = 1.0
INCLUDE_BIP_CANDIDATE = True    # Also score the myopic BIP plan inside the lookahead
INCLUDE_DEFERRAL_CANDIDATE = True  # Symbolic rule: defer patients whose preferred home frees up soon
POLICY_PATH = "nesy_policy.pt"     # Trained NeSy_RL weights (written by main.py, read by evaluate.py)
VERBOSE_DAILY_LOG = False          # False: compact daily log (allocations + divergences only);
                                   # True: also arrivals, expected discharges, candidate plans
RETRAIN_POLICY = False             # main.py reuses POLICY_PATH if it exists; True forces retraining

# =====================================================================
# 5. INITIAL SYSTEM STATE
# =====================================================================
# Initial open bed capacities across N=4 nursing homes (5 open beds per home);
# the remaining BEDS_PER_HOME - 5 beds are occupied by existing residents.
INIT_BED_CAPACITIES = torch.tensor([5.0, 5.0, 5.0, 5.0])

# Initial patient locations l_p (All 100 patients initially waiting at home = 0)
INIT_PATIENT_LOCATIONS = torch.zeros(NUM_PATIENTS, dtype=torch.long)

# Initial patient waiting times w_p: on day 1 every queued patient has already waited a
# different time (randomized between 1 and 180 days); new arrivals start at w_p = 0.
INIT_PATIENT_WAIT_TIMES = torch.tensor(
    np.random.randint(1, 180, size=NUM_PATIENTS).astype(np.float32)
)

def sample_preferences(rng, count):
    """g_pn: exactly one preferred home with g > 0; all other homes (and Home, column 0) are 0."""
    prefs = np.zeros((count, NUM_HOMES + 1), dtype=np.float32)
    preferred = rng.choice(NUM_HOMES, size=count, p=PREFERRED_HOME_PROBS)
    prefs[np.arange(count), preferred + 1] = rng.integers(*PREFERRED_HOME_PREF_RANGE, size=count)
    return prefs


def sample_urgency(rng, count):
    return rng.choice(len(URGENCY_LEVELS), size=count, p=URGENCY_PROBS)


def sample_care_type(rng, count):
    return rng.choice(len(CARE_TYPES), size=count, p=CARE_TYPE_PROBS)


_init_rng = np.random.default_rng(RANDOM_SEED)

# Patient Preference Matrix g_pn (Shape: 100 x 5)
INIT_PATIENT_PREFERENCES = torch.tensor(sample_preferences(_init_rng, NUM_PATIENTS))

# Urgency class of the initially queued patients
INIT_PATIENT_URGENCY = sample_urgency(_init_rng, NUM_PATIENTS)

# Care type (somatic / PG) of the initially queued patients
INIT_PATIENT_CARE = sample_care_type(_init_rng, NUM_PATIENTS)
