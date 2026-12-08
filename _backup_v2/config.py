import torch
import numpy as np

# Set random seed for reproducible execution across models
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =====================================================================
# 1. TIME HORIZON & SYSTEM SCALE
# =====================================================================
SIMULATION_DAYS = 3     # Days executed in the real (evaluation) simulation
DELTA_DAYS = 1          # Decision epoch length Delta (rolling horizon step)
LOOKAHEAD_HORIZON = 7   # Proactive planning window (days) re-solved every epoch
NUM_PATIENTS = 100      # Patients already queued at t0 (P = 100)
NUM_HOMES = 4           # Nursing home facilities (N = 4)
TOTAL_BEDS = 80         # Aggregate regional capacity
BEDS_PER_HOME = TOTAL_BEDS // NUM_HOMES

# =====================================================================
# 2. CALIBRATED DOMAIN RATES
# =====================================================================
# Service / Discharge Rate (mu): 30-day mean length of stay (exponential LOS)
MEAN_LENGTH_OF_STAY = 30.0
MU = 1.0 / MEAN_LENGTH_OF_STAY
DAILY_DISCHARGE_PROB = float(1.0 - np.exp(-MU * DELTA_DAYS))

# Abandonment Rate (theta): 2-year mean queue tolerance (exponential patience)
MEAN_ABANDONMENT_TIME = 730.0
THETA = 1.0 / MEAN_ABANDONMENT_TIME
DAILY_ABANDON_PROB = float(1.0 - np.exp(-THETA * DELTA_DAYS))

# Arrival Rate (lambda): Offered load rho = 1.20 (Overloaded System)
OFFERED_LOAD_RHO = 1.20
LAMBDA_ARRIVAL = OFFERED_LOAD_RHO * TOTAL_BEDS * MU  # ~3.2 arrivals/day

# Pool of future arrivals (P101, P102, ...) pre-allocated so tensors keep a fixed size
ARRIVAL_POOL = int(np.ceil(2.0 * LAMBDA_ARRIVAL * (SIMULATION_DAYS + LOOKAHEAD_HORIZON)))
MAX_PATIENTS = NUM_PATIENTS + ARRIVAL_POOL

# 7-day bed release probability per occupied bed: 1 - e^(-7 mu)
BED_RELEASE_PROB_7DAY_VAL = float(1.0 - np.exp(-LOOKAHEAD_HORIZON * MU))
EXPECTED_ARRIVALS_7DAY_VAL = LAMBDA_ARRIVAL * LOOKAHEAD_HORIZON

# =====================================================================
# 3. REWARD & PENALTY CONSTANTS
# =====================================================================
REPLACEMENT_PENALTY_K = 1000.0  # Transfer penalty between facilities
ABANDONMENT_PENALTY = 500.0     # Penalty when an unplaced patient leaves the queue
WAIT_UTILITY_WEIGHT = 0.1       # v_U = 0.1 * w_p
# Immediate reward R_t = sum_p u_pn(l_p, w_p) x_pn. Set True to also subtract abandonment penalties.
ABANDONMENT_IN_REWARD = False

# =====================================================================
# 4. NeSy_RL HYPERPARAMETERS
# =====================================================================
TRAIN_EPISODES = 8000    # Training episodes (each = one LOOKAHEAD_HORIZON-day window)
EPISODES_PER_UPDATE = 8  # Episodes collected per PPO update
LEARNING_RATE = 3e-4     # Learning rate for Actor-Critic
GAMMA = 0.99             # Discount factor
GAE_LAMBDA = 0.95        # Generalized Advantage Estimation factor
CLIP_EPSILON = 0.2       # PPO clipping parameter
PPO_EPOCHS = 4           # Policy updates per rollout batch
ENTROPY_COEF = 0.01
LOG_EVERY_UPDATES = 50
REWARD_SCALE = 100.0     # Rewards divided by this during training only

# Rolling-horizon lookahead (MPC) over the trained policy
ROLLOUT_SAMPLED_CANDIDATES = 6  # Day-1 plans sampled from the PPO actor
ROLLOUT_SCENARIOS = 8           # Sampled 7-day futures per candidate (shared across candidates)
INCLUDE_BIP_CANDIDATE = True    # Also score the myopic BIP plan inside the lookahead

# =====================================================================
# 5. INITIAL SYSTEM STATE
# =====================================================================
# Initial open bed capacities across N=4 nursing homes (5 open beds per home);
# the remaining BEDS_PER_HOME - 5 beds are occupied by existing residents.
INIT_BED_CAPACITIES = torch.tensor([5.0, 5.0, 5.0, 5.0])

# Initial patient locations l_p (All 100 patients initially waiting at home = 0)
INIT_PATIENT_LOCATIONS = torch.zeros(NUM_PATIENTS, dtype=torch.long)

# Initial patient waiting times w_p (randomized between 1 and 180 days)
INIT_PATIENT_WAIT_TIMES = torch.tensor(
    np.random.randint(1, 180, size=NUM_PATIENTS).astype(np.float32)
)

# Patient Preference Matrix g_pn (Shape: 100 x 5)
prefs_matrix = np.zeros((NUM_PATIENTS, NUM_HOMES + 1), dtype=np.float32)
prefs_matrix[:, 1:] = np.random.randint(10, 51, size=(NUM_PATIENTS, NUM_HOMES))
INIT_PATIENT_PREFERENCES = torch.tensor(prefs_matrix)
