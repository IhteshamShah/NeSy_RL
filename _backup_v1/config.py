import torch
import numpy as np

# Set random seed for reproducible execution across models
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =====================================================================
# 1. TIME HORIZON & SYSTEM SCALE
# =====================================================================
SIMULATION_DAYS = 3     # 3-Day Daily Comparative Horizon
LOOKAHEAD_HORIZON = 7   # Temporal MPC planning horizon (7 days)
NUM_PATIENTS = 100      # Queued patient scale (P = 100)
NUM_HOMES = 4           # Nursing home facilities (N = 4)
TOTAL_BEDS = 80         # Aggregate regional capacity

# =====================================================================
# 2. CALIBRATED DOMAIN RATES & TEMPORAL LOOKAHEAD FEATURES
# =====================================================================
# Service / Discharge Rate (mu): 30-day mean length of stay for dynamic turnover
MEAN_LENGTH_OF_STAY = 30.0
MU = 1.0 / MEAN_LENGTH_OF_STAY  # ~0.0333 discharges/bed/day

# Abandonment Rate (theta): 2-year mean queue tolerance
MEAN_ABANDONMENT_TIME = 730.0
THETA = 1.0 / MEAN_ABANDONMENT_TIME

# Arrival Rate (lambda): Offered load rho = 1.20 (Overloaded System)
OFFERED_LOAD_RHO = 1.20
LAMBDA_ARRIVAL = OFFERED_LOAD_RHO * TOTAL_BEDS * MU  # ~3.2 arrivals/day

# --- TEMPORAL LOOKAHEAD STATE FEATURES ---
# 1. 7-Day Expected Arrival Volume: lambda * 7
EXPECTED_ARRIVALS_7DAY = torch.tensor([LAMBDA_ARRIVAL * LOOKAHEAD_HORIZON], dtype=torch.float32)

# 2. 7-Day Expected Bed Release Probability per Home: (1 - e^(-7 * mu))
BED_RELEASE_PROB_7DAY_VAL = float(1.0 - np.exp(-LOOKAHEAD_HORIZON * MU))
BED_RELEASE_PROB_7DAY = torch.full((NUM_HOMES,), BED_RELEASE_PROB_7DAY_VAL, dtype=torch.float32)

# =====================================================================
# 3. REWARD & PENALTY CONSTANTS
# =====================================================================
REPLACEMENT_PENALTY_K = 1000.0  # Transfer penalty between facilities
ABANDONMENT_PENALTY = 500.0     # Penalty when an unplaced patient leaves the queue

# =====================================================================
# 4. NeSy_RL HYPERPARAMETERS
# =====================================================================
TRAIN_EPISODES = 500     # Training episodes for neural network convergence
LEARNING_RATE = 3e-4     # Learning rate for Actor-Critic
GAMMA = 0.99             # Discount factor
GAE_LAMBDA = 0.95        # Generalized Advantage Estimation factor
CLIP_EPSILON = 0.2       # PPO clipping parameter
PPO_EPOCHS = 4           # Policy updates per rollout batch

# =====================================================================
# 5. INITIAL SYSTEM STATE
# =====================================================================
# Initial open bed capacities across N=4 nursing homes (5 open beds per home)
INIT_BED_CAPACITIES = torch.tensor([5.0, 5.0, 5.0, 5.0])

# Initial patient locations l_p (All 100 patients initially waiting at home = 0)
INIT_PATIENT_LOCATIONS = torch.zeros(NUM_PATIENTS, dtype=torch.long)

# Initial patient waiting times w_p (randomized between 1 and 180 days)
INIT_PATIENT_WAIT_TIMES = torch.tensor(
    np.random.randint(1, 180, size=NUM_PATIENTS).astype(np.float32)
)

# Initial stay durations s_p for placed patients (centered near end of 30-day target)
INIT_PATIENT_STAY_DURATIONS = torch.tensor(
    np.random.uniform(25.0, 29.5, size=NUM_PATIENTS).astype(np.float32)
)

# Patient Preference Matrix g_pn (Shape: 100 x 5)
prefs_matrix = np.zeros((NUM_PATIENTS, NUM_HOMES + 1), dtype=np.float32)
prefs_matrix[:, 1:] = np.random.randint(10, 51, size=(NUM_PATIENTS, NUM_HOMES))
INIT_PATIENT_PREFERENCES = torch.tensor(prefs_matrix)