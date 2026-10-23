import torch
import numpy as np

# Set random seed for consistent patient generation
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =====================================================================
# 1. TIME HORIZON & SYSTEM SCALE (SCALED UP)
# =====================================================================
SIMULATION_DAYS = 7     # Days in one evaluation horizon
NUM_PATIENTS = 100      # Large-scale queued patient list (P = 100)
NUM_HOMES = 4           # Nursing home facilities available (N = 4)
TOTAL_BEDS = 80         # Aggregate regional bed capacity across all 4 homes

# =====================================================================
# 2. CALIBRATED DOMAIN RATES (HIGH ARRIVAL RATE)
# =====================================================================
# Service / Discharge Rate (mu): Exponential with 3-year mean (1095 days)
MEAN_LENGTH_OF_STAY = 1095.0
MU = 1.0 / MEAN_LENGTH_OF_STAY

# Abandonment Rate (theta): Exponential with 2-year mean (730 days)
MEAN_ABANDONMENT_TIME = 730.0
THETA = 1.0 / MEAN_ABANDONMENT_TIME

# Arrival Rate (lambda): Increased offered load rho = 1.20 (Overloaded System)
OFFERED_LOAD_RHO = 1.20
LAMBDA_ARRIVAL = OFFERED_LOAD_RHO * TOTAL_BEDS * MU  # ~0.0876 arrivals/day

# =====================================================================
# 3. REWARD & PENALTY CONSTANTS
# =====================================================================
REPLACEMENT_PENALTY_K = 1000.0  # Transfer penalty K
ABANDONMENT_PENALTY = 500.0     # Penalty when a patient leaves queue unplaced

# =====================================================================
# 4. PPO TRAINING HYPERPARAMETERS
# =====================================================================
TRAIN_EPISODES = 5000     # Increased training episodes for larger action space
LEARNING_RATE = 3e-4     # Learning rate for Actor-Critic
GAMMA = 0.99             # Discount factor
GAE_LAMBDA = 0.95        # Generalized Advantage Estimation factor
CLIP_EPSILON = 0.2       # PPO clipping parameter
PPO_EPOCHS = 4           # Policy updates per rollout batch

# =====================================================================
# 5. DYNAMIC INITIAL SYSTEM STATE GENERATION (P=100, N=4)
# =====================================================================
# Initial open bed capacities across N=4 nursing homes (e.g., 5 beds per home = 20 total)
INIT_BED_CAPACITIES = torch.tensor([5.0, 5.0, 5.0, 5.0])

# Initial patient locations l_p (All 100 patients initially waiting at home = 0)
INIT_PATIENT_LOCATIONS = torch.zeros(NUM_PATIENTS, dtype=torch.long)

# Initial patient waiting times w_p (randomized between 1 and 180 days)
INIT_PATIENT_WAIT_TIMES = torch.tensor(
    np.random.randint(1, 180, size=NUM_PATIENTS).astype(np.float32)
)

# Patient Preference Matrix g_pn (Shape: 100 x 5)
# Column 0 = Home (0.0), Columns 1..4 = Facility Preferences (random scores 10 to 50)
prefs_matrix = np.zeros((NUM_PATIENTS, NUM_HOMES + 1), dtype=np.float32)
prefs_matrix[:, 1:] = np.random.randint(10, 51, size=(NUM_PATIENTS, NUM_HOMES))
INIT_PATIENT_PREFERENCES = torch.tensor(prefs_matrix)