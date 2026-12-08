import torch
import numpy as np
import config

def construct_state_tensor(wait_times, locations, preferences, capacities):
    """
    Constructs the full state vector supplied to NeSy_RL including temporal features:
    - Current queue wait times vector (100)
    - Current patient locations (100)
    - Patient preference matrix flattened (500)
    - Current bed capacities (4)
    - 7-day expected arrival volume [lambda * 7] (1)
    - 7-day expected bed release probability per home [1 - e^(-7*mu)] (4)
    """
    state_components = [
        wait_times,
        locations.float(),
        preferences.flatten(),
        capacities,
        config.EXPECTED_ARRIVALS_7DAY,
        config.BED_RELEASE_PROB_7DAY
    ]
    return torch.cat(state_components).unsqueeze(0)


def compute_symbolic_mask(num_patients, num_homes, bed_capacities, current_locations):
    """Constructs a binary action mask enforcing capacity & non-returnability rules."""
    mask = torch.ones((num_patients, num_homes + 1), dtype=torch.float32)
    
    # Rule 1: Capacity Limit (c_n == 0 -> block facility n for all patients)
    for n in range(1, num_homes + 1):
        if bed_capacities[n - 1] <= 0:
            mask[:, n] = 0.0
            
    # Rule 2: Non-Returnability Rule (l_p != 0 -> cannot return home n=0)
    for p in range(num_patients):
        if current_locations[p] != 0:
            mask[p, 0] = 0.0
            
    return mask


def apply_action_mask(logits, mask):
    """Overrides invalid entries (mask == 0) with -infinity before Softmax."""
    NEG_INF = -1e9
    if mask.dim() == 2 and logits.dim() == 3:
        mask = mask.unsqueeze(0)
    return torch.where(mask == 1.0, logits, torch.tensor(NEG_INF, device=logits.device))


def calculate_chapter5_reward(actions, wait_times, locations, preferences, penalty_K=config.REPLACEMENT_PENALTY_K):
    """Calculates immediate step utility reward R_t based on Chapter 5 equations."""
    total_reward = 0.0
    for p in range(len(actions)):
        n = int(actions[p])
        lp = int(locations[p])
        wp = float(wait_times[p])
        g_pn = float(preferences[p, n])
        
        # Rule 1: Patient stays in current location
        if n == lp:
            u_pn = 0.0
        # Rule 2: Move from home (l_p=0) to facility (n != 0)
        elif lp == 0 and n != 0:
            v_U = 0.1 * wp
            u_pn = g_pn + v_U
        # Rule 3: Transfer between temporary facilities
        elif lp != 0 and n != 0 and n != lp:
            g_plp = float(preferences[p, lp])
            u_pn = g_pn - g_plp - penalty_K
        else:
            u_pn = 0.0
            
        total_reward += u_pn
        
    return total_reward


def process_daily_discharges(locations, capacities, stay_durations):
    """
    RUNS AT THE START OF EACH DAY:
    Increments stay durations (s_p) and discharges patients reaching length of stay (30 days),
    making freed beds immediately available to BOTH solvers on that day.
    """
    new_locations = locations.clone()
    new_capacities = capacities.clone()
    new_stay_durations = stay_durations.clone()
    discharged_count = 0

    for p in range(len(new_locations)):
        loc = int(new_locations[p])
        if loc != 0:  # Patient occupies a bed
            new_stay_durations[p] += 1.0  # Advance stay duration by 1 day
            
            # Discharge condition: Reached length of stay OR daily hazard check
            reached_target_stay = new_stay_durations[p] >= config.MEAN_LENGTH_OF_STAY
            stochastic_discharge = np.random.rand() < config.MU

            if reached_target_stay or stochastic_discharge:
                new_locations[p] = 0           # Discharged from facility
                new_capacities[loc - 1] += 1.0 # BED FREED UP BEFORE DECISION PHASE!
                new_stay_durations[p] = 0.0
                discharged_count += 1

    return new_locations, new_capacities, new_stay_durations, discharged_count


def step_environment_after_allocation(actions, wait_times, current_locations, bed_capacities, stay_durations):
    """
    RUNS AFTER DECISION PHASE:
    Applies selected allocations, updates waiting times, and evaluates queue abandonments (theta).
    """
    new_locations = current_locations.clone()
    new_capacities = bed_capacities.clone()
    new_wait_times = wait_times.clone()
    new_stay_durations = stay_durations.clone()

    abandonment_count = 0
    penalty_sum = 0.0

    # Apply Action Placements
    for p in range(len(actions)):
        action = int(actions[p])
        old_loc = int(current_locations[p])

        if old_loc == 0 and action != 0:
            new_locations[p] = action
            new_capacities[action - 1] = max(0.0, new_capacities[action - 1] - 1.0)
            new_stay_durations[p] = 1.0  # Reset stay counter upon admission

    # Process Waiting Times & Abandonments for Unplaced Patients
    for p in range(len(new_locations)):
        loc = int(new_locations[p])
        if loc == 0:  # Waiting at home
            new_wait_times[p] += 1.0
            abandon_chance = config.THETA * new_wait_times[p]
            if np.random.rand() < min(0.35, abandon_chance):
                abandonment_count += 1
                penalty_sum += config.ABANDONMENT_PENALTY
                new_wait_times[p] = 0.0

    return new_wait_times, new_locations, new_capacities, abandonment_count, penalty_sum, new_stay_durations