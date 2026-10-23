import torch
import numpy as np
import config

def compute_symbolic_mask(num_patients, num_homes, bed_capacities, current_locations):
    """Constructs binary action mask m_pn enforcing capacity & non-returnability rules."""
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
    """Calculates immediate step utility reward R_t based on Chapter 5 Eq. (5.1)."""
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


def step_environment(actions, wait_times, current_locations, bed_capacities):
    """Simulates 1 day of state transitions, wait time updates, and abandonments."""
    new_locations = current_locations.clone()
    new_capacities = bed_capacities.clone()
    new_wait_times = wait_times.clone()
    abandonment_count = 0
    penalty_sum = 0.0

    for p in range(len(actions)):
        action = int(actions[p])
        old_loc = int(current_locations[p])

        # Move from home to facility
        if old_loc == 0 and action != 0:
            new_locations[p] = action
            new_capacities[action - 1] = max(0.0, new_capacities[action - 1] - 1.0)
            
        # Remain at home -> increment wait time & sample abandonment (theta)
        elif old_loc == 0 and action == 0:
            new_wait_times[p] += 1.0
            abandon_chance = config.THETA * new_wait_times[p]
            if np.random.rand() < min(0.35, abandon_chance):
                abandonment_count += 1
                penalty_sum += config.ABANDONMENT_PENALTY
                new_wait_times[p] = 0.0

    return new_wait_times, new_locations, new_capacities, abandonment_count, penalty_sum