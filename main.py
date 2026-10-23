import torch
import numpy as np
import config
from symbolic_rules import step_environment
from ppo_agent import MaskedPPOAgent, PPOTrainer, PPOTester
from bip_solver import MyopicBIPSolver

def format_allocation_changes(day, actions, prev_locations):
    """
    Identifies and formats patient location movements on a given day.
    """
    moves = []
    for p_idx, (new_loc, old_loc) in enumerate(zip(actions, prev_locations)):
        if new_loc != old_loc:
            from_str = "Home" if old_loc == 0 else f"NH{old_loc}"
            to_str = "Home" if new_loc == 0 else f"NH{new_loc}"
            moves.append(f"P{p_idx+1} [{from_str} -> {to_str}]")
    
    if not moves:
        return f"  Day {day}: No Policy Changes (All patients remain in current state)"
    return f"  Day {day}: " + ", ".join(moves)


def run_bip_baseline_with_tracking(bip_solver):
    print("\n" + "=" * 75)
    print(" BIP POLICY DECISION TRACKER")
    print("=" * 75)
    
    wait_times = config.INIT_PATIENT_WAIT_TIMES.clone()
    locations = config.INIT_PATIENT_LOCATIONS.clone()
    capacities = config.INIT_BED_CAPACITIES.clone()

    total_reward = 0.0
    total_abandonments = 0
    bip_history = []

    for day in range(1, config.SIMULATION_DAYS + 1):
        prev_locations = locations.numpy().copy()
        
        actions_bip, step_reward = bip_solver.solve(
            wait_times, locations, config.INIT_PATIENT_PREFERENCES, capacities
        )
        
        # Track Policy Log
        change_log = format_allocation_changes(day, actions_bip, prev_locations)
        print(change_log)
        bip_history.append(actions_bip.copy())

        wait_times, locations, capacities, abandonments, penalty = step_environment(
            actions_bip, wait_times, locations, capacities
        )

        net_step_utility = step_reward - penalty
        total_reward += net_step_utility
        total_abandonments += abandonments

    return total_reward, total_abandonments, bip_history


def run_ppo_testing_with_tracking(tester):
    print("\n" + "=" * 75)
    print("  NeSy RL POLICY DECISION TRACKER")
    print("=" * 75)
    
    wait_times = config.INIT_PATIENT_WAIT_TIMES.clone()
    locations = config.INIT_PATIENT_LOCATIONS.clone()
    capacities = config.INIT_BED_CAPACITIES.clone()

    total_reward = 0.0
    total_abandonments = 0
    ppo_history = []

    for day in range(1, config.SIMULATION_DAYS + 1):
        prev_locations = locations.numpy().copy()
        
        state_comp = [wait_times, locations.float(), config.INIT_PATIENT_PREFERENCES.flatten(), capacities]
        s_t = torch.cat(state_comp).unsqueeze(0)
        mask = config.compute_symbolic_mask if hasattr(config, 'compute_symbolic_mask') else None
        
        from symbolic_rules import compute_symbolic_mask
        mask = compute_symbolic_mask(config.NUM_PATIENTS, config.NUM_HOMES, capacities, locations).unsqueeze(0)

        with torch.no_grad():
            dist, _ = tester.agent.policy(s_t, mask)
            actions = torch.argmax(dist.probs, dim=-1).squeeze(0).numpy()

        # Track Policy Log
        change_log = format_allocation_changes(day, actions, prev_locations)
        print(change_log)
        ppo_history.append(actions.copy())

        step_reward = config.calculate_chapter5_reward if hasattr(config, 'calculate_chapter5_reward') else None
        from symbolic_rules import calculate_chapter5_reward
        step_reward = calculate_chapter5_reward(actions, wait_times, locations, config.INIT_PATIENT_PREFERENCES)

        wait_times, locations, capacities, abandonments, penalty = step_environment(
            actions, wait_times, locations, capacities
        )

        net_step_utility = step_reward - penalty
        total_reward += net_step_utility
        total_abandonments += abandonments

    return total_reward, total_abandonments, ppo_history


def print_side_by_side_divergence(bip_history, ppo_history):
    print("\n" + "=" * 75)
    print("          DIRECT POLICY DIVERGENCE ANALYSIS (DAY BY DAY)")
    print("=" * 75)
    
    for day in range(config.SIMULATION_DAYS):
        bip_act = bip_history[day]
        ppo_act = ppo_history[day]
        
        differences = []
        for p in range(config.NUM_PATIENTS):
            if bip_act[p] != ppo_act[p]:
                bip_choice = "Home" if bip_act[p] == 0 else f"NH{bip_act[p]}"
                ppo_choice = "Home" if ppo_act[p] == 0 else f"NH{ppo_act[p]}"
                differences.append(f"Patient {p+1}: [BIP -> {bip_choice} | PPO -> {ppo_choice}]")
                
        print(f"Day {day+1}: {len(differences)} allocation divergence(s)")
        if differences:
            # Print top 5 divergent decisions per day
            for diff in differences[:5]:
                print(f"   └── {diff}")
            if len(differences) > 5:
                print(f"   └── ... and {len(differences) - 5} more patient policy differences.")


def main():
    print("=" * 75)
    print("  7-DAY COMPARATIVE SIMULATION WITH POLICY TRACKING")
    print("=" * 75)

    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    state_components = [
        config.INIT_PATIENT_WAIT_TIMES, 
        config.INIT_PATIENT_LOCATIONS.float(), 
        config.INIT_PATIENT_PREFERENCES.flatten(), 
        config.INIT_BED_CAPACITIES
    ]
    state_tensor = torch.cat(state_components).unsqueeze(0)
    state_dim = state_tensor.shape[1]

    agent = MaskedPPOAgent(state_dim=state_dim)
    #trainer = PPOTrainer(agent)
    tester = PPOTester(agent)
    bip_solver = MyopicBIPSolver()

    # 1. Train PPO
    #trainer.train_episodes(num_episodes=config.TRAIN_EPISODES)

    # 2. Test BIP with Allocation Tracking
    bip_reward, bip_abandonments, bip_history = run_bip_baseline_with_tracking(bip_solver)

    # Reset Seed
    np.random.seed(config.RANDOM_SEED)

    # 3. Test PPO with Allocation Tracking
    ppo_reward, ppo_abandonments, ppo_history = run_ppo_testing_with_tracking(tester)

    # 4. Compare Policy Divergence Side-by-Side
    print_side_by_side_divergence(bip_history, ppo_history)

    # 5. Summary Performance Table
    print("\n" + "=" * 75)
    print("                    7-DAY PERFORMANCE COMPARISON SUMMARY")
    print("=" * 75)
    print(f"{'Performance Metric':<30} | {'BIP (Existing)':<20} | {'NeSy RL':<20}")
    print("-" * 75)
    print(f"{'Total Cumulative Utility (R)':<30} | {bip_reward:<20.2f} | {ppo_reward:<20.2f}")
    print(f"{'Total Patient Abandonments (th)':<30} | {bip_abandonments:<20} | {ppo_abandonments:<20}")
    
    diff_reward = ppo_reward - bip_reward
    pct_improvement = (diff_reward / abs(bip_reward) * 100) if bip_reward != 0 else 0
    print(f"{'Net Utility Improvement':<30} | {'N/A':<20} | +{diff_reward:.2f} ({pct_improvement:+.1f}%)")
    print("=" * 75)


if __name__ == "__main__":
    main()