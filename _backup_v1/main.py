import csv
import torch
import numpy as np
import config
from symbolic_rules import (
    construct_state_tensor,
    compute_symbolic_mask, 
    calculate_chapter5_reward, 
    process_daily_discharges, 
    step_environment_after_allocation
)
from ppo_agent import MaskedPPOAgent, PPOTrainer
from bip_solver import MyopicBIPSolver

TOTAL_SIMULATION_DAYS = config.SIMULATION_DAYS


def print_same_day_comparison(day, bip_actions, nesy_actions, prev_locations, cap_before, freed_beds):
    """
    Prints a direct, side-by-side comparison of allocations made by BIP_technique and NeSy_RL
    on the EXACT SAME DAY under the EXACT SAME START-OF-DAY AVAILABLE BEDS.
    """
    cap_before_str = ", ".join([f"NH{i+1}: {int(c)}" for i, c in enumerate(cap_before)])
    
    bip_moves = []
    for p_idx, (new_loc, old_loc) in enumerate(zip(bip_actions, prev_locations)):
        if new_loc != old_loc:
            to_str = f"NH{new_loc}"
            bip_moves.append(f"P{p_idx+1}->{to_str}")

    nesy_moves = []
    for p_idx, (new_loc, old_loc) in enumerate(zip(nesy_actions, prev_locations)):
        if new_loc != old_loc:
            to_str = f"NH{new_loc}"
            nesy_moves.append(f"P{p_idx+1}->{to_str}")

    divergence = []
    for p_idx in range(len(bip_actions)):
        if bip_actions[p_idx] != nesy_actions[p_idx]:
            b_choice = "Home" if bip_actions[p_idx] == 0 else f"NH{bip_actions[p_idx]}"
            n_choice = "Home" if nesy_actions[p_idx] == 0 else f"NH{nesy_actions[p_idx]}"
            divergence.append(f"P{p_idx+1}: [BIP_technique={b_choice} | NeSy_RL={n_choice}]")

    print("\n" + "=" * 80)
    print(f"  SAME-DAY COMPARISON LOG: DAY {day}")
    print("=" * 80)
    print(f"  Start-of-Day Bed Availability ({freed_beds} newly freed): [{cap_before_str}]")
    print(f"  BIP_technique Allocations ({len(bip_moves)}): " + (", ".join(bip_moves) if bip_moves else "None"))
    print(f"  NeSy_RL Allocations       ({len(nesy_moves)}): " + (", ".join(nesy_moves) if nesy_moves else "None"))
    print(f"  Policy Divergences ({len(divergence)} patients):")
    if divergence:
        for div in divergence[:6]:
            print(f"     └── {div}")
        if len(divergence) > 6:
            print(f"     └── ... and {len(divergence) - 6} more policy differences.")
    else:
        print("     └── Identical allocations across both techniques.")


def run_comparative_rolling_horizon(bip_solver, agent):
    print("\n" + "=" * 80)
    print("  EXECUTING DAILY ROLLING-HORIZON COMPARATIVE SIMULATION")
    print("  (Both techniques operate on the same daily dynamic bed turnover)")
    print("=" * 80)

    # Maintain parallel independent state trajectories starting from identical initial conditions
    bip_wait_times = config.INIT_PATIENT_WAIT_TIMES.clone()
    bip_locations = config.INIT_PATIENT_LOCATIONS.clone()
    bip_capacities = config.INIT_BED_CAPACITIES.clone()
    bip_stay_durations = config.INIT_PATIENT_STAY_DURATIONS.clone()

    nesy_wait_times = config.INIT_PATIENT_WAIT_TIMES.clone()
    nesy_locations = config.INIT_PATIENT_LOCATIONS.clone()
    nesy_capacities = config.INIT_BED_CAPACITIES.clone()
    nesy_stay_durations = config.INIT_PATIENT_STAY_DURATIONS.clone()

    bip_total_reward, bip_total_abandonments = 0.0, 0
    nesy_total_reward, nesy_total_abandonments = 0.0, 0

    bip_history, nesy_history = [], []
    bip_stats, nesy_stats = [], []

    for current_day in range(1, TOTAL_SIMULATION_DAYS + 1):
        # ---------------------------------------------------------------------
        # 1. Start-of-Day Discharges (Freed beds become available for Day t)
        # ---------------------------------------------------------------------
        bip_locations, bip_capacities, bip_stay_durations, freed_bip = process_daily_discharges(
            bip_locations, bip_capacities, bip_stay_durations
        )
        nesy_locations, nesy_capacities, nesy_stay_durations, freed_nesy = process_daily_discharges(
            nesy_locations, nesy_capacities, nesy_stay_durations
        )

        bip_prev_locs = bip_locations.numpy().copy()
        nesy_prev_locs = nesy_locations.numpy().copy()
        cap_before_bip = bip_capacities.numpy().copy()

        # ---------------------------------------------------------------------
        # 2. Execute BIP_technique Decision (Myopic single-period solver)
        # ---------------------------------------------------------------------
        actions_bip, bip_step_reward = bip_solver.solve(
            bip_wait_times, bip_locations, config.INIT_PATIENT_PREFERENCES, bip_capacities
        )
        bip_history.append(actions_bip.copy())

        # ---------------------------------------------------------------------
        # 3. Execute NeSy_RL Decision (Proactive 7-day MPC lookahead)
        # ---------------------------------------------------------------------
        current_state_tuple = (nesy_wait_times, nesy_locations, nesy_capacities, nesy_stay_durations)
        proactive_plan = agent.plan_horizon(current_state_tuple, horizon=config.LOOKAHEAD_HORIZON)
        actions_nesy = proactive_plan[0]  # Take today's decision (Day 0 of horizon)
        nesy_history.append(actions_nesy.copy())
        nesy_step_reward = calculate_chapter5_reward(actions_nesy, nesy_wait_times, nesy_locations, config.INIT_PATIENT_PREFERENCES)

        # ---------------------------------------------------------------------
        # 4. Print Same-Day Direct Comparison
        # ---------------------------------------------------------------------
        print_same_day_comparison(
            current_day, actions_bip, actions_nesy, bip_prev_locs, cap_before_bip, freed_bip
        )

        # ---------------------------------------------------------------------
        # 5. Apply Decisions & Step Environment forward 1 day
        # ---------------------------------------------------------------------
        bip_wait_times, bip_locations, bip_capacities, bip_ab, bip_pen, bip_stay_durations = step_environment_after_allocation(
            actions_bip, bip_wait_times, bip_locations, bip_capacities, bip_stay_durations
        )
        nesy_wait_times, nesy_locations, nesy_capacities, nesy_ab, nesy_pen, nesy_stay_durations = step_environment_after_allocation(
            actions_nesy, nesy_wait_times, nesy_locations, nesy_capacities, nesy_stay_durations
        )

        bip_net_utility = bip_step_reward - bip_pen
        bip_total_reward += bip_net_utility
        bip_total_abandonments += bip_ab

        nesy_net_utility = nesy_step_reward - nesy_pen
        nesy_total_reward += nesy_net_utility
        nesy_total_abandonments += nesy_ab

        bip_stats.append({
            "Day": current_day,
            "StepUtility": bip_net_utility,
            "CumulativeUtility": bip_total_reward,
            "Abandonments": bip_ab,
            "RemainingCapacities": bip_capacities.numpy().tolist()
        })
        nesy_stats.append({
            "Day": current_day,
            "StepUtility": nesy_net_utility,
            "CumulativeUtility": nesy_total_reward,
            "Abandonments": nesy_ab,
            "RemainingCapacities": nesy_capacities.numpy().tolist()
        })

    return bip_total_reward, bip_total_abandonments, nesy_total_reward, nesy_total_abandonments, bip_history, nesy_history, bip_stats, nesy_stats


def export_results_to_csv(bip_stats, nesy_rl_stats, bip_history, nesy_rl_history):
    """Exports daily metrics and patient-level allocations to CSV files."""
    summary_filename = "simulation_summary.csv"
    with open(summary_filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Day", 
            "BIP_technique_StepUtility", "BIP_technique_CumulativeUtility", "BIP_technique_Abandonments", "BIP_technique_RemainingCapacities",
            "NeSy_RL_StepUtility", "NeSy_RL_CumulativeUtility", "NeSy_RL_Abandonments", "NeSy_RL_RemainingCapacities"
        ])
        
        for d in range(TOTAL_SIMULATION_DAYS):
            b_d = bip_stats[d]
            p_d = nesy_rl_stats[d]
            writer.writerow([
                b_d["Day"],
                b_d["StepUtility"], b_d["CumulativeUtility"], b_d["Abandonments"], str(b_d["RemainingCapacities"]),
                p_d["StepUtility"], p_d["CumulativeUtility"], p_d["Abandonments"], str(p_d["RemainingCapacities"])
            ])
            
    print(f"\n[CSV EXPORT SUCCESS]: Daily performance metrics saved to '{summary_filename}'")

    allocations_filename = "patient_allocations.csv"
    with open(allocations_filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Day", "PatientID", "BIP_technique_Assignment", "NeSy_RL_Assignment", "Policy_Diverged"])
        
        for day in range(TOTAL_SIMULATION_DAYS):
            bip_act = bip_history[day]
            nesy_act = nesy_rl_history[day]
            for p in range(config.NUM_PATIENTS):
                bip_choice = "Home" if bip_act[p] == 0 else f"NH{bip_act[p]}"
                nesy_choice = "Home" if nesy_act[p] == 0 else f"NH{nesy_act[p]}"
                diverged = bip_act[p] != nesy_act[p]
                
                writer.writerow([
                    day + 1,
                    f"Patient_{p+1}",
                    bip_choice,
                    nesy_choice,
                    diverged
                ])
                
    print(f"[CSV EXPORT SUCCESS]: Patient-level allocation log saved to '{allocations_filename}'")


def main():
    print("=" * 80)
    print("  SAME-DAY COMPARATIVE SIMULATION: BIP_technique vs NeSy_RL")
    print("=" * 80)

    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    dummy_state = construct_state_tensor(
        config.INIT_PATIENT_WAIT_TIMES,
        config.INIT_PATIENT_LOCATIONS,
        config.INIT_PATIENT_PREFERENCES,
        config.INIT_BED_CAPACITIES
    )
    state_dim = dummy_state.shape[1]

    agent = MaskedPPOAgent(state_dim=state_dim)
    trainer = PPOTrainer(agent)
    bip_solver = MyopicBIPSolver()

    # 1. Train NeSy_RL Agent
    trainer.train_episodes(num_episodes=config.TRAIN_EPISODES)

    # Reset seed so both solvers experience identical stochastic start states & discharge events
    np.random.seed(config.RANDOM_SEED)

    # 2. Run Comparative 3-Day Rolling Horizon Loop
    bip_reward, bip_ab, nesy_reward, nesy_ab, bip_hist, nesy_hist, bip_stats, nesy_stats = run_comparative_rolling_horizon(
        bip_solver, agent
    )

    # 3. Export CSV files
    export_results_to_csv(bip_stats, nesy_stats, bip_hist, nesy_hist)

    # 4. Print Summary Table
    print("\n" + "=" * 80)
    print("                    3-DAY PERFORMANCE COMPARISON SUMMARY")
    print("=" * 80)
    print(f"{'Performance Metric':<30} | {'BIP_technique':<22} | {'NeSy_RL':<22}")
    print("-" * 80)
    print(f"{'Total Cumulative Utility (R)':<30} | {bip_reward:<22.2f} | {nesy_reward:<22.2f}")
    print(f"{'Total Patient Abandonments (th)':<30} | {bip_ab:<22} | {nesy_ab:<22}")
    
    diff_reward = nesy_reward - bip_reward
    pct_improvement = (diff_reward / abs(bip_reward) * 100) if bip_reward != 0 else 0
    print(f"{'Net Utility Improvement':<30} | {'N/A':<22} | +{diff_reward:.2f} ({pct_improvement:+.1f}%)")
    print("=" * 80)


if __name__ == "__main__":
    main()