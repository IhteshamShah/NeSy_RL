import csv
import torch
import numpy as np
import config
from environment import (
    WAITING, PLACED, make_world, copy_state, capacities, apply_allocation, advance_day, announced_releases,
)
from symbolic_rules import construct_state_tensor, calculate_chapter5_reward
from ppo_agent import MaskedPPOAgent, PPOTrainer, abandonment_cost
from bip_solver import MyopicBIPSolver

TOTAL_SIMULATION_DAYS = config.SIMULATION_DAYS
MAX_DIVERGENCES_SHOWN = 10


def todays_allocations(actions, state):
    """Today's moves x_pn^t: admissions (waiting, n != 0) and transfers (placed, n != l_p)."""
    admit = (state["status"] == WAITING) & (actions != 0)
    transfer = (state["status"] == PLACED) & (actions != state["loc"])
    return {int(p): int(actions[p]) for p in np.flatnonzero(admit | transfer)}


def describe_choice(p, allocs, state):
    if p in allocs:
        return f"NH{allocs[p]}"
    if state["status"][p] == WAITING:
        return "Home"
    if state["status"][p] == PLACED:
        return f"in NH{state['loc'][p]}"
    return "Left"


def format_caps(caps):
    return ", ".join(f"NH{i + 1}: {int(c)}" for i, c in enumerate(caps))


def print_same_day_comparison(day, bip_state, nesy_state, bip_allocs, nesy_allocs,
                              bip_freed, nesy_freed, arrivals, nesy_info):
    """
    Same-day comparison of the decisions taken by BIP_technique and NeSy_RL on day t,
    each from its own start-of-day state (identical on day 1; the stochastic events
    are shared via common random numbers, but bed availability diverges with the policies).
    """
    bip_caps, nesy_caps = capacities(bip_state), capacities(nesy_state)

    print("\n" + "=" * 80)
    print(f"  SAME-DAY COMPARISON LOG: DAY {day}")
    print("=" * 80)
    if arrivals:
        print(f"  New Arrivals Overnight ({len(arrivals)}): " + ", ".join(
            f"P{p + 1}[{config.URGENCY_LEVELS[bip_state['urgency'][p]][0].upper()}]" for p in arrivals))
    releases = announced_releases(nesy_state)
    print("  Announced Discharges (beds free in 1 / 2 days): ["
          + ", ".join(f"NH{n + 1}: {'/'.join(str(int(v)) for v in releases[n])}" for n in range(config.NUM_HOMES)) + "]")
    if np.array_equal(bip_caps, nesy_caps) and bip_freed == nesy_freed:
        print(f"  Start-of-Day Bed Availability ({bip_freed} newly freed): [{format_caps(bip_caps)}]")
    else:
        print(f"  Start-of-Day Bed Availability BIP_technique ({bip_freed} newly freed): [{format_caps(bip_caps)}]")
        print(f"  Start-of-Day Bed Availability NeSy_RL       ({nesy_freed} newly freed): [{format_caps(nesy_caps)}]")

    def fmt(allocs, state):
        moves = []
        for p, n in sorted(allocs.items()):
            src = state["loc"][p]
            moves.append(f"P{p + 1}->NH{n}" + (f" (transfer from NH{src})" if src != 0 else ""))
        return ", ".join(moves) or "None"

    print(f"  BIP_technique Allocations ({len(bip_allocs)}): {fmt(bip_allocs, bip_state)}")
    print(f"  NeSy_RL Allocations       ({len(nesy_allocs)}): {fmt(nesy_allocs, nesy_state)}")

    divergence = []
    for p in sorted(set(bip_allocs) | set(nesy_allocs)):
        if bip_allocs.get(p) != nesy_allocs.get(p):
            b = describe_choice(p, bip_allocs, bip_state)
            n = describe_choice(p, nesy_allocs, nesy_state)
            urgency = config.URGENCY_LEVELS[bip_state["urgency"][p]]
            preferred = int(np.argmax(bip_state["prefs"][p, 1:])) + 1
            divergence.append(f"P{p + 1} ({urgency}, prefers NH{preferred}): [BIP_technique={b} | NeSy_RL={n}]")

    print(f"  Policy Divergences ({len(divergence)} patients):")
    if divergence:
        for div in divergence[:MAX_DIVERGENCES_SHOWN]:
            print(f"     └── {div}")
        if len(divergence) > MAX_DIVERGENCES_SHOWN:
            print(f"     └── ... and {len(divergence) - MAX_DIVERGENCES_SHOWN} more policy differences.")
    else:
        print("     └── Identical allocations across both techniques.")

    scores = nesy_info["scores"]
    line = f"  NeSy_RL {config.LOOKAHEAD_HORIZON}-day lookahead picked '{nesy_info['chosen']}' (est. value {scores[nesy_info['chosen']]:.1f}"
    if "BIP_plan" in scores:
        line += f" vs BIP_plan {scores['BIP_plan']:.1f}"
    print(line + ")")


def run_comparative_rolling_horizon(bip_solver, agent):
    print("\n" + "=" * 80)
    print("  EXECUTING DAILY ROLLING-HORIZON COMPARATIVE SIMULATION")
    print(f"  BIP_technique: myopic snapshot BIP every Delta={config.DELTA_DAYS} day")
    print(f"  NeSy_RL: {config.LOOKAHEAD_HORIZON}-day lookahead, execute day-1 decisions only, re-plan daily")
    print("=" * 80)

    # Same true future (arrivals, discharges, abandonments) for both techniques
    world_state, world_exo = make_world(config.RANDOM_SEED, TOTAL_SIMULATION_DAYS)
    bip_state, nesy_state = copy_state(world_state), copy_state(world_state)

    totals = {name: {"reward": 0.0, "ab": 0, "placed": 0, "transfers": 0, "waiting_cost": 0.0, "high_admitted": 0} for name in ("BIP", "NeSy")}
    bip_history, nesy_history, bip_stats, nesy_stats = [], [], [], []
    bip_freed = nesy_freed = 0
    arrivals = []

    for current_day in range(1, TOTAL_SIMULATION_DAYS + 1):
        d = current_day - 1

        # 1. Decisions at epoch t_n from each technique's own start-of-day state
        actions_bip, _ = bip_solver.solve(bip_state)
        plan_rng = np.random.default_rng(config.RANDOM_SEED * 1000 + current_day)
        actions_nesy, nesy_info = agent.plan_horizon(nesy_state, plan_rng, bip_solver)

        bip_allocs = todays_allocations(actions_bip, bip_state)
        nesy_allocs = todays_allocations(actions_nesy, nesy_state)
        bip_history.append(bip_allocs)
        nesy_history.append(nesy_allocs)

        print_same_day_comparison(current_day, bip_state, nesy_state, bip_allocs, nesy_allocs,
                                  bip_freed, nesy_freed, arrivals, nesy_info)

        # 2. Execute day-1 decisions, then advance the clock by Delta (shared stochastic events)
        day_results = {}
        for name, state, actions, stats in (("BIP", bip_state, actions_bip, bip_stats),
                                            ("NeSy", nesy_state, actions_nesy, nesy_stats)):
            utility = calculate_chapter5_reward(actions, state)
            kept_waiting = (state["status"] == WAITING) & (actions == 0)
            waiting_cost = float(np.asarray(config.URGENCY_WAITING_COST)[state["urgency"][kept_waiting]].sum())
            high = config.URGENCY_LEVELS.index("high")
            admitted, transferred = apply_allocation(state, actions)
            events = advance_day(state, world_exo, d)
            net = utility - abandonment_cost(events)

            t = totals[name]
            t["reward"] += net
            t["ab"] += len(events["abandoned"])
            t["placed"] += len(admitted)
            t["transfers"] += len(transferred)
            t["waiting_cost"] += waiting_cost
            t["high_admitted"] += int(sum(state["urgency"][p] == high for p in admitted))
            stats.append({
                "Day": current_day,
                "StepUtility": net,
                "CumulativeUtility": t["reward"],
                "Placements": len(admitted),
                "Transfers": len(transferred),
                "Abandonments": len(events["abandoned"]),
                "QueueLength": int((state["status"] == WAITING).sum()),
                "EndOfDayFreeBeds": capacities(state).tolist(),
            })
            day_results[name] = events

        bip_freed, nesy_freed = day_results["BIP"]["freed"], day_results["NeSy"]["freed"]
        arrivals = day_results["BIP"]["arrivals"]

    return totals, bip_history, nesy_history, bip_stats, nesy_stats


def export_results_to_csv(bip_stats, nesy_rl_stats, bip_history, nesy_rl_history):
    """Exports daily metrics and patient-level allocations to CSV files."""
    summary_filename = "simulation_summary.csv"
    fields = ["StepUtility", "CumulativeUtility", "Placements", "Transfers", "Abandonments", "QueueLength", "EndOfDayFreeBeds"]
    with open(summary_filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Day"] + [f"BIP_technique_{f}" for f in fields] + [f"NeSy_RL_{f}" for f in fields])
        for b_d, p_d in zip(bip_stats, nesy_rl_stats):
            writer.writerow([b_d["Day"]] + [b_d[f] for f in fields] + [p_d[f] for f in fields])
    print(f"\n[CSV EXPORT SUCCESS]: Daily performance metrics saved to '{summary_filename}'")

    allocations_filename = "patient_allocations.csv"
    with open(allocations_filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Day", "PatientID", "BIP_technique_Allocation", "NeSy_RL_Allocation", "Policy_Diverged"])
        for day, (bip_a, nesy_a) in enumerate(zip(bip_history, nesy_rl_history), start=1):
            for p in sorted(set(bip_a) | set(nesy_a)):
                b = f"NH{bip_a[p]}" if p in bip_a else "-"
                n = f"NH{nesy_a[p]}" if p in nesy_a else "-"
                writer.writerow([day, f"Patient_{p + 1}", b, n, bip_a.get(p) != nesy_a.get(p)])
    print(f"[CSV EXPORT SUCCESS]: Patient-level allocation log saved to '{allocations_filename}'")


def main():
    print("=" * 80)
    print("  SAME-DAY COMPARATIVE SIMULATION: BIP_technique vs NeSy_RL")
    print("=" * 80)

    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    state_dim = construct_state_tensor(make_world(0, 1)[0]).shape[1]
    agent = MaskedPPOAgent(state_dim=state_dim)
    bip_solver = MyopicBIPSolver()
    trainer = PPOTrainer(agent, bip_solver)

    # 1. Warm-start (imitate BIP) and PPO-train NeSy_RL on independently sampled 7-day worlds
    trainer.train_episodes(num_episodes=config.TRAIN_EPISODES)

    # 2. Run the comparative rolling-horizon loop on the evaluation world
    totals, bip_hist, nesy_hist, bip_stats, nesy_stats = run_comparative_rolling_horizon(bip_solver, agent)

    # 3. Export CSV files
    export_results_to_csv(bip_stats, nesy_stats, bip_hist, nesy_hist)

    # 4. Print Summary Table
    bip, nesy = totals["BIP"], totals["NeSy"]
    print("\n" + "=" * 80)
    print(f"                    {TOTAL_SIMULATION_DAYS}-DAY PERFORMANCE COMPARISON SUMMARY")
    print("=" * 80)
    print(f"{'Performance Metric':<32} | {'BIP_technique':<20} | {'NeSy_RL':<20}")
    print("-" * 80)
    print(f"{'Total Cumulative Utility (R)':<32} | {bip['reward']:<20.2f} | {nesy['reward']:<20.2f}")
    print(f"{'Total Placements':<32} | {bip['placed']:<20} | {nesy['placed']:<20}")
    print(f"{'High-Urgency Admissions':<32} | {bip['high_admitted']:<20} | {nesy['high_admitted']:<20}")
    print(f"{'Total Waiting Cost':<32} | {bip['waiting_cost']:<20.1f} | {nesy['waiting_cost']:<20.1f}")
    print(f"{'Total Transfers':<32} | {bip['transfers']:<20} | {nesy['transfers']:<20}")
    print(f"{'Total Patient Abandonments':<32} | {bip['ab']:<20} | {nesy['ab']:<20}")
    diff_reward = nesy["reward"] - bip["reward"]
    pct = (diff_reward / abs(bip["reward"]) * 100) if bip["reward"] != 0 else 0
    print(f"{'Net Utility Difference':<32} | {'N/A':<20} | {diff_reward:+.2f} ({pct:+.1f}%)")
    print("=" * 80)
    print("  Note: a 3-day realized utility under-counts the value of deferring decisions;")
    print("  compare over longer SIMULATION_DAYS / several seeds before drawing conclusions.")


if __name__ == "__main__":
    main()
