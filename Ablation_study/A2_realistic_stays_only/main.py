import csv
import os
import torch
import numpy as np
import config
from environment import (
    WAITING, PLACED, make_world, copy_state, capacities, expected_discharges, preferred_home,
)
from ppo_agent import MaskedPPOAgent, PPOTrainer
from bip_solver import MyopicBIPSolver
from simulation import execute_day, placed_at_preferred_share

TOTAL_SIMULATION_DAYS = config.SIMULATION_DAYS
MAX_DIVERGENCES_SHOWN = 10


def todays_allocations(actions, state):
    """Today's moves x_pn^t: admissions (waiting, n != 0) and transfers (placed, n != l_p)."""
    admit = (state["status"] == WAITING) & (actions != 0)
    transfer = (state["status"] == PLACED) & (actions != state["loc"])
    return {int(p): int(actions[p]) for p in np.flatnonzero(admit | transfer)}


def move_label(p, n, state):
    """
    Type of today's move for patient p to home n, from its start-of-day location:
      Home->NHn (permanent)             waiting patient admitted to the preferred NH
      Home->NHn (temporary)             waiting patient admitted to a non-preferred NH
      NHm->NHn (temporary->permanent)   temporary resident transferred to the preferred NH
    """
    loc, n_star = int(state["loc"][p]), int(preferred_home(state)[p])
    if loc == 0:
        return f"Home->NH{n} ({'permanent' if n == n_star else 'temporary'})"
    return f"NH{loc}->NH{n} (temporary->permanent)"


def describe_choice(p, allocs, state):
    """Decision for patient p today: the move it makes, or where it stays."""
    if p in allocs:
        return move_label(p, allocs[p], state)
    if state["status"][p] == WAITING:
        return "Home (waiting)"
    if state["status"][p] == PLACED:
        loc = int(state["loc"][p])
        kind = "permanent" if loc == preferred_home(state)[p] else "temporary"
        return f"stays in NH{loc} ({kind})"
    return "Left"


def format_caps(caps):
    return ", ".join(f"NH{i + 1}: {int(c)}" for i, c in enumerate(caps))


def print_same_day_comparison(day, bip_state, nesy_state, bip_allocs, nesy_allocs,
                              bip_freed, nesy_freed, arrivals, nesy_info):
    """
    Comparison of the decisions taken by BIP_technique and NeSy_RL on day t, each from its
    own start-of-day state. Printed ONLY on days where the two allocations differ.
    Returns the lookahead record for the end-of-run summary (None if the BIP plan was kept).
    """
    verbose = config.VERBOSE_DAILY_LOG

    divergence = []
    for p in sorted(set(bip_allocs) | set(nesy_allocs)):
        if bip_allocs.get(p) != nesy_allocs.get(p):
            b = describe_choice(p, bip_allocs, bip_state)
            n = describe_choice(p, nesy_allocs, nesy_state)
            urgency = config.URGENCY_LEVELS[bip_state["urgency"][p]]
            preferred = int(np.argmax(bip_state["prefs"][p, 1:])) + 1
            waited = int(bip_state["wait"][p])
            info = f" ({urgency}, waited {waited}d, prefers NH{preferred})" if verbose else ""
            divergence.append(f"P{p + 1}{info}: [BIP_technique={b} | NeSy_RL={n}]")

    if not divergence:
        return print_lookahead_decision(day, nesy_state, nesy_info, False, verbose=False)

    bip_caps, nesy_caps = capacities(bip_state), capacities(nesy_state)
    print("\n" + "=" * 80)
    print(f"  COMPARISON LOG: DAY {day}")
    print("=" * 80)
    if verbose and arrivals:
        print(f"  New Arrivals Overnight ({len(arrivals)}): " + ", ".join(
            f"P{p + 1}[{config.URGENCY_LEVELS[bip_state['urgency'][p]][0].upper()}]" for p in arrivals))
    if verbose:
        tomorrow = expected_discharges(nesy_state, 1)
        week = expected_discharges(nesy_state, config.LOOKAHEAD_HORIZON)
        print(f"  Expected Discharges from mu_n (next day / next {config.LOOKAHEAD_HORIZON} days): ["
              + ", ".join(f"NH{n + 1}: {tomorrow[n]:.2f}/{week[n]:.1f}" for n in range(config.NUM_HOMES)) + "]")
    if np.array_equal(bip_caps, nesy_caps) and bip_freed == nesy_freed:
        print(f"  Start-of-Day Bed Availability ({bip_freed} newly freed): [{format_caps(bip_caps)}]")
    else:
        print(f"  Start-of-Day Bed Availability BIP_technique ({bip_freed} newly freed): [{format_caps(bip_caps)}]")
        print(f"  Start-of-Day Bed Availability NeSy_RL       ({nesy_freed} newly freed): [{format_caps(nesy_caps)}]")

    def fmt(allocs, state):
        return ", ".join(f"P{p + 1}: {move_label(p, n, state)}" for p, n in sorted(allocs.items())) or "None"

    print(f"  BIP_technique Allocations ({len(bip_allocs)}): {fmt(bip_allocs, bip_state)}")
    print(f"  NeSy_RL Allocations       ({len(nesy_allocs)}): {fmt(nesy_allocs, nesy_state)}")
    print(f"  Policy Divergences ({len(divergence)} patients):")
    for div in divergence[:MAX_DIVERGENCES_SHOWN]:
        print(f"     └── {div}")
    if len(divergence) > MAX_DIVERGENCES_SHOWN:
        print(f"     └── ... and {len(divergence) - MAX_DIVERGENCES_SHOWN} more policy differences.")

    return print_lookahead_decision(day, nesy_state, nesy_info, True, verbose)


PLAN_DESCRIPTIONS = {
    "BIP_plan": "myopic BIP on today's snapshot (what BIP_technique would do in this state)",
    "NeSy_greedy": "trained PPO actor, most likely action per patient",
    "Symbolic_defer": "rule: keep patients waiting whose preferred NH is expected to free a bed soon",
    "Symbolic_reserve": "rule: no temporary beds for low urgency; keep beds for patients preferring that NH",
    "Symbolic_flex": "rule: keep flexible beds free for psychogeriatric (PG) patients",
    "Symbolic_hold": "rule: keep one bed empty for a high-urgency patient expected to arrive",
}


def describe_plan(name):
    if name.startswith("NeSy_sample"):
        return "plan sampled from the trained PPO actor"
    return PLAN_DESCRIPTIONS.get(name, name)


def describe_action(p, n, state):
    """Readable decision for patient p under plan action n, from `state`."""
    loc, n_star = int(state["loc"][p]), int(preferred_home(state)[p])
    if loc == 0:
        if n == 0:
            return "Home (keep waiting)"
        return f"NH{n} (permanent)" if n == n_star else f"NH{n} (temporary)"
    if n == loc:
        return f"stay in NH{loc}"
    return f"transfer NH{loc}->NH{n} (preferred)"


def plan_differences(state, plan, bip_plan):
    """Patients whose decision in `plan` differs from the BIP plan on the SAME state."""
    lines = []
    for p in np.flatnonzero(plan != bip_plan):
        urgency = config.URGENCY_LEVELS[state["urgency"][p]]
        lines.append(f"P{p + 1} ({urgency}, waited {int(state['wait'][p])}d, prefers NH{preferred_home(state)[p]}): "
                     f"BIP plan={describe_action(p, int(bip_plan[p]), state)} | "
                     f"NeSy_RL={describe_action(p, int(plan[p]), state)}")
    return lines


def print_lookahead_decision(day, state, info, has_divergence, verbose=True):
    """
    Prints every candidate plan the 7-day lookahead scored today and, if NeSy_RL chose a
    plan other than the BIP plan, exactly which patients are decided differently.
    Returns a record for the end-of-run summary (None if the BIP plan was kept).
    """
    scores, chosen = info["scores"], info["chosen"]
    bip_score = scores.get("BIP_plan")
    say = print if verbose else (lambda *a, **k: None)
    say(f"  NeSy_RL {config.LOOKAHEAD_HORIZON}-day lookahead ({info['num_scenarios']} futures sampled from "
          f"lambda, mu_n, theta(w)) - candidate plans (est. value | gain vs BIP plan):")
    for name, value in sorted(scores.items(), key=lambda kv: -kv[1]):
        gain = f"{value - bip_score:+7.1f}" if bip_score is not None else "    n/a"
        mark = "->" if name == chosen else "  "
        say(f"     {mark} {name:<17} {value:9.1f} | {gain}  {describe_plan(name)}")

    if chosen == "BIP_plan":
        note = (" (allocation differences above come from different start-of-day states caused by "
                "earlier NeSy_RL decisions)") if has_divergence else ""
        say(f"  Decision: kept the BIP plan{note}")
        return None

    diffs = plan_differences(state, info["candidates"][chosen], info["candidates"]["BIP_plan"])
    gain = scores[chosen] - bip_score
    say(f"  Decision: NeSy_RL CHOSE A DIFFERENT PLAN than BIP -> '{chosen}' "
          f"(est. {config.LOOKAHEAD_HORIZON}-day gain {gain:+.1f}); {len(diffs)} patient decision(s) changed:")
    for line in diffs:
        say(f"     └── {line}")
    return {"day": day, "chosen": chosen, "gain": gain, "scores": scores, "diffs": diffs}


def print_policy_change_summary(records, state_only_days):
    print("\n" + "=" * 80)
    print("  NeSy_RL POLICY CHANGES vs BIP (days where the lookahead chose a different plan)")
    print("=" * 80)
    if not records:
        print("  NeSy_RL kept the BIP plan on every day.")
    for r in records:
        print(f"  Day {r['day']:>2}: chose '{r['chosen']}' - {describe_plan(r['chosen'])}")
        print(f"          est. {config.LOOKAHEAD_HORIZON}-day value {r['scores'][r['chosen']]:.1f} vs BIP plan "
              f"{r['scores']['BIP_plan']:.1f} (gain {r['gain']:+.1f}); plans scored: "
              + ", ".join(f"{k}={v:.1f}" for k, v in sorted(r["scores"].items(), key=lambda kv: -kv[1])))
        for line in r["diffs"]:
            print(f"          └── {line}")
    kept = config.SIMULATION_DAYS - len(records)
    print(f"\n  Different plan chosen on {len(records)} day(s): {[r['day'] for r in records]}; BIP plan kept on {kept} day(s).")
    if state_only_days:
        print(f"  Days with allocation differences although the BIP plan was kept (states had diverged): {state_only_days}")
    print("=" * 80)


def run_comparative_rolling_horizon(bip_solver, agent):
    print("\n" + "=" * 80)
    print("  EXECUTING DAILY ROLLING-HORIZON COMPARATIVE SIMULATION")
    print(f"  BIP_technique: myopic snapshot BIP every Delta={config.DELTA_DAYS} day")
    print(f"  NeSy_RL: {config.LOOKAHEAD_HORIZON}-day lookahead, execute day-1 decisions only, re-plan daily")
    print("=" * 80)

    # Same true future (arrivals, discharges, abandonments) for both techniques
    world_state, world_exo = make_world(config.RANDOM_SEED, TOTAL_SIMULATION_DAYS)
    bip_state, nesy_state = copy_state(world_state), copy_state(world_state)

    metric_keys = ["net", "waiting_cost", "admitted", "admitted_preferred", "admitted_temporary",
                   "high_admitted", "transfers", "transfers_to_preferred", "early_transfers",
                   "abandoned", "abandon_penalty"]
    totals = {name: dict.fromkeys(metric_keys, 0.0) for name in ("BIP", "NeSy")}
    bip_history, nesy_history, bip_stats, nesy_stats = [], [], [], []
    bip_freed = nesy_freed = 0
    arrivals = []
    policy_changes, state_only_days = [], []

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

        record = print_same_day_comparison(current_day, bip_state, nesy_state, bip_allocs, nesy_allocs,
                                           bip_freed, nesy_freed, arrivals, nesy_info)
        if record is not None:
            policy_changes.append(record)
        elif bip_allocs != nesy_allocs:
            state_only_days.append(current_day)

        # 2. Execute day-1 decisions, then advance the clock by Delta (shared stochastic events)
        day_results = {}
        for name, state, actions, stats in (("BIP", bip_state, actions_bip, bip_stats),
                                            ("NeSy", nesy_state, actions_nesy, nesy_stats)):
            day = execute_day(state, actions, world_exo, d)
            t = totals[name]
            for key in metric_keys:
                t[key] += day[key]
            events = day["events"]
            stats.append({
                "Day": current_day,
                "StepUtility": day["net"],
                "CumulativeUtility": t["net"],
                "Placements": day["admitted"],
                "TemporaryPlacements": day["admitted_temporary"],
                "Transfers": day["transfers"],
                "Abandonments": day["abandoned"],
                "QueueLength": int((state["status"] == WAITING).sum()),
                "EndOfDayFreeBeds": capacities(state).tolist(),
            })
            day_results[name] = events

        totals["BIP"]["pref_share"] = placed_at_preferred_share(bip_state)
        totals["NeSy"]["pref_share"] = placed_at_preferred_share(nesy_state)
        bip_freed, nesy_freed = day_results["BIP"]["freed"], day_results["NeSy"]["freed"]
        arrivals = day_results["BIP"]["arrivals"]

    print_policy_change_summary(policy_changes, state_only_days)
    return totals, bip_history, nesy_history, bip_stats, nesy_stats


def export_results_to_csv(bip_stats, nesy_rl_stats, bip_history, nesy_rl_history):
    """Exports daily metrics and patient-level allocations to CSV files."""
    summary_filename = "simulation_summary.csv"
    fields = ["StepUtility", "CumulativeUtility", "Placements", "TemporaryPlacements", "Transfers", "Abandonments", "QueueLength", "EndOfDayFreeBeds"]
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
    print("  COMPARATIVE SIMULATION: BIP_technique vs NeSy_RL")
    print("=" * 80)

    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    torch.set_num_threads(3)   # Ablation_study: three trainings share the CPU
    print(f"  ABLATION: {config.ABLATION_NAME} | bed types={config.ENABLE_BED_TYPES}"
          f" | realistic stays={config.ENABLE_REALISTIC_LOS} | urgent hospital waiting={config.ENABLE_URGENT_HOSPITAL}")

    agent = MaskedPPOAgent()
    bip_solver = MyopicBIPSolver()
    trainer = PPOTrainer(agent, bip_solver)

    # 1. Train NeSy_RL (BIP warm start + PPO), or reuse the saved policy
    if os.path.exists(config.POLICY_PATH) and not config.RETRAIN_POLICY:
        agent.policy.load_state_dict(torch.load(config.POLICY_PATH))
        print(f"\n[LOADED]: trained NeSy_RL policy from '{config.POLICY_PATH}' (set RETRAIN_POLICY = True to retrain)")
    else:
        trainer.train_episodes(num_episodes=config.TRAIN_EPISODES)
        torch.save(agent.policy.state_dict(), config.POLICY_PATH)
        print(f"[SAVED]: trained NeSy_RL policy -> '{config.POLICY_PATH}' (used by evaluate.py)")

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
    rows = [
        ("Total Cumulative Utility (R)", "net", ".2f"),
        ("Total Admissions", "admitted", ".0f"),
        ("  at preferred home", "admitted_preferred", ".0f"),
        ("  temporary (non-preferred)", "admitted_temporary", ".0f"),
        ("High-Urgency Admissions", "high_admitted", ".0f"),
        ("Transfers to preferred home", "transfers_to_preferred", ".0f"),
        (f"  within {config.EARLY_TRANSFER_WINDOW_DAYS} days (cheaper)", "early_transfers", ".0f"),
        ("Total Transfers", "transfers", ".0f"),
        ("Total Waiting Cost", "waiting_cost", ".1f"),
        ("Total Patient Abandonments", "abandoned", ".0f"),
        ("Abandonment Penalty", "abandon_penalty", ".1f"),
        ("Placed patients at preferred NH", "pref_share", ".1%"),
    ]
    for label, key, f in rows:
        print(f"{label:<32} | {format(bip[key], f):<20} | {format(nesy[key], f):<20}")
    diff_reward = nesy["net"] - bip["net"]
    pct = (diff_reward / abs(bip["net"]) * 100) if bip["net"] != 0 else 0
    print(f"{'Net Utility Difference':<32} | {'N/A':<20} | {diff_reward:+.2f} ({pct:+.1f}%)")
    print("=" * 80)
    print(f"  Note: a {TOTAL_SIMULATION_DAYS}-day realized utility under-counts the value of decisions made near the end;")
    print("  run evaluate.py for the multi-seed, EVAL_DAYS-day comparison with confidence intervals.")


if __name__ == "__main__":
    main()
