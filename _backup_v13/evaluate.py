"""
Multi-seed evaluation: BIP_technique vs NeSy_RL over EVAL_SEEDS independent worlds of
EVAL_DAYS days each. All policies see the same world per seed (common random numbers), so
differences are paired by seed and reported as mean +/- 95% confidence interval.

Policies:
  BIP_technique  - myopic snapshot BIP every day
  NeSy_greedy    - trained actor + symbolic masking, no lookahead (ablation)
  NeSy_RL        - trained actor + symbolic masking + 7-day rolling-horizon lookahead

Usage: python main.py (trains and saves the policy), then python evaluate.py
"""
import csv
import os
import multiprocessing as mp
import numpy as np
import torch
from scipy import stats
import config
from environment import make_world, copy_state
from ppo_agent import MaskedPPOAgent
from bip_solver import MyopicBIPSolver
from simulation import execute_day, placed_at_preferred_share

POLICIES = ["BIP_technique", "NeSy_greedy", "NeSy_RL"]
SEED_OFFSET = 700_000  # disjoint from training (10_000+), BC (500_000+) and validation (900_000+) seeds
METRICS = ["net", "admitted", "admitted_preferred", "admitted_temporary", "transfers_to_preferred",
           "early_transfers", "high_admitted", "high_admitted_wait", "waiting_cost", "abandoned",
           "abandon_penalty"]

_agent = None


def _load_agent():
    global _agent
    if _agent is None:
        torch.set_num_threads(1)
        _agent = MaskedPPOAgent()
        _agent.policy.load_state_dict(torch.load(config.POLICY_PATH))
        _agent.policy.eval()
    return _agent


def evaluate_seed(seed):
    agent, bip = _load_agent(), MyopicBIPSolver()
    world, exo = make_world(seed, config.EVAL_DAYS)
    results = {}
    for name in POLICIES:
        state = copy_state(world)
        totals = dict.fromkeys(METRICS, 0.0)
        for d in range(config.EVAL_DAYS):
            if name == "BIP_technique":
                actions, _ = bip.solve(state)
            elif name == "NeSy_greedy":
                actions = agent.act(state, greedy=True)[0]
            else:
                rng = np.random.default_rng(seed * 100 + d)
                actions, _ = agent.plan_horizon(state, rng, bip)
            day = execute_day(state, actions, exo, d)
            for key in METRICS:
                totals[key] += day[key]
        totals["pref_share"] = placed_at_preferred_share(state)
        totals["high_mean_wait"] = totals["high_admitted_wait"] / max(totals["high_admitted"], 1)
        results[name] = totals
    print(f"   seed {seed}: " + " | ".join(f"{n} {results[n]['net']:8.1f}" for n in POLICIES), flush=True)
    return seed, results


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    m = values.mean()
    if len(values) < 2:
        return m, float("nan")
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return m, half


def main():
    if not os.path.exists(config.POLICY_PATH):
        raise SystemExit(f"'{config.POLICY_PATH}' not found - run main.py first to train and save the policy.")

    seeds = [SEED_OFFSET + i for i in range(config.EVAL_SEEDS)]
    print("=" * 96)
    print(f"  MULTI-SEED EVALUATION: {len(seeds)} worlds x {config.EVAL_DAYS} days (paired, common random numbers)")
    print("=" * 96)
    workers = max(1, min(len(seeds), (os.cpu_count() or 2) - 1))
    with mp.get_context("spawn").Pool(workers) as pool:
        out = dict(pool.map(evaluate_seed, seeds))

    with open("evaluation_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        keys = METRICS + ["pref_share", "high_mean_wait"]
        writer.writerow(["Seed", "Policy"] + keys)
        for seed in seeds:
            for name in POLICIES:
                writer.writerow([seed, name] + [out[seed][name][k] for k in keys])
    print("\n[CSV EXPORT SUCCESS]: per-seed results saved to 'evaluation_results.csv'")

    rows = [
        ("Total utility R (per world)", "net", "{:.1f}"),
        ("Admissions", "admitted", "{:.1f}"),
        ("  at preferred home", "admitted_preferred", "{:.1f}"),
        ("  temporary (non-preferred)", "admitted_temporary", "{:.1f}"),
        ("Transfers to preferred home", "transfers_to_preferred", "{:.1f}"),
        (f"  within {config.EARLY_TRANSFER_WINDOW_DAYS} days (cheaper)", "early_transfers", "{:.1f}"),
        ("High-urgency admissions", "high_admitted", "{:.1f}"),
        ("High-urgency wait at admission", "high_mean_wait", "{:.1f}"),
        ("Waiting cost", "waiting_cost", "{:.1f}"),
        ("Abandonments", "abandoned", "{:.1f}"),
        ("Abandonment penalty", "abandon_penalty", "{:.1f}"),
        ("Placed at preferred NH (end)", "pref_share", "{:.1%}"),
    ]
    print("\n" + "=" * 96)
    print(f"  MEAN OVER {len(seeds)} WORLDS")
    print("=" * 96)
    print(f"{'Metric':<32} | " + " | ".join(f"{n:<16}" for n in POLICIES))
    print("-" * 96)
    for label, key, fmt in rows:
        print(f"{label:<32} | " + " | ".join(
            f"{fmt.format(np.nanmean([out[s][n][key] for s in seeds])):<16}" for n in POLICIES))

    print("\n" + "=" * 96)
    print("  PAIRED UTILITY DIFFERENCE VS BIP_technique (mean +/- 95% CI, per world)")
    print("=" * 96)
    bip_net = np.array([out[s]["BIP_technique"]["net"] for s in seeds])
    for name in POLICIES[1:]:
        diff = np.array([out[s][name]["net"] for s in seeds]) - bip_net
        m, h = mean_ci(diff)
        wins = int((diff > 0).sum())
        p = stats.ttest_1samp(diff, 0.0).pvalue if len(diff) > 1 else float("nan")
        print(f"  {name:<14}: {m:+8.1f} +/- {h:6.1f}  ({m / abs(bip_net.mean()) * 100:+.2f}%)"
              f" | better in {wins}/{len(seeds)} worlds | paired t-test p = {p:.3g}")
    print("=" * 96)
    print(f"  Note: realized {config.EVAL_DAYS}-day utility still truncates the payoff of decisions made")
    print("  near the end of the horizon (e.g. a deferral on the last day is only charged its waiting cost).")


if __name__ == "__main__":
    main()
