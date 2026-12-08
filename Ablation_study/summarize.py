"""Collects the paired NeSy vs BIP results of every ablation into one table."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [
    ("None (reference, _backup_v17)", os.path.join(HERE, "..", "_backup_v17", "eval_log.txt"), "-", "-", "-"),
    ("A1 bed types only", os.path.join(HERE, "A1_bed_types_only", "eval_log.txt"), "on", "off", "off"),
    ("A2 realistic stays only", os.path.join(HERE, "A2_realistic_stays_only", "eval_log.txt"), "off", "on", "off"),
    ("A4 urgent hospital only", os.path.join(HERE, "A4_urgent_hospital_only", "eval_log.txt"), "off", "off", "on"),
    ("All three (Attempt2)", os.path.join(HERE, "..", "eval_log.txt"), "on", "on", "on"),
]
PAIRED = re.compile(r"(NeSy_greedy|NeSy_RL)\s*:\s*([+-][\d.]+) \+/-\s*([\d.]+)\s*\(([+-][\d.]+)%\) \| better in (\d+)/(\d+) worlds \| paired t-test p = (\S+)")
TOTAL = re.compile(r"Total utility R \(per world\)\s*\|\s*([-\d.]+)\s*\|\s*([-\d.]+)\s*\|\s*([-\d.]+)")


def parse(path):
    if not os.path.exists(path):
        return None
    text = open(path).read()
    paired = {m.group(1): m.groups()[1:] for m in PAIRED.finditer(text)}
    total = TOTAL.search(text)
    if "NeSy_RL" not in paired or total is None:
        return None
    return paired, total.groups()


print("=" * 118)
print("  ABLATION STUDY: paired utility difference vs BIP_technique (mean +/- 95% CI per world, 14 days)")
print("  point 1 = bed types, point 2 = realistic stays, point 4 = urgent patients waiting in hospital")
print("=" * 118)
print(f"{'Setting':<31}|{'pt1':^5}|{'pt2':^5}|{'pt4':^5}| {'BIP':>8} | {'NeSy_greedy vs BIP':<26}| {'NeSy_RL vs BIP':<26}| {'wins':>6} | {'p':>8}")
print("-" * 118)
for label, path, p1, p2, p4 in ROWS:
    res = parse(path)
    if res is None:
        print(f"{label:<31}|{p1:^5}|{p2:^5}|{p4:^5}| (no results yet: {os.path.relpath(path, HERE)})")
        continue
    paired, (bip, _, _) = res
    g, r = paired.get("NeSy_greedy"), paired["NeSy_RL"]
    gtxt = f"{g[0]:>7} +/- {g[1]:>6} ({g[2]}%)" if g else "-"
    rtxt = f"{r[0]:>7} +/- {r[1]:>6} ({r[2]}%)"
    print(f"{label:<31}|{p1:^5}|{p2:^5}|{p4:^5}| {float(bip):8.1f} | {gtxt:<26}| {rtxt:<26}| {r[3]:>2}/{r[4]:<3} | {r[5]:>8}")
print("=" * 118)
print("  The reference row (_backup_v17) is the version before points 1, 2 and 4 were added.")
