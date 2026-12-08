"""
Figures for main.py:
  plot_concrete_example: how one NeSy_RL decision pays off over the following days
  plot_cumulative_gap:   cumulative utility per day and the gap NeSy_RL - BIP_technique
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import config

# Policy colours (fixed per policy in every panel): categorical slots 1 and 2
BIP_COLOR, NESY_COLOR = "#257de0", "#f47230"
# Placement state of a patient (strip): waiting = neutral, temporary = hatched, permanent = solid
WAIT_COLOR, PLACED_COLOR = "#d6d6d6", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
POLICIES = (("BIP", "BIP_technique", BIP_COLOR), ("NeSy", "NeSy_RL", NESY_COLOR))


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b3b3b3")
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _state(label):
    """(state, home text) from a ledger label."""
    if label == "-":
        return None, ""
    if label.startswith("waiting"):
        return "waiting", "wait"
    home = label.split("NH")[-1][0]
    if "temporary" in label:
        return "temporary", f"NH{home}"
    return "permanent", f"NH{home}"


def _event(label, util):
    """Short annotation for days where something happens to the patient."""
    if label.startswith("admitted"):
        kind = "temp" if "temporary" in label else "perm"
        return f"admitted NH{label.split('NH')[1][0]} ({kind}) {util:+.0f}"
    if label.startswith("transferred"):
        return f"transfer NH{label.split('NH')[1][0]}->NH{label.split('NH')[2][0]} {util:+.0f}"
    if "abandoned" in label:
        return f"abandoned {util:+.0f}"
    return None


def _status_strip(ax, ledger, p, days):
    for row, (key, name, _) in enumerate(POLICIES):
        y = 1 - row
        for d in days:
            state, text = _state(ledger[key][d - 1].get(p, ("-", 0.0))[0])
            if state is None:
                continue
            face = {"waiting": WAIT_COLOR, "temporary": "white", "permanent": PLACED_COLOR}[state]
            ax.add_patch(Rectangle((d - 0.5, y - 0.38), 1.0, 0.76, facecolor=face,
                                   edgecolor="white" if state != "temporary" else PLACED_COLOR,
                                   hatch="////" if state == "temporary" else None, linewidth=1.5))
            ax.text(d, y, text, ha="center", va="center", fontsize=7,
                    color="white" if state == "permanent" else TEXT,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6) if state == "temporary" else None)
    ax.set_xlim(days[0] - 0.6, days[-1] + 0.6)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0], [name for _, name, _ in POLICIES], fontsize=8)
    for lbl, (_, _, c) in zip(ax.get_yticklabels(), POLICIES):
        lbl.set_color(TEXT)
    ax.set_xticks(days, [])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def _patient_curve(ax, ledger, p, days):
    final = {}
    for key, name, color in POLICIES:
        cum, ys = 0.0, []
        for d in days:
            label, util = ledger[key][d - 1].get(p, ("-", 0.0))
            cum += util
            ys.append(cum)
            ev = _event(label, util)
            if ev:
                ax.annotate(ev, (d, cum), xytext=(7, 6 if key == "NeSy" else -12), textcoords="offset points",
                            ha="left", fontsize=7, color=TEXT_2,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.plot(days, ys, color=color, linewidth=2, marker="o", markersize=4, label=name)
        final[key] = ys[-1]
    ax.axhline(0, color="#b3b3b3", linewidth=0.8)
    gap = final["NeSy"] - final["BIP"]
    ax.annotate(f"gap {gap:+.1f}", (days[-1], (final["NeSy"] + final["BIP"]) / 2), xytext=(8, 0),
                textcoords="offset points", fontsize=8, color=TEXT, va="center", fontweight="bold")
    ax.annotate("", xy=(days[-1] + 0.25, final["NeSy"]), xytext=(days[-1] + 0.25, final["BIP"]),
                arrowprops=dict(arrowstyle="<->", color=TEXT_2, linewidth=1))
    ax.set_xlim(days[0] - 0.6, days[-1] + 2.2)
    ax.set_xticks(days)
    ax.set_xlabel("Day", fontsize=8, color=TEXT_2)
    ax.set_ylabel("Cumulative utility of this patient", fontsize=8, color=TEXT_2)
    ax.margins(y=0.18)
    _style(ax)


def plot_concrete_example(example, ledger, patient_tag, describe_plan, path):
    D, r, gaps, ranked, shown = (example[k] for k in ("day", "record", "gaps", "ranked", "shown"))
    days = list(range(D, config.SIMULATION_DAYS + 1))

    fig = plt.figure(figsize=(16, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 2.6], width_ratios=[1.25, 1.25, 1], hspace=0.12, wspace=0.45)
    roles = ["gains most", "pays the price (trade-off)"]
    for col, p in enumerate(shown):
        strip = fig.add_subplot(gs[0, col])
        curve = fig.add_subplot(gs[1, col])
        b_dec, n_dec = r["patients"][p]
        strip.set_title(f"{patient_tag(p, ledger)} - {roles[col]}\nDay {D}: BIP plan = {b_dec}  |  "
                        f"NeSy_RL = {n_dec}", fontsize=9, color=TEXT, loc="left")
        _status_strip(strip, ledger, p, days)
        _patient_curve(curve, ledger, p, days)
        strip.set_xlim(curve.get_xlim())

    # All patients decided differently on day D: realized gain per patient
    ax = fig.add_subplot(gs[:, 2])
    order = ranked[::-1]
    vals = [gaps[p] for p in order]
    colors = [NESY_COLOR if v >= 0 else BIP_COLOR for v in vals]
    ax.barh(range(len(order)), vals, color=colors, height=0.6, edgecolor="white", linewidth=2)
    ax.set_yticks(range(len(order)), [patient_tag(p, ledger) for p in order], fontsize=8)
    for i, v in enumerate(vals):
        ax.text(v + (6 if v >= 0 else -6), i, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=8, color=TEXT)
    ax.axvline(0, color="#b3b3b3", linewidth=0.8)
    lo, hi = min(vals + [0]), max(vals + [0])
    ax.set_xlim(lo - 0.25 * (hi - lo) - 10, hi + 0.25 * (hi - lo) + 10)
    ax.set_xlabel(f"Utility gain NeSy_RL - BIP_technique, day {D} to {config.SIMULATION_DAYS}",
                  fontsize=8, color=TEXT_2)
    ax.set_title(f"All {len(order)} patients decided differently on day {D}\n"
                 f"total gain {sum(vals):+.1f}", fontsize=9, color=TEXT, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)

    handles = [Line2D([], [], color=BIP_COLOR, linewidth=2, marker="o", markersize=4, label="BIP_technique"),
               Line2D([], [], color=NESY_COLOR, linewidth=2, marker="o", markersize=4, label="NeSy_RL"),
               Patch(facecolor=WAIT_COLOR, label="waiting (at home / hospital)"),
               Patch(facecolor="white", edgecolor=PLACED_COLOR, hatch="////", label="temporary bed (non-preferred NH)"),
               Patch(facecolor=PLACED_COLOR, label="permanent bed (preferred NH)"),
               Patch(facecolor=NESY_COLOR, label="NeSy_RL ahead"),
               Patch(facecolor=BIP_COLOR, label="BIP_technique ahead")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.06, 0.045, f"Strips and curves follow each policy's actual run from day {D}; the 'BIP plan' in the titles is "
             f"what BIP would decide in NeSy_RL's day-{D} state (the BIP run's own state can already differ).",
             fontsize=7.5, color=TEXT_2)
    fig.suptitle(f"How one NeSy_RL decision pays off: on day {D} the {config.LOOKAHEAD_HORIZON}-day lookahead chose "
                 f"'{r['chosen']}' ({describe_plan(r['chosen'])}) instead of the BIP plan "
                 f"(estimated gain {r['gain']:+.1f})", fontsize=11, color=TEXT, x=0.06, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.14)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_cumulative_gap(bip_stats, nesy_stats, example_day, path, change_days=()):
    days = [s["Day"] for s in bip_stats]
    bip = [s["CumulativeUtility"] for s in bip_stats]
    nesy = [s["CumulativeUtility"] for s in nesy_stats]
    gap = [n - b for n, b in zip(nesy, bip)]

    fig, (top, bot) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    for ys, (_, name, color) in zip((bip, nesy), POLICIES):
        top.plot(days, ys, color=color, linewidth=2, marker="o", markersize=4, label=name)
        top.annotate(f"{name} {ys[-1]:.1f}", (days[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                     va="center", fontsize=8, color=TEXT)
    top.set_ylabel("Cumulative utility (all patients)", fontsize=9, color=TEXT_2)
    top.legend(fontsize=8, frameon=False, loc="upper right")
    top.set_title("Cumulative utility per day", fontsize=10, color=TEXT, loc="left")
    _style(top)

    bot.bar(days, gap, color=[NESY_COLOR if g >= 0 else BIP_COLOR for g in gap], width=0.6,
            edgecolor="white", linewidth=2)
    bot.axhline(0, color="#b3b3b3", linewidth=0.8)
    for d, g in zip(days, gap):
        if d in (days[0], days[-1], example_day) or g == max(gap) or g == min(gap):
            bot.annotate(f"{g:+.1f}", (d, g), xytext=(0, 4 if g >= 0 else -11), textcoords="offset points",
                         ha="center", fontsize=8, color=TEXT, zorder=3,
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    bot.set_ylabel("Gap NeSy_RL - BIP_technique", fontsize=9, color=TEXT_2)
    bot.set_xlabel("Day", fontsize=9, color=TEXT_2)
    bot.set_title("Gap over time  (orange: NeSy_RL ahead, blue: BIP_technique ahead)", fontsize=10,
                  color=TEXT, loc="left")
    bot.set_xticks(days)
    bot.margins(y=0.2)
    _style(bot)

    for ax in (top, bot):
        for d in change_days:
            ax.axvline(d, color="#b3b3b3", linewidth=0.8, linestyle=":", zorder=0)
        if example_day is not None:
            ax.axvline(example_day, color=TEXT_2, linewidth=1.2, linestyle="--", zorder=0)
    if example_day is not None:
        top.annotate(f"example decision (day {example_day})", (example_day, top.get_ylim()[1]), xytext=(4, -12),
                     textcoords="offset points", fontsize=8, color=TEXT_2,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    if change_days:
        top.text(0.0, -0.02, "dotted lines: days NeSy_RL chose a different plan than BIP", fontsize=7,
                 color=TEXT_2, transform=top.transAxes, va="top")
    fig.suptitle(f"{config.SIMULATION_DAYS}-day run: NeSy_RL vs BIP_technique (same arrivals, discharges and "
                 f"abandonment draws)", fontsize=11, color=TEXT, x=0.08, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
