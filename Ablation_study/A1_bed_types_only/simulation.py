import numpy as np
import config
from environment import WAITING, PLACED, apply_allocation, advance_day, preferred_home, early_transfer_mask
from symbolic_rules import calculate_chapter5_reward
from ppo_agent import abandonment_cost

HIGH = config.URGENCY_LEVELS.index("high")


def execute_day(state, actions, exo, d):
    """
    Executes day-1 decisions x^t on `state`, advances the clock by Delta with the shared
    exogenous draws exo[*][d], and returns the day's metrics.
    """
    n_star = preferred_home(state)
    utility = calculate_chapter5_reward(actions, state)
    early = early_transfer_mask(state)
    kept_waiting = (state["status"] == WAITING) & (actions == 0)
    waiting_cost = float(np.asarray(config.URGENCY_WAITING_COST)[state["urgency"][kept_waiting]].sum())

    admitted, transferred = apply_allocation(state, actions)
    events = advance_day(state, exo, d)

    admitted = np.asarray(admitted, dtype=np.int64)
    transferred = np.asarray(transferred, dtype=np.int64)
    at_pref = actions[admitted] == n_star[admitted]
    abandon_penalty = abandonment_cost(events)
    return {
        "net": utility - abandon_penalty,
        "abandon_penalty": abandon_penalty,
        "waiting_cost": waiting_cost,
        "admitted": len(admitted),
        "admitted_preferred": int(at_pref.sum()),
        "admitted_temporary": int((~at_pref).sum()),
        "high_admitted": int((state["urgency"][admitted] == HIGH).sum()),
        "high_admitted_wait": float(state["wait"][admitted][state["urgency"][admitted] == HIGH].sum()),
        "transfers": len(transferred),
        "transfers_to_preferred": int((actions[transferred] == n_star[transferred]).sum()),
        "early_transfers": int(early[transferred].sum()),
        "abandoned": len(events["abandoned"]),
        "events": events,
    }


def placed_at_preferred_share(state):
    """Share of currently placed tracked patients who are in their preferred home."""
    placed = state["status"] == PLACED
    if not placed.any():
        return float("nan")
    return float((state["loc"][placed] == preferred_home(state)[placed]).mean())
