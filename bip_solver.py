import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import config
from environment import WAITING, PLACED, typed_capacities, preferred_home, temporary_mask
from symbolic_rules import utility_function, compute_symbolic_mask


class MyopicBIPSolver:
    """
    Solves the myopic single-period Binary Integer Program (BIP_technique) on a static
    snapshot of the system at each decision epoch t_n (Delta = 1 day): it maximizes the
    immediate utility R_t subject to the CURRENT bed capacities c_n(t) only, ignoring
    expected discharges, arrivals and abandonments over the coming days.
    """
    def __init__(self, num_homes=config.NUM_HOMES):
        self.num_homes = num_homes
        self.num_actions = num_homes + 1  # 0=Home, 1..N=Facilities

    def solve(self, state, force_wait=(), forbid_temporary=(), reserve_flex=False, hold=None):
        """
        reserve_flex: somatic patients may not use flexible beds today (flex-reserve rule).
        hold: beds per home to keep empty today (hold-a-bed rule).
        force_wait: waiting patients that must stay home today (deferral rule).
        forbid_temporary: waiting patients that may only be admitted to their preferred home
        today (reservation rule).
        """
        status, locations = state["status"], state["loc"]
        actions = np.where(status == PLACED, locations, 0).astype(np.int64)

        # Only patients currently in the system (waiting or placed) are decision variables
        active = np.flatnonzero((status == WAITING) | (status == PLACED))
        num_p, A = len(active), self.num_actions
        if num_p == 0:
            return actions, 0.0

        # 1. Objective coefficients u_pn (same utility as the NeSy_RL reward; negated for SciPy)
        lp = locations[active]
        u = utility_function(state)[active]
        c = -u.ravel()

        # 2. Exactly one action per patient: sum_n x_pn = 1
        A_eq = np.kron(np.eye(num_p), np.ones(A))
        eq_constraint = LinearConstraint(A_eq, lb=1.0, ub=1.0)

        # 3. Capacity per bed type (somatic S, PG, flexible F free beds s_n, g_n, f_n): inflow
        #    of somatic patients <= s_n + f_n, of PG patients <= g_n + f_n, and of all <= s_n+g_n+f_n
        #    (for two care types these three rows are exactly the conditions for a valid bed match)
        typed = typed_capacities(state).astype(float)
        care = state["care"][active]
        rows, ub_cap = [], []
        for n in range(1, A):
            s, g, f = typed[n - 1]
            held = 0.0 if hold is None else float(hold[n - 1])
            inflow = np.zeros(num_p * A)
            inflow[np.arange(num_p)[lp != n] * A + n] = 1.0
            for k, cap in ((config.SOMATIC, s + f), (config.PG, g + f), (None, s + g + f - held)):
                row = inflow.copy()
                if k is not None:
                    row[np.arange(num_p)[care != k] * A + n] = 0.0
                rows.append(row)
                ub_cap.append(cap)
            if reserve_flex:   # waiting somatic patients may only use dedicated somatic beds
                row = inflow.copy()
                row[np.arange(num_p)[(care != config.SOMATIC) | (lp != 0)] * A + n] = 0.0
                rows.append(row)
                ub_cap.append(s)
        cap_constraint = LinearConstraint(np.array(rows), lb=0.0, ub=np.array(ub_cap))
        constraints = [eq_constraint, cap_constraint]

        # 3b. Transfer priority: free beds at home n go first to temporary residents preferring n
        #     sum_{p temporary, n*_p = n} x_pn >= the most of them that compatible free beds can take
        if config.TRANSFER_PRIORITY:
            n_star = preferred_home(state)[active]
            temp = temporary_mask(state)[active]
            for n in range(1, A):
                queue = np.flatnonzero(temp & (n_star == n))
                s, g, f = typed[n - 1]
                ts, tg = int((care[queue] == config.SOMATIC).sum()), int((care[queue] == config.PG).sum())
                held = 0.0 if hold is None else float(hold[n - 1])
                need = int(min(ts + tg, min(ts, s + f) + min(tg, g + f), min(ts, s) + min(tg, g) + f,
                               s + g + f - held))
                if need > 0:
                    row = np.zeros(num_p * A)
                    row[queue * A + n] = 1.0
                    constraints.append(LinearConstraint(row[None, :], lb=need, ub=np.inf))

        # 4. Symbolic movement rules (same M_pn(t) as NeSy_RL): non-returnability,
        #    no temporary -> temporary move, permanent placement is final
        ub = compute_symbolic_mask(state)[active].astype(float)
        ub[np.isin(active, list(force_wait)), 1:] = 0.0
        no_temp = np.flatnonzero(np.isin(active, list(forbid_temporary)))
        if len(no_temp):
            keep = ub[no_temp, preferred_home(state)[active[no_temp]]].copy()
            ub[no_temp, 1:] = 0.0
            ub[no_temp, preferred_home(state)[active[no_temp]]] = keep
        bounds = Bounds(lb=np.zeros(num_p * A), ub=ub.ravel())

        res = milp(c=c, integrality=np.ones(num_p * A), bounds=bounds, constraints=constraints)

        if res.success:
            actions[active] = np.argmax(res.x.reshape(num_p, A), axis=1)
            return actions, -res.fun
        return actions, 0.0
