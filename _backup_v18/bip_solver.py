import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import config
from environment import WAITING, PLACED, capacities, preferred_home, temporary_mask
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

    def solve(self, state, force_wait=(), forbid_temporary=()):
        """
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

        # 3. Capacity: newly admitted/transferred into n <= c_n(t)
        A_ub = np.zeros((self.num_homes, num_p * A))
        for n in range(1, A):
            cols = np.arange(num_p) * A + n
            A_ub[n - 1, cols[lp != n]] = 1.0
        caps = capacities(state).astype(float)
        cap_constraint = LinearConstraint(A_ub, lb=0.0, ub=caps)
        constraints = [eq_constraint, cap_constraint]

        # 3b. Transfer priority: free beds at home n go first to temporary residents preferring n
        #     sum_{p temporary, n*_p = n} x_pn >= min(c_n(t), #such residents)
        if config.TRANSFER_PRIORITY:
            n_star = preferred_home(state)[active]
            temp = temporary_mask(state)[active]
            for n in range(1, A):
                queue = np.flatnonzero(temp & (n_star == n))
                need = min(caps[n - 1], len(queue))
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
