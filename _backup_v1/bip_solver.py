import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import config

class MyopicBIPSolver:
    """
    Solves the myopic single-period Binary Integer Program (BIP_technique)
    to maximize immediate utility R_t given current bed capacities c_n(t).
    """
    def __init__(self, num_patients=config.NUM_PATIENTS, num_homes=config.NUM_HOMES):
        self.num_patients = num_patients
        self.num_homes = num_homes
        self.num_actions = num_homes + 1  # 0=Home, 1..N=Facilities

    def solve(self, wait_times, locations, preferences, bed_capacities):
        num_vars = self.num_patients * self.num_actions
        c = np.zeros(num_vars)

        # 1. Build Objective Function Coefficients (Maximize u_pn)
        for p in range(self.num_patients):
            lp = int(locations[p])
            wp = float(wait_times[p])
            for n in range(self.num_actions):
                var_idx = p * self.num_actions + n
                g_pn = float(preferences[p, n])

                if n == lp:
                    u_pn = 0.0
                elif lp == 0 and n != 0:
                    v_U = 0.1 * wp
                    u_pn = g_pn + v_U
                elif lp != 0 and n != 0 and n != lp:
                    g_plp = float(preferences[p, lp])
                    u_pn = g_pn - g_plp - config.REPLACEMENT_PENALTY_K
                else:
                    u_pn = 0.0

                c[var_idx] = -u_pn  # Negative for minimization in SciPy

        # 2. Constraint: Exactly one action per patient sum_n x_pn = 1
        A_eq = np.zeros((self.num_patients, num_vars))
        for p in range(self.num_patients):
            for n in range(self.num_actions):
                A_eq[p, p * self.num_actions + n] = 1.0
        eq_constraint = LinearConstraint(A_eq, lb=np.ones(self.num_patients), ub=np.ones(self.num_patients))

        # 3. Constraint: Capacity limits sum_p x_pn <= c_n(t) for n=1..N
        A_ub = np.zeros((self.num_homes, num_vars))
        ub_limits = np.zeros(self.num_homes)
        for n in range(1, self.num_homes + 1):
            ub_limits[n - 1] = float(bed_capacities[n - 1])
            for p in range(self.num_patients):
                A_ub[n - 1, p * self.num_actions + n] = 1.0
        cap_constraint = LinearConstraint(A_ub, lb=np.zeros(self.num_homes), ub=ub_limits)

        # 4. Constraint: Non-returnability (l_p != 0 -> x_p0 = 0)
        bounds_lb = np.zeros(num_vars)
        bounds_ub = np.ones(num_vars)
        for p in range(self.num_patients):
            if locations[p] != 0:
                bounds_ub[p * self.num_actions + 0] = 0.0

        bounds = Bounds(lb=bounds_lb, ub=bounds_ub)
        integrality = np.ones(num_vars)  # All variables binary integer

        # Solve Linear Integer Program
        res = milp(c=c, integrality=integrality, bounds=bounds, constraints=[eq_constraint, cap_constraint])

        if res.success:
            x_sol = res.x.reshape((self.num_patients, self.num_actions))
            actions = np.argmax(x_sol, axis=1)
            step_reward = -res.fun
        else:
            actions = locations.numpy().astype(int)
            step_reward = 0.0

        return actions, step_reward