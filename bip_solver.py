import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import config
from symbolic_rules import calculate_chapter5_reward

class MyopicBIPSolver:
    """Implements Chapter 5's Myopic Binary Integer Program (BIP)."""
    def __init__(self, num_patients=config.NUM_PATIENTS, num_homes=config.NUM_HOMES):
        self.num_patients = num_patients
        self.num_homes = num_homes
        self.num_choices = num_homes + 1

    def solve(self, wait_times, current_locations, preferences, bed_capacities):
        P = self.num_patients
        N = self.num_homes
        num_vars = P * self.num_choices

        c = np.zeros(num_vars)
        for p in range(P):
            lp = int(current_locations[p])
            wp = float(wait_times[p])
            for n in range(self.num_choices):
                idx = p * self.num_choices + n
                g_pn = float(preferences[p, n])
                
                if n == lp:
                    u_pn = 0.0
                elif lp == 0 and n != 0:
                    u_pn = g_pn + 0.1 * wp
                elif lp != 0 and n != 0 and n != lp:
                    g_plp = float(preferences[p, lp])
                    u_pn = g_pn - g_plp - config.REPLACEMENT_PENALTY_K
                else:
                    u_pn = -1e5
                    
                c[idx] = -u_pn

        A_eq = np.zeros((P, num_vars))
        for p in range(P):
            A_eq[p, p * self.num_choices : (p + 1) * self.num_choices] = 1.0
        constraints_eq = LinearConstraint(A_eq, lb=np.ones(P), ub=np.ones(P))

        A_cap = np.zeros((N, num_vars))
        for n in range(1, N + 1):
            for p in range(P):
                A_cap[n - 1, p * self.num_choices + n] = 1.0
        
        cap_bounds = np.maximum(0, bed_capacities.numpy())
        constraints_cap = LinearConstraint(A_cap, lb=np.zeros(N), ub=cap_bounds)

        bounds_lb = np.zeros(num_vars)
        bounds_ub = np.ones(num_vars)
        for p in range(P):
            if current_locations[p] != 0:
                bounds_ub[p * self.num_choices + 0] = 0.0

        integrality = np.ones(num_vars)
        bounds = Bounds(lb=bounds_lb, ub=bounds_ub)

        res = milp(c=c, integrality=integrality, constraints=[constraints_eq, constraints_cap], bounds=bounds)

        if res.success:
            x_sol = res.x.reshape(P, self.num_choices)
            actions = np.argmax(x_sol, axis=1)
        else:
            actions = current_locations.numpy().astype(int)

        reward = calculate_chapter5_reward(actions, wait_times, current_locations, preferences)
        return actions, reward