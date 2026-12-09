"""Two example RheoBench submissions. Score them with

    python rheobench.py score examples/submission_example.py:newtonian
    python rheobench.py score examples/submission_example.py:model --fluid all

A model receives L_of_t, a function returning the 3x3 velocity-gradient tensor L_ij = dv_i/dx_j at
time t (simple shear at rate g is L[0, 1] = g), and t_eval, the times at which the stress is wanted.
The flow starts from rest at t = 0. It returns the total stress (pressure dropped), shape (len(t_eval), 3, 3).
"""
import numpy as np
from scipy.integrate import solve_ivp


def newtonian(L_of_t, t_eval, eta=1.0):
    """A plain function is enough."""
    return np.array([eta * (L_of_t(t) + L_of_t(t).T) for t in t_eval])


class OldroydB:
    """An object with a .stress method. eta_s (optional) is the solvent viscosity that is subtracted
    when the stretch reach is computed from the predicted stress."""

    def __init__(self, lam=1.0, eta_p=0.9, eta_s=0.1):
        self.lam, self.eta_p, self.eta_s = lam, eta_p, eta_s

    def stress(self, L_of_t, t_eval):
        def rhs(t, y):
            L = L_of_t(t); tau = y.reshape(3, 3)
            # upper convected Maxwell: lam (dtau/dt - L.tau - tau.L^T) + tau = eta_p (L + L^T)
            return (L @ tau + tau @ L.T + (self.eta_p * (L + L.T) - tau) / self.lam).ravel()
        sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), np.zeros(9), t_eval=t_eval,
                        method="LSODA", rtol=1e-8, atol=1e-10)
        tau = np.full((len(t_eval), 3, 3), np.nan)          # NaN beyond a blow-up is reported as "diverged"
        tau[: sol.y.shape[1]] = sol.y.T.reshape(-1, 3, 3)
        return tau + np.array([self.eta_s * (L_of_t(t) + L_of_t(t).T) for t in t_eval])


model = OldroydB()
