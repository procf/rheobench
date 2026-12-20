"""Stretch reach of exponential shear (King, Pashkovski, Patterson, McKinley, arXiv:2611.10780),
gamma(t) = 2 sinh(a t), gammadot = 2 a cosh(a t), for the three reference fluids of the Perspective.

Reach as in Eq. (1) of the Perspective, applied instant by instant: lam * max_t (gammadot/2) sin 2 chi_p(t),
with chi_p the orientation of the polymer stress. The run stops at lam*gammadot = WI_MAX or a t = 7,
whichever comes first. Check: UCM at long times gives lam*a + 1/2 (their Eq. 17).
"""
import sys, os, json
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M

REFS = {
    "UCM": ("maxwell", dict(lam=1.0, eta_p=0.9, eta_s=0.1)),
    "Giesekus": ("giesekus", dict(lam=1.0, eta_p=0.9, eta_s=0.1, alpha=0.3)),
    "FENE-P": ("fenep", dict(lam=1.0, eta_p=0.9, eta_s=0.1, b=50.0)),
    "ePTT": ("ptt", dict(lam=1.0, eta_p=0.9, eta_s=0.1, eps=0.1)),
}


def expshear_L(a):
    return lambda t: M.shear_L(2 * a * np.cosh(a * t))


def run(model, p, a, wi_max=1000.0, at_max=7.0):
    t_end = min(at_max / a, np.arccosh(max(wi_max / (2 * a * p["lam"]), 1.0)) / a)
    t = np.linspace(0, t_end, 2000)[1:]
    tau = M.integrate(model, p, expshear_L(a), t)
    gd = 2 * a * np.cosh(a * t)
    chi = 0.5 * np.arctan2(2 * tau[:, 0, 1], tau[:, 0, 0] - tau[:, 1, 1])
    proj = p["lam"] * 0.5 * gd * np.sin(2 * chi)
    return dict(reach=float(proj.max()), wi_end=float(p["lam"] * gd[-1]), at_end=float(a * t_end),
                reach_end=float(proj[-1]))


if __name__ == "__main__":
    out = {}
    for name, (m, p) in REFS.items():
        out[name] = {}
        for al in [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
            try:
                r = run(m, p, al)
            except Exception as e:
                r = dict(error=repr(e)[:80])
            out[name][al] = r
            print("%-9s lam*a=%5.2f  reach=%7.2f  (UCM formula lam*a+1/2 = %5.2f)  lam*gdot_end=%7.1f  a*t_end=%.1f"
                  % (name, al, r.get("reach", np.nan), al + 0.5, r.get("wi_end", np.nan), r.get("at_end", np.nan)))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "expshear_reach.json"), "w"), indent=1)
