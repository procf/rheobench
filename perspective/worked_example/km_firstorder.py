"""First-order effect of a Newtonian solvent on the King-McKinley reconstruction.

For a single-tensor polymer stress tau plus a solvent 2 eta_s D, the reconstruction error is, to first
order in x = eta_s gdot / tau_12 (solvent-to-polymer shear stress ratio):
    ln(eta_[P1] / eta_P1) = - x cos^2(2 chi_p) (1 + n),
with chi_p the orientation angle of the polymer stress and n = d ln eta_P1^p / d ln edot the local slope of
the polymer planar extensional viscosity at the polymer stretch rate edot_p = (gdot/2) sin 2 chi_p.
This script compares the formula with the exact computation for Giesekus and ePTT polymers.
"""
import json
import numpy as np
import models as M
from km_suite import fluid_shear, fluid_planar


def polymer_planar(model, p, ed):
    return M.steady_planar(model, dict(p, eta_s=0.0), [ed])[0]


def run(model, p_poly, beta, gds):
    eta_s = beta * p_poly["eta_p"] / (1 - beta)
    rows = []
    for gd in gds:
        tau = M.integrate(model, p_poly, lambda t: M.shear_L(gd), np.array([60.0 * max(p_poly["lam"], 1)]))[-1]
        t12, N1 = tau[0, 1], tau[0, 0] - tau[1, 1]
        dt = np.hypot(N1, 2 * t12); c2 = (2 * t12 / dt) ** 2; cos2 = 1 - c2
        ep = gd * t12 / dt
        h = 1e-3
        n = (np.log(polymer_planar(model, p_poly, ep * np.exp(h))) - np.log(polymer_planar(model, p_poly, ep * np.exp(-h)))) / (2 * h)
        x = eta_s * gd / t12
        pred = -x * cos2 * (1 + n)
        # exact: composite of the total stress against the true planar viscosity of polymer + solvent
        s12, ds = t12 + eta_s * gd, np.hypot(N1, 2 * (t12 + eta_s * gd))
        ee = gd * s12 / ds
        exact = np.log((ds / ee) / (polymer_planar(model, p_poly, ee) + 4 * eta_s))
        rows.append(dict(gd=float(gd), x=float(x), cos2=float(cos2), n=float(n), pred=float(pred), exact=float(exact), edot_eff=float(ee)))
    return rows


if __name__ == "__main__":
    gds = np.logspace(-1, 2.3, 24)
    cases = {"Giesekus alpha=0.3": ("giesekus", dict(lam=1.0, eta_p=1.0, eta_s=0.0, alpha=0.3)),
             "ePTT eps=0.1": ("ptt", dict(lam=1.0, eta_p=1.0, eta_s=0.0, eps=0.1))}
    out = {}
    for name, (m, p) in cases.items():
        for beta in [1e-4, 1e-3, 1e-2, 0.1]:
            rows = run(m, p, beta, gds); out[f"{name}, beta={beta:g}"] = rows
            r = np.array([[q["x"], q["pred"], q["exact"]] for q in rows])
            small = r[:, 0] < 0.1
            rel = np.abs(r[small, 1] - r[small, 2]) / np.maximum(np.abs(r[small, 2]), 1e-12)
            print("%-28s beta=%-6g  max x %.3f  max|exact| %.3f  rel. error of formula where x<0.1: median %.3f, max %.3f"
                  % (name, beta, r[:, 0].max(), np.abs(r[:, 2]).max(), np.median(rel) if rel.size else np.nan, rel.max() if rel.size else np.nan))
    json.dump(out, open("km_firstorder.json", "w"))
