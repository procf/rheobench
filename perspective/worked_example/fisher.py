"""Part 1: Fisher information (Cramer-Rao bounds) for Giesekus parameters under different data sets.
Part 2: structural test. Fit ePTT to the standard rheometer data of a Giesekus fluid, then compare
        the two models across the flow-type plane.
"""
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc
import models as M

P0 = dict(lam=1.0, eta_p=0.9, eta_s=0.1, alpha=0.3)
NAMES = ["lam", "eta_p", "eta_s", "alpha"]
REL = 0.05            # 5 % relative noise on magnitudes
ANG = np.deg2rad(2.0)  # 2 degree noise on orientation angle

WL = np.logspace(-2, 2, 25)          # SAOS lam*omega
WI_SS = np.logspace(-2, 2, 25)       # steady shear Wi
WI_SU = np.array([0.3, 1, 3, 10, 30])
TS = np.logspace(-1.5, 1.2, 10)      # t/lam for transients
WI_EX = np.array([0.1, 0.3, 1, 3, 10])

# flow-cell ensemble: Sobol points in (xi, log10 Wi), xi in [-0.5, 1], Wi in [0.1, 30]
_s = qmc.Sobol(2, scramble=True, seed=1).random(32)[:25]
XI_FC = -0.5 + 1.5 * _s[:, 0]
WI_FC = 10 ** (-1 + np.log10(300) * _s[:, 1])


def obs(model, p, which):
    """Return (values, sigma) for a data set; magnitudes in log space with REL noise."""
    vals, sig = [], []
    def add_mag(x):
        vals.append(np.log(np.abs(np.ravel(x)))); sig.append(np.full(np.size(x), REL))
    def add_ang(x):
        vals.append(np.ravel(x)); sig.append(np.full(np.size(x), ANG))
    if "saos" in which:
        add_mag(M.saos(p, WL))
    if "ss" in which:
        r = M.steady_shear(model, p, WI_SS); add_mag(r[:, :2])
    if "n2" in which:
        r = M.steady_shear(model, p, WI_SS); add_mag(r[:, 2])
    if "su" in which:
        add_mag(M.startup_shear(model, p, WI_SU, TS))
    if "ext" in which:
        add_mag(M.startup_uniax(model, p, WI_EX, TS))
    if "pl" in which:
        add_mag(M.steady_planar(model, p, WI_SS / 2))
    if "fc" in which:
        r = M.mixed_flow(model, p, XI_FC, WI_FC); add_mag(r[:, 0]); add_ang(r[:, 1])
    return np.concatenate(vals), np.concatenate(sig)


def fisher(which, n_ref=50, h=1e-4):
    v0, s = obs("giesekus", P0, which)
    J = np.zeros((v0.size, len(NAMES)))
    for k, n in enumerate(NAMES):
        pp, pm = dict(P0), dict(P0)
        pp[n] *= np.exp(h); pm[n] *= np.exp(-h)
        J[:, k] = (obs("giesekus", pp, which)[0] - obs("giesekus", pm, which)[0]) / (2 * h)
    W = J / s[:, None]
    F = W.T @ W * (n_ref / v0.size)   # normalized to n_ref observations
    return F, v0.size


DATASETS = {
    "SAOS only": ["saos"],
    "Rheometer: SAOS + steady shear (eta, N1)": ["saos", "ss"],
    "Rheometer + start-up shear": ["saos", "ss", "su"],
    "Rheometer + N2": ["saos", "ss", "n2"],
    "Uniaxial extension start-up": ["ext"],
    "Steady planar extension": ["pl"],
    "Rheometer + uniaxial extension": ["saos", "ss", "ext"],
    "Rheometer + flow cell": ["saos", "ss", "fc"],
    "Flow cell (mixed flows, birefringence)": ["fc"],
}

results = {}
for name, which in DATASETS.items():
    F, n = fisher(which)
    ev, evec = np.linalg.eigh(F)
    try:
        crb = np.sqrt(np.diag(np.linalg.inv(F)))
        if not np.all(np.isfinite(crb)) or ev[0] < 1e-10 * ev[-1]:
            raise np.linalg.LinAlgError
        crb = {k: float(c) for k, c in zip(NAMES, crb)}
    except np.linalg.LinAlgError:
        crb = "singular"
    results[name] = dict(n_obs=int(n), crb_rel_std=crb, cond=float(ev[-1] / max(ev[0], 1e-300)),
                         weakest_direction=dict(zip(NAMES, np.round(evec[:, 0], 3).tolist())))
    print(f"\n{name}  (n = {n}, normalized to 50 obs)")
    print("  CRB relative std:", crb)
    print("  condition number: %.2e" % results[name]["cond"])

# ---------------- Part 2: structural non-identifiability ----------------
def resid_ptt(q):
    p = dict(lam=np.exp(q[0]), eta_p=np.exp(q[1]), eta_s=np.exp(q[2]), eps=np.exp(q[3]))
    return (obs("ptt", p, ["saos", "ss"])[0] - TARGET) / SIG

TARGET, SIG = obs("giesekus", P0, ["saos", "ss"])
best = None
for e0 in [0.05, 0.15, 0.3, 0.6]:
    r = least_squares(resid_ptt, np.log([1.0, 0.9, 0.1, e0]), xtol=1e-12, ftol=1e-12)
    if best is None or r.cost < best.cost:
        best = r
PP = dict(lam=float(np.exp(best.x[0])), eta_p=float(np.exp(best.x[1])),
          eta_s=float(np.exp(best.x[2])), eps=float(np.exp(best.x[3])))
rms = float(np.sqrt(np.mean((best.fun * SIG) ** 2)))
print("\nePTT fitted to Giesekus rheometer data:", PP, " rms log-residual = %.3f" % rms)

def maxdev(model_a, pa, model_b, pb, which):
    a = obs(model_a, pa, which)[0]; b = obs(model_b, pb, which)[0]
    return float(np.max(np.abs(a - b)))

wi_e = np.logspace(-1, 2, 31)
etaE_g = M.steady_uniax("giesekus", P0, wi_e)
etaE_p = M.steady_uniax("ptt", PP, wi_e)
etaP_g = M.steady_planar("giesekus", P0, wi_e)
etaP_p = M.steady_planar("ptt", PP, wi_e)
print("eta_P1 ratio PTT/Giesekus at Wi_e = 1, 3, 10, 30, 100:",
      [round(float(etaP_p[i] / etaP_g[i]), 2) for i in [10, 15, 20, 25, 30]])
ss_g = M.steady_shear("giesekus", P0, WI_SS); ss_p = M.steady_shear("ptt", PP, WI_SS)
print("max |dlog| in eta:", np.max(np.abs(np.log(ss_g[:, 0] / ss_p[:, 0]))),
      " N1:", np.max(np.abs(np.log(ss_g[:, 1] / ss_p[:, 1]))))
print("eta_E ratio PTT/Giesekus at Wi_e = 1, 3, 10, 30, 100:",
      [round(float(etaE_p[i] / etaE_g[i]), 2) for i in [10, 15, 20, 25, 30]])

# maps over the flow-type plane
xg = np.linspace(-0.5, 1.0, 31); wg = np.logspace(-1, np.log10(30), 31)
sens = np.zeros((wg.size, xg.size)); disc = np.zeros_like(sens)
h = 1e-4
for i, w in enumerate(wg):
    xs = xg; ws = np.full(xg.size, w)
    pp, pm = dict(P0), dict(P0); pp["alpha"] *= np.exp(h); pm["alpha"] *= np.exp(-h)
    dp = M.mixed_flow("giesekus", pp, xs, ws)[:, 0]; dm = M.mixed_flow("giesekus", pm, xs, ws)[:, 0]
    sens[i] = (np.log(dp) - np.log(dm)) / (2 * h)
    g = M.mixed_flow("giesekus", P0, xs, ws)[:, 0]; q = M.mixed_flow("ptt", PP, xs, ws)[:, 0]
    disc[i] = np.log(q / g)

np.savez("maps.npz", xg=xg, wg=wg, sens=sens, disc=disc, wi_e=wi_e, etaE_g=etaE_g, etaE_p=etaE_p, etaP_g=etaP_g, etaP_p=etaP_p,
         wi_ss=WI_SS, ss_g=ss_g, ss_p=ss_p, xi_fc=XI_FC, wi_fc=WI_FC)
json.dump(dict(fisher=results, ptt_fit=PP, ptt_rms=rms), open("results.json", "w"), indent=2)
