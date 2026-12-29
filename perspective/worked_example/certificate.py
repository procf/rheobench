"""Sec. V worked example: certifying learned constitutive models.

A known fluid (single-mode Giesekus, lam = 1 s, eta_p = 0.9, eta_s = 0.1 Pa s, alpha = 0.3) is
probed in LAOS at omega = 1 rad/s and gamma_0 = 0.1, 1, 3. Learned scalar models of the form used
in sparse identification of rheological equations,
    d sigma/dt = sum_j xi_j theta_j(sigma, gdot),
are fitted to the polymer shear stress (the total stress minus the known solvent stress eta_s*gdot, so that
the solvent term eta_s*d(gdot)/dt, which no term sigma^i gdot^j can represent, does not enter) with a library of odd polynomial terms up to fifth order (odd so that
the models respect sigma -> -sigma, gdot -> -gdot). Models with k = 1..12 terms are obtained by
greedy forward selection. For each we compute:
  - the training error and a two-part description length L(k) = (n/2) log2(RSS/n) + (k/2) log2 n;
  - the steady flow curve (roots of the right-hand side at fixed gdot) and whether it is monotonic;
  - start-up shear at lam*gdot = 1, 3, 10, 30 (a protocol absent from training): bounded or not.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import models as M

P = dict(lam=1.0, eta_p=0.9, eta_s=0.1, alpha=0.3)
W = 1.0
AMPS = [0.1, 1.0, 3.0]
NOISE = 0.02

# odd monomials sigma^i gdot^j with i + j odd, i + j <= 5
TERMS = [(i, j) for d in (1, 3, 5) for i in range(d, -1, -1) for j in [d - i]]
NAMES = [("" if i == 0 else ("\\sigma" if i == 1 else "\\sigma^%d" % i)) +
         ("" if j == 0 else ("\\dot\\gamma" if j == 1 else "\\dot\\gamma^%d" % j)) for i, j in TERMS]


def theta(s, g):
    return np.column_stack([s ** i * g ** j for i, j in TERMS])


def laos(g0):
    t = np.linspace(0, 8 * 2 * np.pi / W, 4000)
    L = lambda tt: M.shear_L(g0 * W * np.cos(W * tt))
    tau = M.integrate("giesekus", P, L, t)
    gd = g0 * W * np.cos(W * t)
    s = tau[:, 0, 1] + P["eta_s"] * gd
    keep = t > 4 * 2 * np.pi / W                       # discard start-up transient
    rng = np.random.default_rng(int(10 * g0) + 1)
    s = s * (1 + NOISE * rng.standard_normal(s.size))  # relative measurement noise on the total stress
    s = s - P["eta_s"] * gd                            # subtract the known solvent stress: learn the polymer stress
    # derivative from a smoothing fit of the noisy signal (Savitzky-Golay)
    from scipy.signal import savgol_filter
    dt = t[1] - t[0]
    ds = savgol_filter(s, 61, 3, deriv=1, delta=dt); s = savgol_filter(s, 61, 3)
    return s[keep], gd[keep], ds[keep], t[keep]


data = [laos(a) for a in AMPS]
S = np.concatenate([d[0] for d in data]); Gd = np.concatenate([d[1] for d in data]); dS = np.concatenate([d[2] for d in data])
# scale each amplitude equally (so the small-amplitude data are not swamped)
wts = np.concatenate([np.full(d[0].size, 1 / np.std(d[2])) for d in data])
Th = theta(S, Gd) * wts[:, None]; y = dS * wts
n = y.size


def fit(cols):
    xi, *_ = np.linalg.lstsq(Th[:, cols], y, rcond=None)
    r = y - Th[:, cols] @ xi
    return xi, float(r @ r)


# greedy forward selection
sel, models_k = [], []
for k in range(1, len(TERMS) + 1):
    best = None
    for c in range(len(TERMS)):
        if c in sel:
            continue
        xi, rss = fit(sel + [c])
        if best is None or rss < best[1]:
            best = (c, rss, xi)
    sel = sel + [best[0]]
    models_k.append(dict(k=k, cols=list(sel), xi=best[2].tolist(), rss=best[1]))


def rhs_learned(m):
    cols, xi = m["cols"], np.array(m["xi"])
    return lambda s, g: float((theta(np.array([s]), np.array([g]))[:, cols] @ xi)[0])


def flow_curve(m, gds):
    cols, xi = m["cols"], np.array(m["xi"])
    f = rhs_learned(m); out = []
    grid = np.linspace(0, 40, 4001)
    for g in gds:
        v = theta(grid, np.full(grid.size, g))[:, cols] @ xi
        idx = np.where((v[:-1] > 0) & (v[1:] <= 0))[0]          # stable roots: f decreasing through zero
        out.append(brentq(lambda s: f(s, g), grid[idx[0]], grid[idx[0] + 1]) if idx.size else np.nan)
    return np.array(out)


def startup(m, wi, T=20.0):
    f = rhs_learned(m)
    ev = lambda t, s: abs(s[0]) - 1e3; ev.terminal = True
    sol = solve_ivp(lambda t, s: [f(s[0], wi)], (0, T), [0.0], events=ev, method="LSODA",
                    t_eval=np.linspace(0, T, 401), rtol=1e-6, atol=1e-9)
    return sol.t, sol.y[0], (sol.status == 0 and np.all(np.isfinite(sol.y[0])))


gds = np.logspace(-2, np.log10(30), 30)
ss_true = (M.steady_shear("giesekus", P, gds)[:, 0] - P["eta_s"]) * gds   # polymer stress
WIS = [1.0, 3.0, 10.0, 30.0, 100.0]
out = dict(terms=NAMES, amps=AMPS, gds=gds.tolist(), flow_true=ss_true.tolist(), models=[])
for m in models_k:
    fc = flow_curve(m, gds)
    mono = bool(np.all(np.isfinite(fc)) and np.all(np.diff(fc) > 0))
    su = {str(w): startup(m, w) for w in WIS}
    L = 0.5 * n * np.log2(m["rss"] / n) + 0.5 * m["k"] * np.log2(n)
    m.update(dict(L=float(L), flow=fc.tolist(), monotonic=mono,
                  bounded={w: bool(v[2]) for w, v in su.items()},
                  startup={w: [v[0][::10].tolist(), v[1][::10].tolist()] for w, v in su.items()},
                  terms=[NAMES[c] for c in m["cols"]]))
    out["models"].append(m)
    print("k=%2d L=%9.1f rms=%.3e monotonic=%s bounded=%s terms=%s" %
          (m["k"], L, np.sqrt(m["rss"] / n), mono, [m["bounded"][str(w)] for w in WIS], m["terms"]))
for w in WIS:
    t = np.linspace(0, 20, 200)
    tau = M.integrate("giesekus", P, lambda tt: M.shear_L(w), t)
    out.setdefault("startup_true", {})[str(w)] = [t.tolist(), tau[:, 0, 1].tolist()]   # polymer stress
out["lissajous"] = {str(a): [d[1].tolist()[::4], d[0].tolist()[::4]] for a, d in zip(AMPS, data)}
out["stress"] = "polymer (solvent subtracted); certificate_total_stress.json holds the earlier fit to the total stress"
json.dump(out, open("certificate.json", "w"))
