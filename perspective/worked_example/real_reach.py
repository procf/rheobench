"""Stretch reach on real data: the entangled polystyrene solution of Nguyen, Bhattacharjee and Sridhar
(J. Rheol. 59, 821, 2015), digitized (rheobench_v0/data/experimental/nguyen2015_PS_DEP).

1. A discrete Maxwell spectrum is fitted to SAOS (non-negative least squares, 12 modes).
2. Three nonlinear model classes are built on that spectrum, each with one shared nonlinear
   parameter: multimode Giesekus (alpha), multimode exponential PTT (eps), multimode FENE-P (b).
3. Each class is fitted to the steady uniaxial data up to De_max (De = tau_d * edot, tau_d = 18.3 s);
   the stretch reach of the training data is then Wi_s = De_max.
4. Predictions are compared with the remaining uniaxial data and with all planar data.

Steady extensional states are solved directly: the stress is diagonal, so each mode reduces to a
scalar problem (closed form for Giesekus; one-dimensional root for ePTT and FENE-P).
"""
import json, os
import numpy as np
from scipy.optimize import nnls, brentq, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "benchmark", "data", "experimental", "nguyen2015_PS_DEP", "data.json")
d = json.load(open(DATA)); P = d["parameters"]; TAU_D, ETA0 = P["tau_d"], P["eta0"]

# ---------------- Maxwell spectrum from SAOS
w1, G1 = np.array(d["saos"]["omega"]), np.array(d["saos"]["Gp"])
w2, G2 = np.array(d["saos"]["Gpp_omega"]), np.array(d["saos"]["Gpp"])
LAM = np.logspace(-2.5, 2.9, 12)
A = np.vstack([np.column_stack([(w * l) ** 2 / (1 + (w * l) ** 2) for l in LAM]) / G1[:, None] for w in [w1]] +
              [np.column_stack([w * l / (1 + (w * l) ** 2) for l in LAM]) / G2[:, None] for w in [w2]])
GK, _ = nnls(A, np.ones(A.shape[0]))
ETAK = GK * LAM
saos_err = np.sqrt(np.mean((A @ GK - 1) ** 2))


def mode_uniax(model, lam, eta, q, ed, kind="uniaxial", a=1.0, extra=None):
    """Steady extensional viscosity contribution of one mode. kind: uniaxial (rates ed, -ed/2, -ed/2)
    or planar (ed, -ed, 0). Returns (tau_11 - tau_22)/ed."""
    rates = np.array([ed, -ed / 2, -ed / 2]) if kind == "uniaxial" else np.array([ed, -ed, 0.0])
    if model == "giesekus":
        t = []
        for e in rates:
            A_, B_, C_ = q * lam / eta, 1 - 2 * a * lam * e, -2 * eta * e
            t.append((-B_ + np.sqrt(B_ ** 2 - 4 * A_ * C_)) / (2 * A_) if A_ > 0 else -C_ / B_)
        t = np.array(t)
    elif model == "ptt":
        eps = q
        def g(T):  # T = tr tau
            f = np.exp(eps * lam * T / eta); return np.sum(2 * eta * rates / (f - 2 * a * lam * rates)) - T
        # f must exceed 2 lam e_max for a bounded state
        lo = np.log(max(2 * a * lam * rates.max(), 1.0) + 1e-12) * eta / (eps * lam) + 1e-9
        hi = lo + 1.0
        while g(hi) > 0: hi = lo + 2 * (hi - lo)
        T = brentq(g, lo, hi) if g(lo) > 0 else lo
        f = np.exp(eps * lam * T / eta); t = 2 * eta * rates / (f - 2 * a * lam * rates)
    elif model == "fenep":
        b = q
        def g(trA):
            f = (b - 3) / (b - trA); return np.sum(1 / (f - 2 * lam * rates)) - trA
        fmin = max(2 * lam * rates.max(), 0.0)
        lo = max(b - (b - 3) / (fmin + 1e-12), 0.0) + 1e-12 if fmin > 1 else 1e-12
        lo = max(lo, 3 - 1e-9) if fmin <= 1 else lo
        hi = b - 1e-12
        T = brentq(g, max(lo, 1e-9), hi); f = (b - 3) / (b - T)
        Aii = 1 / (f - 2 * lam * rates); t = (eta / lam) * (f * Aii - 1)
    elif model == "rolie":
        tR, Lm = extra; beta, delta = 1.0, -0.5; tRk = min(tR, lam); G = eta / lam
        ks = lambda l: (3 - l**2 / Lm**2) * (1 - 1 / Lm**2) / ((1 - l**2 / Lm**2) * (3 - 1 / Lm**2))
        def cdiag(l):
            k = 2 * ks(l) * (1 - 1 / l) / tRk; bl = beta * l ** (2 * delta)
            return (-1 / lam - k * bl) / (2 * rates - 1 / lam - k * (1 + bl))
        def g(l):
            k = 2 * ks(l) * (1 - 1 / l) / tRk; bl = beta * l ** (2 * delta)
            den = 1 / lam + k * (1 + bl) - 2 * rates
            if np.any(den <= 0): return np.nan
            return np.sum((1 / lam + k * bl) / den) - 3 * l ** 2
        ls = np.concatenate([[1.0], 1 + (Lm - 1) * (np.logspace(-10, 0, 80) * (1 - 1e-9))])
        gs = np.array([g(l) for l in ls])
        idx = [i for i in range(len(ls) - 1) if np.isfinite(gs[i]) and np.isfinite(gs[i + 1]) and gs[i] * gs[i + 1] < 0]
        if not idx: raise ValueError("no steady state")
        l = brentq(g, ls[idx[0]], ls[idx[0] + 1])
        c = cdiag(l)
        t = G * ks(max(l, 1.0)) * (c - 1)
    return (t[0] - t[1]) / ed


def eta_ext(model, q, De, kind, a=1.0, extra=None):
    ed = De / TAU_D
    try:
        return _eta_ext(model, q, ed, kind, a, extra)
    except Exception:
        return np.nan


def _eta_ext(model, q, ed, kind, a, extra):
    return sum(mode_uniax(model, l, e, q, ed, kind, a, extra) for l, e in zip(LAM, ETAK) if e > 1e-9 * ETAK.max())


De_u = np.array(d["steady_uniaxial"]["De"]); R_u = np.array(d["steady_uniaxial"]["etaE_over_eta0"])
De_p = np.array(d["steady_planar"]["De"]); R_p = np.array(d["steady_planar"]["etaP_over_eta0"])
ETA0_FIT = ETAK.sum()
# classes: name -> (solver, parameter names, initial guesses (log space), unpack)
from scipy.optimize import minimize
CLASSES = {
    "Giesekus+slip": ("giesekus", [-1.0, 2.0]),
    "ePTT+slip": ("ptt", [np.log(0.2), 2.0]),
    "FENE-P": ("fenep", [np.log(50.0)]),
    "Rolie-Poly": ("rolie", [np.log(0.2), np.log(20.0)]),
}


def unpack(cls, x):
    if cls == "FENE-P": return dict(q=3.0 + np.exp(x[0]))
    if cls == "Rolie-Poly": return dict(q=None, extra=(np.exp(x[0]), 1.0 + np.exp(x[1])))
    q = 0.5 / (1 + np.exp(-x[0])) if cls.startswith('Giesekus') else np.exp(x[0])     # alpha in (0, 0.5)
    return dict(q=q, a=0.3 + 0.7 / (1 + np.exp(-x[1])))     # slip a in (0.3, 1)


def predict(cls, x, De, kind):
    m = CLASSES[cls][0]; kw = unpack(cls, x)
    return np.array([eta_ext(m, kw.get("q"), D_, kind, kw.get("a", 1.0), kw.get("extra")) for D_ in De]) / ETA0_FIT


def fit(cls, De_max):
    sel = De_u <= De_max
    def loss(x):
        try:
            p = predict(cls, x, De_u[sel], "uniaxial")
            if not np.all(np.isfinite(p)) or np.any(p <= 0): return 1e3
            return np.mean((np.log(p) - np.log(R_u[sel])) ** 2)
        except Exception:
            return 1e3
    best = None
    for k in range(2):
        x0 = np.array(CLASSES[cls][1]) + (0 if k == 0 else np.random.default_rng(k).normal(0, 1.0, len(CLASSES[cls][1])))
        r = minimize(loss, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=150))
        if best is None or r.fun < best.fun: best = r
    return best.x.tolist(), float(np.sqrt(best.fun))


if __name__ == "__main__":
    print("spectrum: %d nonzero modes, rms SAOS log-misfit %.3f, eta0 from spectrum %.0f Pa s (paper: %.0f)"
          % ((ETAK > 0).sum(), saos_err, ETA0_FIT, ETA0))
    out = dict(spectrum=dict(lam=LAM.tolist(), G=GK.tolist()), eta0_fit=ETA0_FIT, runs=[])
    De_grid = np.logspace(-1, np.log10(150), 40)
    for De_max in [1.0, 5.0, 20.0, 50.0]:
        for cls in CLASSES:
            q, mis = fit(cls, De_max)
            q = np.array(q)
            pu = predict(cls, q, De_u, "uniaxial"); pp = predict(cls, q, De_p, "planar")
            beyond = De_u > De_max
            eu = np.exp(np.max(np.abs(np.log(pu[beyond] / R_u[beyond])))) if beyond.any() else np.nan
            ep = np.exp(np.max(np.abs(np.log(pp / R_p))))
            out["runs"].append(dict(De_max=De_max, cls=cls, q=q.tolist(), params={k: (v if not isinstance(v, tuple) else list(v)) for k, v in unpack(cls, q).items()}, misfit=mis, worst_uniax_beyond=float(eu), worst_planar=float(ep),
                                    curve_u=predict(cls, q, De_grid, "uniaxial").tolist(), curve_p=predict(cls, q, De_grid, "planar").tolist()))
            print("train De<=%4g  %-14s params %s  misfit %.3f  worst factor beyond reach (uniaxial) %.2f  planar %.2f"
                  % (De_max, cls, {k: (np.round(v, 3) if v is not None else None) for k, v in unpack(cls, q).items()}, mis, eu, ep), flush=True)
    out["De_grid"] = De_grid.tolist()
    json.dump(out, open(os.path.join(HERE, "real_reach.json"), "w"))
