"""Parallel (PSP) and orthogonal (OSP) superposition: do they tell model forms apart?

Moduli are computed by linearizing each model about steady shear at Wi = lam_ref * gdot:
    state y (polymer stress, or conformation for FENE-P), dy/dt = f(y, L),
    small strain gamma0 exp(i w t) added to the base flow, L -> L0 + i w gamma0 exp(i w t) E,
    E = e1 e2 (PSP, velocity along the flow varying with the gradient) or e3 e2 (OSP, along the vorticity),
    y_hat = (i w I - J)^{-1} B i w,  J = df/dy, B = df/dL : E,
    G* = dsigma_hat_{12} (PSP) or dsigma_hat_{32} (OSP)  +  i w eta_s.
Checks (run with --check): lim_{w->0} G''_perp / w = eta(gdot) and lim G''_par / w = dsigma12/dgdot.

Family test (same procedure as family.py): fit each candidate class to SAOS + eta + N1 (0.01 <= Wi <= 100)
plus the superposition moduli, accept if the rms misfit <= 0.15, record the error in steady extension.
Moduli enter through a signed logarithm, asinh(G / 2s), which equals ln(G/s) for G >> s and stays finite
where the PSP storage modulus changes sign. s = 0.01 Pa (default) or 0.1 Pa (conservative, argument 'cons').
  P1: PSP at Wi = 1, 10, 100     O1: OSP at Wi = 1, 10, 100     O2: OSP at Wi = 1, 10
Frequencies: 8 points, 0.1 <= lam_ref w <= 100.
"""
import sys, os, json, itertools, time
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, fsolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M
import family as Fm

LAST_START = {}
HERE = os.path.dirname(os.path.abspath(__file__))
W = np.logspace(-1, 2, 8)
SETS = {"P1 + PSP (Wi = 1, 10, 100)": ("psp", [1.0, 10.0, 100.0]),
        "O1 + OSP (Wi = 1, 10, 100)": ("osp", [1.0, 10.0, 100.0]),
        "O2 + OSP (Wi = 1, 10)": ("osp", [1.0, 10.0])}
I3 = np.eye(3)


def state_rhs(model, p, L):
    if model == "fenep":
        lam, b = p["lam"], p["b"]
        return lambda y: (L @ y.reshape(3, 3) + y.reshape(3, 3) @ L.T
                          - (M._fenep_f(y.reshape(3, 3), b) * y.reshape(3, 3) - I3) / lam).ravel()
    f = M.rhs_factory(model, p, lambda t: L)
    return lambda y: f(0.0, y)


def stress(model, p, y):
    if model == "fenep":
        A = y.reshape(3, 3)
        return (p["eta_p"] / p["lam"]) * (M._fenep_f(A, p["b"]) * A - I3)
    return y.reshape(3, 3)


def steady_state(model, p, gd):
    L = M.shear_L(gd)
    f = state_rhs(model, p, L)
    y0 = I3.ravel() if model == "fenep" else np.zeros(9)
    T = max(40 * p["lam"], 40 / gd)
    sol = solve_ivp(lambda t, y: f(y), (0, T), y0, method="LSODA", rtol=1e-10, atol=1e-13)
    if not sol.success:
        raise RuntimeError(sol.message)
    y, info, ier, _ = fsolve(f, sol.y[:, -1], full_output=True, xtol=1e-13)
    return (y if ier == 1 else sol.y[:, -1]), L


def jac(fun, y, h=1e-7):
    f0 = fun(y); Jm = np.zeros((f0.size, y.size))
    for k in range(y.size):
        d = h * max(1.0, abs(y[k])); e = np.zeros_like(y); e[k] = d
        Jm[:, k] = (fun(y + e) - fun(y - e)) / (2 * d)
    return Jm


def moduli(model, p, wi, kind, w=W):
    """Complex modulus of the superposed oscillation at Wi = lam_ref gdot, frequencies w (1/s)."""
    gd = wi / M.LAM_REF
    y, L0 = steady_state(model, p, gd)
    E = np.zeros((3, 3)); E[(0, 1) if kind == "psp" else (2, 1)] = 1.0
    Jy = jac(state_rhs(model, p, L0), y)
    h = 1e-6 * max(1.0, gd)
    B = (state_rhs(model, p, L0 + h * E)(y) - state_rhs(model, p, L0 - h * E)(y)) / (2 * h)
    S = jac(lambda z: stress(model, p, z).ravel(), y)
    ij = 1 if kind == "psp" else 7   # sigma_12 or sigma_32 in the raveled tensor
    out = []
    for om in w:
        yh = np.linalg.solve(1j * om * np.eye(9) - Jy, B * 1j * om)
        out.append((S @ yh)[ij] + 1j * om * p["eta_s"])
    return np.array(out)


def check():
    p = dict(lam=1.0, eta_p=0.9, eta_s=0.1, alpha=0.3)
    for model, pp in [("giesekus", p), ("fenep", dict(p, b=50.0)), ("ptt", dict(p, eps=0.1))]:
        for wi in [1.0, 10.0]:
            gd = wi
            w0 = np.array([1e-4])
            Go = moduli(model, pp, wi, "osp", w0)[0].imag / w0[0]
            Gp = moduli(model, pp, wi, "psp", w0)[0].imag / w0[0]
            eta = M.steady_shear(model, pp, [wi])[0, 0]
            h = 1e-4 * gd
            s = lambda g: M.steady_shear(model, pp, [g])[0, 0] * g
            ds = (s(gd + h) - s(gd - h)) / (2 * h)
            print("%-9s Wi=%5.1f  G''osp/w %.6f  eta %.6f   G''psp/w %.6f  dsigma/dgdot %.6f"
                  % (model, wi, Go, eta, Gp, ds))


def slog(G, s):
    return np.concatenate([np.arcsinh(G.real / (2 * s)), np.arcsinh(G.imag / (2 * s))])


def data(model, p, name, s):
    v, _ = Fm.data(model, p, ["saos", "ss"])
    kind, wis = SETS[name]
    return np.concatenate([v] + [slog(moduli(model, p, wi, kind), s) for wi in wis])


def job(args):
    ref, name, cand, s = args
    rm, rp = Fm.REFS[ref]
    y = data(rm, rp, name, s)
    def res(q):
        sv, p = Fm.unpack(cand, q)
        try:
            r = data(sv, p, name, s) - y
            return r if np.all(np.isfinite(r)) else np.full(y.size, 10.0)
        except Exception:
            return np.full(y.size, 10.0)
    best = None
    for nl in Fm.CANDS[cand][2]:
        try:
            r = least_squares(res, Fm.pack(cand, rp, nl), max_nfev=300, xtol=1e-10, ftol=1e-10)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    sv, p = Fm.unpack(cand, best.x)
    tu, tp = Fm.targets(rm, rp); cu, cp = Fm.targets(sv, p)
    return dict(ref=ref, train=name, cand=cand, scale=s, params={k: float(v) for k, v in p.items()},
                misfit=float(np.sqrt(np.mean(best.fun ** 2))), err_uni=(cu - tu).tolist(), err_pl=(cp - tp).tolist())


if __name__ == "__main__":
    if "--check" in sys.argv:
        check(); sys.exit()
    cons = "cons" in sys.argv
    s = 0.1 if cons else 0.01
    jobs = [(r, t, c, s) for r, t, c in itertools.product(Fm.REFS, SETS, Fm.CANDS)
            if Fm.CANDS[c][3] != Fm.REF_FAMILY[r]]
    outfile = os.path.join(HERE, "superposition_family%s.json" % ("_cons" if cons else ""))
    pool = Pool(8)
    hs = [(a, pool.apply_async(job, (a,))) for a in jobs]
    out, t0 = [], time.time()
    pending = list(hs)
    while pending:                  # collect in any order; once only stalled fits remain, give them 600 s, then skip them
        time.sleep(2)
        for a, h in list(pending):
            if h.ready():
                pending.remove((a, h))
                try:
                    out.append(h.get()); print("done %d/%d %s %.0fs" % (len(out), len(jobs), a[:3], time.time() - t0), flush=True)
                except Exception as ex:
                    print("SKIPPED", a[:3], repr(ex)[:100], flush=True)
        if pending and all(not h.ready() for _, h in pending) and len(pending) <= 8:
            LAST_START.setdefault("t", time.time() - t0)
            if time.time() - t0 - LAST_START["t"] > 600:
                for a, _ in pending:
                    print("SKIPPED", a[:3], "no result after 600 s", flush=True)
                pending = []
        json.dump(out, open(outfile, "w"), indent=1)
    pool.terminate()
