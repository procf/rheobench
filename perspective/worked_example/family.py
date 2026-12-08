"""Structural gain over a family of single-mode constitutive models.

For each reference fluid and each training set, fit every candidate model class (other than the
reference's own class) to noise-free synthetic training data, then measure the error of each
acceptable fit in target flows (steady uniaxial and planar extension up to lam*edot = 100).
Structural gain G = (worst target error among acceptable fits) / max(training misfit, 0.05).
"""
import json, itertools
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
from scipy.stats import qmc
import models as M

WL = np.logspace(-2, 2, 15)
WI_SS = np.logspace(-2, 2, 15)
WI_SU = np.array([1.0, 10.0, 30.0]); TS = np.logspace(-1, 1, 8)
WI_EX = np.array([0.3, 1.0, 3.0])
_s = qmc.Sobol(2, scramble=True, seed=1).random(32)[:20]
XI_FC = -0.5 + 1.5 * _s[:, 0]; WI_FC = 10 ** (-1 + np.log10(300) * _s[:, 1])
WE_T = np.array([1.0, 3.0, 10.0, 30.0, 100.0])
ANG = np.deg2rad(2.0)

REFS = {
    "Giesekus": ("giesekus", dict(lam=1.0, eta_p=0.9, eta_s=0.1, alpha=0.3)),
    "FENE-P": ("fenep", dict(lam=1.0, eta_p=0.9, eta_s=0.1, b=50.0)),
    "ePTT": ("ptt", dict(lam=1.0, eta_p=0.9, eta_s=0.1, eps=0.1)),
}
# candidate classes: name -> (solver, nonlinear parameter names, starting values for them, family tag)
CANDS = {
    "Giesekus": ("giesekus", ["alpha"], [[0.05], [0.2], [0.5]], "giesekus"),
    "ePTT": ("ptt", ["eps"], [[0.03], [0.15], [0.5]], "ptt"),
    "lPTT": ("lptt", ["eps"], [[0.03], [0.15], [0.5]], "ptt"),
    "FENE-P": ("fenep", ["b"], [[10.0], [50.0], [300.0]], "fenep"),
    "Giesekus+slip": ("giesekus", ["alpha", "slip"], [[0.2, 0.9], [0.5, 0.8]], "giesekus"),
    "ePTT+slip": ("ptt", ["eps", "slip"], [[0.15, 0.9], [0.05, 0.8]], "ptt"),
}
REF_FAMILY = {"Giesekus": "giesekus", "FENE-P": "fenep", "ePTT": "ptt"}
TRAIN = {
    "T1 rheometer (SAOS + eta + N1)": ["saos", "ss"],
    "T2 + start-up shear": ["saos", "ss", "su"],
    "T3 + N2": ["saos", "ss", "n2"],
    "T4 + uniaxial start-up (lam*edot <= 3)": ["saos", "ss", "ext"],
    "T5 + flow cell (planar mixed flows)": ["saos", "ss", "fc"],
}


def data(model, p, which):
    v, w = [], []
    def mag(x):
        v.append(np.log(np.abs(np.ravel(x)) + 1e-300)); w.append(np.ones(np.size(x)))
    if "saos" in which: mag(M.saos(p, WL))
    if "ss" in which or "n2" in which:
        r = M.steady_shear(model, p, WI_SS)
        if "ss" in which: mag(r[:, :2])
        if "n2" in which:
            # N2 = 0 for FENE-P and PTT without slip; compare N2/N1 on a linear scale instead
            v.append(r[:, 2] / r[:, 1] / 0.05); w.append(np.zeros(WI_SS.size))
    if "su" in which: mag(M.startup_shear(model, p, WI_SU, TS))
    if "ext" in which: mag(M.startup_uniax(model, p, WI_EX, TS))
    if "fc" in which:
        r = M.mixed_flow(model, p, XI_FC, WI_FC)
        mag(r[:, 0]); v.append(r[:, 1] * (0.05 / ANG)); w.append(np.zeros(len(XI_FC)))
    return np.concatenate(v), np.concatenate(w)


def unpack(cand, q):
    solver, names, _, _ = CANDS[cand]
    p = dict(lam=np.exp(q[0]), eta_p=np.exp(q[1]), eta_s=np.exp(q[2]))
    for k, n in enumerate(names):
        x = q[3 + k]
        if n == "slip":
            p[n] = 1.0 / (1.0 + np.exp(-x))
        elif n == "b":
            p[n] = 3.0 + np.exp(x)
        else:
            p[n] = np.exp(x)
    return solver, p


def pack(cand, p0, nl):
    _, names, _, _ = CANDS[cand]
    q = [np.log(p0["lam"]), np.log(p0["eta_p"]), np.log(p0["eta_s"])]
    for n, val in zip(names, nl):
        q.append(np.log(val / (1 - val)) if n == "slip" else (np.log(val - 3.0) if n == "b" else np.log(val)))
    return np.array(q)


def targets(model, p):
    return np.log(M.steady_uniax(model, p, WE_T)), np.log(M.steady_planar(model, p, WE_T))


def job(args):
    ref, train, cand = args
    rm, rp = REFS[ref]
    y, _ = data(rm, rp, TRAIN[train])
    def res(q):
        s, p = unpack(cand, q)
        try:
            return data(s, p, TRAIN[train])[0] - y
        except Exception:
            return np.full(y.size, 10.0)
    best = None
    for nl in CANDS[cand][2]:
        try:
            r = least_squares(res, pack(cand, rp, nl), max_nfev=300, xtol=1e-10, ftol=1e-10)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    s, p = unpack(cand, best.x)
    misfit = float(np.sqrt(np.mean(best.fun ** 2)))
    tu, tp = targets(rm, rp); cu, cp = targets(s, p)
    return dict(ref=ref, train=train, cand=cand, params={k: float(v) for k, v in p.items()},
                misfit=misfit, err_uni=(cu - tu).tolist(), err_pl=(cp - tp).tolist())


if __name__ == "__main__":
    jobs = [(r, t, c) for r, t, c in itertools.product(REFS, TRAIN, CANDS)
            if CANDS[c][3] != REF_FAMILY[r]]
    import sys, time
    pool = Pool(8, maxtasksperchild=4)
    handles = [(a, pool.apply_async(job, (a,))) for a in jobs]
    out, skipped, t0 = [], [], time.time()
    for a, h in handles:
        try:
            out.append(h.get(timeout=max(30, 240 - (time.time() - t0) % 1)))
            print("done %d/%d %s" % (len(out), len(jobs), a), flush=True)
        except Exception as ex:
            skipped.append([*a, repr(ex)[:80]]); print("SKIPPED", a, repr(ex)[:80], flush=True)
    pool.terminate()
    json.dump(skipped, open("family_skipped.json", "w"), indent=1)
    json.dump(out, open("family_results.json", "w"), indent=1)
    DMAX = 0.15
    print("acceptable fit: rms log misfit <= %.2f\n" % DMAX)
    for r in REFS:
        print("=== reference:", r)
        for t in TRAIN:
            rows = [o for o in out if o["ref"] == r and o["train"] == t]
            acc = [o for o in rows if o["misfit"] <= DMAX]
            if acc:
                worst = max(acc, key=lambda o: max(np.abs(o["err_uni"] + o["err_pl"])))
                d = max(np.abs(worst["err_uni"] + worst["err_pl"]))
                G = d / max(worst["misfit"], 0.05)
                print("  %-42s acceptable %d/%d  worst %-14s misfit %.3f  max|ln err| %.2f (x%.1f)  G = %.1f"
                      % (t, len(acc), len(rows), worst["cand"], worst["misfit"], d, np.exp(d), G))
            else:
                print("  %-42s no acceptable fit (best misfit %.3f)" % (t, min(o["misfit"] for o in rows)))
            for o in rows:
                print("      %-14s misfit %.3f  uni err at 10,100: %+.2f %+.2f" %
                      (o["cand"], o["misfit"], o["err_uni"][2], o["err_uni"][4]))
