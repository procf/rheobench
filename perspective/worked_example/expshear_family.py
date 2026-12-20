"""Does exponential shear tell model forms apart? Same procedure as family.py of the Perspective (T1-T5):
fit each candidate class to SAOS + eta + N1 (0.01 <= Wi <= 100) plus exponential-shear transients, accept
if the rms log misfit <= 0.15, and record the error in steady uniaxial and planar extension.

Exponential shear: gamma = 2 sinh(a t) (arXiv:2611.10780, Eq. 1a), run to lam*gdot = 1000 or a t = 7.
Observables: total shear stress sigma12(t) and N1(t) at 20 log-spaced times from a t = 0.05 to the end.
  E1: lam*a = 0.1 and 0.3 (the range of the PIB experiment)
  E2: lam*a = 0.1, 0.3, and 1
"""
import sys, os, json, itertools, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M
import family as Fm

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"E1 + exponential shear (lam*a = 0.1, 0.3)": [0.1, 0.3],
        "E2 + exponential shear (lam*a = 0.1, 0.3, 1)": [0.1, 0.3, 1.0],
        "E3 + exponential shear (lam*a = 3, 10)": [3.0, 10.0],
        "S3 control: steady shear to Wi = 1000": "steady1000"}
WI_SS3 = np.logspace(-2, 3, 20)


def expshear(model, p, a, wi_max=1000.0, at_max=7.0):
    t_end = min(at_max / a, np.arccosh(wi_max / (2 * a * M.LAM_REF)) / a)
    t = np.logspace(np.log10(0.05 / a), np.log10(t_end), 20)
    tau = M.integrate(model, p, lambda s: M.shear_L(2 * a * np.cosh(a * s)), t)
    gd = 2 * a * np.cosh(a * t)
    return np.concatenate([tau[:, 0, 1] + p["eta_s"] * gd, tau[:, 0, 0] - tau[:, 1, 1]])


def data(model, p, name):
    if SETS[name] == "steady1000":
        r = M.steady_shear(model, p, WI_SS3)
        return np.concatenate([np.log(np.abs(np.ravel(M.saos(p, Fm.WL))) + 1e-300), np.log(np.abs(np.ravel(r[:, :2])) + 1e-300)])
    v, _ = Fm.data(model, p, ["saos", "ss"])
    ex = np.concatenate([expshear(model, p, a) for a in SETS[name]])
    return np.concatenate([v, np.log(np.abs(ex) + 1e-300)])


def job(args):
    ref, name, cand = args
    rm, rp = Fm.REFS[ref]
    y = data(rm, rp, name)
    def res(q):
        s, p = Fm.unpack(cand, q)
        try:
            r = data(s, p, name) - y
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
    s, p = Fm.unpack(cand, best.x)
    tu, tp = Fm.targets(rm, rp); cu, cp = Fm.targets(s, p)
    return dict(ref=ref, train=name, cand=cand, params={k: float(v) for k, v in p.items()},
                misfit=float(np.sqrt(np.mean(best.fun ** 2))), err_uni=(cu - tu).tolist(), err_pl=(cp - tp).tolist())


if __name__ == "__main__":
    only = sys.argv[1:]  # optional: names of sets to run
    jobs = [(r, t, c) for r, t, c in itertools.product(Fm.REFS, SETS, Fm.CANDS)
            if Fm.CANDS[c][3] != Fm.REF_FAMILY[r] and (not only or t[:2] in only)]
    outfile = os.path.join(HERE, "expshear_family%s.json" % ("_" + "_".join(only) if only else ""))
    pool = Pool(8)
    hs = [(a, pool.apply_async(job, (a,))) for a in jobs]
    out, t0 = [], time.time()
    for a, h in hs:
        try:
            out.append(h.get(timeout=3600)); print("done %d/%d %s %.0fs" % (len(out), len(jobs), a, time.time() - t0), flush=True)
        except Exception as ex:
            print("SKIPPED", a, repr(ex)[:100], flush=True)
        json.dump(out, open(outfile, "w"), indent=1)   # save as we go
    pool.terminate()
