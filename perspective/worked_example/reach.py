"""Stretch reach: does the largest stretch rate a training protocol imposes on the microstructure
set how far a fitted model can be trusted in extension?

Stretch Weissenberg number of a protocol, Wi_s = lam * max over the protocol of the stretch rate of
the polymer stress tensor in its own principal frame:
  steady shear at gdot:   edot_p = (gdot/2) sin 2 chi_p   (chi_p: orientation of the polymer stress)
  uniaxial extension:     edot_p = edot
For each reference fluid and each training set, fit every other model family (as in family.py),
then record the worst error of acceptable fits in steady uniaxial extension at target rates Wi_t.
If the idea holds, the worst error collapses on Wi_t / Wi_s across training sets.
"""
import json, itertools
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
import models as M
from family import REFS, CANDS, REF_FAMILY, unpack, pack

WL = np.logspace(-2, 2, 15)
TS = np.logspace(-1, 1, 8)
WT = np.logspace(0, 2.5, 8)                  # target uniaxial rates lam*edot
TRAIN = {f"shear to {g:g}": dict(gmax=g, emax=None) for g in [1, 10, 100, 1000]}
TRAIN.update({f"shear to 100 + uniaxial to {e:g}": dict(gmax=100, emax=e) for e in [1, 3, 10, 30]})


def data(model, p, spec):
    v = [np.log(np.abs(M.saos(p, WL)).ravel())]
    g = np.logspace(-2, np.log10(spec["gmax"]), 15)
    r = M.steady_shear(model, p, g); v.append(np.log(np.abs(r[:, :2]).ravel()))
    if spec["emax"]:
        e = np.logspace(np.log10(spec["emax"]) - 1, np.log10(spec["emax"]), 3)
        v.append(np.log(np.abs(M.startup_uniax(model, p, e, TS)).ravel()))
    return np.concatenate(v)


def stretch_reach(model, p, spec):
    best = 0.0
    for g in np.logspace(-2, np.log10(spec["gmax"]), 15):
        tau = M.integrate(model, p, lambda t: M.shear_L(g), np.array([max(40 * p["lam"], 40 / g)]))[-1]
        chi = 0.5 * np.arctan2(2 * tau[0, 1], tau[0, 0] - tau[1, 1])
        best = max(best, p["lam"] * 0.5 * g * np.sin(2 * chi))
    if spec["emax"]:
        best = max(best, p["lam"] * spec["emax"])
    return best


def job(args):
    ref, tname, cand = args
    rm, rp = REFS[ref]; spec = TRAIN[tname]
    y = data(rm, rp, spec)
    def res(q):
        s, p = unpack(cand, q)
        try:
            return data(s, p, spec) - y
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
    err = np.log(M.steady_uniax(s, p, WT) / M.steady_uniax(rm, rp, WT))
    return dict(ref=ref, train=tname, cand=cand, misfit=float(np.sqrt(np.mean(best.fun ** 2))), err=err.tolist(),
                params={k: float(v) for k, v in p.items()})


if __name__ == "__main__":
    import sys, time
    # skip the reference's own class, and lPTT for the FENE-P reference (identical to FENE-P in steady flow, eps = 1/b)
    jobs = [(r, t, c) for r, t, c in itertools.product(REFS, TRAIN, CANDS) if CANDS[c][3] != REF_FAMILY[r]
            and not (r == "FENE-P" and c == "lPTT")]
    pool = Pool(8, maxtasksperchild=4)
    hs = [(a, pool.apply_async(job, (a,))) for a in jobs]
    out = []
    for a, h in hs:
        try:
            out.append(h.get(timeout=300))
        except Exception as ex:
            print("skipped", a, repr(ex)[:60], flush=True)
    pool.terminate()
    reach = {r: {t: stretch_reach(*REFS[r], TRAIN[t]) for t in TRAIN} for r in REFS}
    json.dump(dict(fits=out, reach=reach, targets=WT.tolist()), open("reach.json", "w"), indent=1)
    for r in REFS:
        for t in TRAIN:
            acc = [o for o in out if o["ref"] == r and o["train"] == t and o["misfit"] <= 0.15]
            w = np.max([np.abs(o["err"]) for o in acc], axis=0) if acc else np.full(WT.size, np.nan)
            print("%-9s %-32s Wi_s=%5.2f  worst factor at Wi_t=%s" % (r, t, reach[r][t], np.round(np.exp(w), 2)), flush=True)
