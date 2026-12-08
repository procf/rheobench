"""Structural-gain map: worst-case disagreement, among models that fit the same rheometer data
(SAOS + eta + N1, misfit <= 0.15), in steady homogeneous extensional flows of every invariant type.

D = edot diag(1, b, -1-b), b in [-1/2, 1]; invariant flow type s* = 3 sqrt(6) det D / (tr D^2)^(3/2)
runs from +1 (uniaxial, b = -1/2) through 0 (planar, b = 0) to -1 (equibiaxial, b = 1).
Wi = lam * (largest principal stretch rate). Disagreement = |ln(Delta sigma_fit / Delta sigma_ref)|,
Delta sigma = largest minus smallest principal stress.
"""
import json
import numpy as np
from multiprocessing import Pool
import models as M
from family import REFS, CANDS, REF_FAMILY

fits = json.load(open("family_results.json"))
T1 = "T1 rheometer (SAOS + eta + N1)"
# lPTT and FENE-P are identical in steady flows; treat them as one family for a FENE-P reference
STEADY_SAME = {("FENE-P", "lPTT")}


def acceptable(ref):
    return [o for o in fits if o["ref"] == ref and o["train"] == T1 and o["misfit"] <= 0.15
            and (ref, o["cand"]) not in STEADY_SAME]


def s_star(b):
    d = np.array([1.0, b, -1 - b]); return 3 * np.sqrt(6) * np.prod(d) / np.sum(d ** 2) ** 1.5


def dsig(model, p, b, wi):
    ed = wi / 1.0
    L = np.diag([ed, b * ed, (-1 - b) * ed])
    T = 60 * max(p["lam"], 1.0)
    tau = M.integrate(model, p, lambda t: L, np.array([T]))[-1] + p["eta_s"] * (L + L.T)
    ev = np.linalg.eigvalsh(tau); return ev[-1] - ev[0]


BS = np.concatenate([np.linspace(-0.5, 0.0, 9), np.linspace(0.0, 1.0, 9)[1:]])
WIS = np.logspace(-1, 2, 16)


def point(args):
    ref, b, wi = args
    rm, rp = REFS[ref]
    try:
        r0 = dsig(rm, rp, b, wi)
        worst = 0.0
        for o in acceptable(ref):
            solver = CANDS[o["cand"]][0]
            worst = max(worst, abs(np.log(dsig(solver, o["params"], b, wi) / r0)))
        return ref, b, wi, worst
    except Exception:
        return ref, b, wi, np.nan


if __name__ == "__main__":
    jobs = [(r, b, w) for r in REFS for b in BS for w in WIS]
    with Pool(8) as pool:
        res = pool.map(point, jobs, chunksize=4)
    out = dict(bs=BS.tolist(), s=[s_star(b) for b in BS], wis=WIS.tolist(),
               grid={r: [[next(x[3] for x in res if x[0] == r and x[1] == b and x[2] == w) for b in BS] for w in WIS] for r in REFS})
    json.dump(out, open("gainmap.json", "w"))
    for r in REFS:
        g = np.array(out["grid"][r]); print(r, "max factor %.1f" % np.exp(np.nanmax(g)))
