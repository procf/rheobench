"""Robustness of the reach-ratio trend of Fig. 4b (from reach.json, no new fits).
Reports the power-law exponent of worst-case error against R = Wi_t/Wi_s for R > 1,
(i) for several acceptance cutoffs on the training misfit, (ii) per reference fluid,
(iii) for shear-only versus with-uniaxial training sets, and compares R with the
nominal target rate Wi_t as a predictor (Spearman rank correlation with the error)."""
import json, os
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "reach.json"))); WT = np.array(d["targets"])


def points(cut, refs=("Giesekus", "FENE-P", "ePTT"), which="all"):
    X, W, Y = [], [], []
    for ref in refs:
        for t, R in d["reach"][ref].items():
            ext = "uniaxial" in t
            if (which == "shear" and ext) or (which == "uniaxial" and not ext): continue
            acc = [o for o in d["fits"] if o["ref"] == ref and o["train"] == t and o["misfit"] <= cut]
            if not acc: continue
            w = np.exp(np.nanmax([np.abs(o["err"]) for o in acc], axis=0))
            X += list(WT / R); W += list(WT); Y += list(w)
    X, W, Y = map(np.array, (X, W, Y)); ok = np.isfinite(Y)
    return X[ok], W[ok], Y[ok]


def slope(X, Y):
    m = X > 1
    return np.polyfit(np.log(X[m]), np.log(Y[m]), 1)[0] if m.sum() > 3 else float("nan")


out = {}
for cut in (0.10, 0.15, 0.20, 0.30):
    X, W, Y = points(cut)
    out[f"cutoff {cut}"] = dict(n=int(X.size), exponent=float(slope(X, Y)),
                                spearman_R=float(spearmanr(np.log(X), np.log(Y))[0]),
                                spearman_Wit=float(spearmanr(np.log(W), np.log(Y))[0]),
                                median_within=float(np.median(Y[X < 1])) if (X < 1).any() else None)
for ref in ("Giesekus", "FENE-P", "ePTT"):
    X, W, Y = points(0.15, refs=(ref,)); out[ref] = dict(n=int(X.size), exponent=float(slope(X, Y)))
for which in ("shear", "uniaxial"):
    X, W, Y = points(0.15, which=which); out[which] = dict(n=int(X.size), exponent=float(slope(X, Y)),
                                                            spearman_R=float(spearmanr(np.log(X), np.log(Y))[0]),
                                                            spearman_Wit=float(spearmanr(np.log(W), np.log(Y))[0]))
for k, v in out.items(): print(f"{k:12s}", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
json.dump(out, open(os.path.join(HERE, "reach_sensitivity.json"), "w"), indent=1)
