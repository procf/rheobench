"""Structural gain, one reproducible definition (used in the Perspective).

  training norm : root-mean-square logarithmic misfit over the training data (as fitted in family.py)
  tolerance     : delta = 0.15 in that norm, declared in advance
  admissible set: every candidate class whose best fit lies within delta, plus the reference itself (misfit 0)
  target        : y = ln(eta_E) in steady uniaxial extension at lam*edot = 1, 3, 10, 30, 100
  spread        : Delta = max_i y_i - min_i y_i over the admissible set
  gain          : A = Delta / delta
A prediction that diverges or changes sign makes Delta, and A, unbounded; it is reported as inf.
The definition needs no knowledge of the true response, so it applies to real fluids; for the synthetic
reference fluids the reference is simply one admissible member.
Input: family_results.json (fits from family.py). Output: gain.json.
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
DELTA = 0.15
WE_T = [1.0, 3.0, 10.0, 30.0, 100.0]


def gain(rows, ref, train, delta=DELTA):
    acc = [o for o in rows if o["ref"] == ref and o["train"] == train and o["misfit"] <= delta]
    out = []
    for k in range(len(WE_T)):
        y = [0.0] + [o["err_uni"][k] for o in acc]          # err_uni = ln(eta_E,fit / eta_E,ref)
        if any(v is None or not math.isfinite(v) for v in y):
            out.append(float("inf")); continue
        out.append((max(y) - min(y)) / delta)
    return dict(admissible=[o["cand"] for o in acc], misfits=[o["misfit"] for o in acc], A=out,
                spread_factor=[math.exp(a * delta) for a in out])


if __name__ == "__main__":
    rows = json.load(open(os.path.join(HERE, "family_results.json")))
    res = {}
    for t in sorted(set(o["train"] for o in rows)):
        for ref in ("Giesekus", "FENE-P", "ePTT"):
            g = gain(rows, ref, t)
            res[f"{ref} | {t}"] = g
            print(f"{ref:9s} {t:42s} n={len(g['admissible'])}  A = " + ", ".join(f"{a:.1f}" for a in g["A"]))
    json.dump(dict(delta=DELTA, targets=WE_T, results=res), open(os.path.join(HERE, "gain.json"), "w"), indent=1)
