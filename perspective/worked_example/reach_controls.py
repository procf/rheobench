"""Controls on the reach-ratio trend of Fig. 4b (from reach.json, no new fits), added in revision.
(1) Spearman correlation of the worst-case error with three candidate coordinates:
    the target rate Wi_t, the nominal ratio Wi_t/Wi_max (Wi_max = the largest applied rate, shear or
    extension, in the training set) and the reach ratio R = Wi_t/Wi_s.
(2) Leave-one-fluid-out prediction: a straight line in log-log fitted to two reference fluids predicts
    the error for the third; reported as the median |ln(predicted/actual)|.
(3) Fixed target: at each target rate, Spearman correlation of the error with Wi_s across training sets.
(4) A hinge fit ln(err) = a + b*max(0, ln(X/X0)) with free breakpoint X0, as a test of a threshold.
(5) Training sets for which every incorrect candidate form is rejected (absent from Fig. 4)."""
import json, os, re
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "reach.json"))); WT = np.array(d["targets"]); CUT = 0.15
REFS = ("Giesekus", "FENE-P", "ePTT")


def wimax(t):
    return max(float(x) for x in re.findall(r"to (\d+)", t))


rows, rejected = [], []
for ref in REFS:
    for t, Ws in d["reach"][ref].items():
        acc = [o for o in d["fits"] if o["ref"] == ref and o["train"] == t and o["misfit"] <= CUT]
        if not acc:
            rejected.append([ref, t]); continue
        err = np.exp(np.nanmax([np.abs(o["err"]) for o in acc], axis=0))
        for wt, e in zip(WT, err):
            if np.isfinite(e):
                rows.append(dict(ref=ref, train=t, uni="uniaxial" in t, Wt=wt, Wmax=wimax(t), Ws=Ws, err=e))
lg = lambda k: np.log(np.array([r[k] for r in rows]))
Y = lg("err"); X = {"Wi_t": lg("Wt"), "Wi_t/Wi_max": lg("Wt") - lg("Wmax"), "Wi_t/Wi_s (R)": lg("Wt") - lg("Ws")}
uni = np.array([r["uni"] for r in rows]); ref = np.array([r["ref"] for r in rows])
out = {"n_points": len(rows), "spearman": {}, "leave_one_fluid_out": {}, "fixed_target": {}, "hinge": {}, "rejected_sets": rejected}
for name, x in X.items():
    out["spearman"][name] = {lab: float(spearmanr(x[m], Y[m])[0]) for lab, m in
                             [("all", np.ones_like(uni)), ("shear only", ~uni), ("with uniaxial", uni)]}
    errs = []
    for held in REFS:
        tr, te = ref != held, ref == held
        b, a = np.polyfit(x[tr], Y[tr], 1)
        errs.append(float(np.median(np.abs(a + b * x[te] - Y[te]))))
    out["leave_one_fluid_out"][name] = dict(zip(REFS, errs))
    best = None
    for x0 in np.linspace(x.min() + 0.3, x.max() - 0.3, 200):
        h = np.maximum(0, x - x0); A = np.column_stack([np.ones_like(h), h])
        c, res, *_ = np.linalg.lstsq(A, Y, rcond=None); r = float(np.sum((A @ c - Y) ** 2))
        if best is None or r < best[0]: best = (r, float(np.exp(x0)), float(c[1]))
    lin = np.polyfit(x, Y, 1); rl = float(np.sum((np.polyval(lin, x) - Y) ** 2))
    out["hinge"][name] = dict(breakpoint=best[1], slope_beyond=best[2], rss_hinge=best[0], rss_line=rl)
for wt in WT:
    m = np.isclose(np.exp(lg("Wt")), wt)
    if m.sum() > 4:
        out["fixed_target"][f"{wt:.3g}"] = dict(n=int(m.sum()), spearman_err_vs_Wi_s=float(spearmanr(-lg("Ws")[m], Y[m])[0]))
json.dump(out, open(os.path.join(HERE, "reach_controls.json"), "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v, indent=None)[:900] if not isinstance(v, int) else v)
