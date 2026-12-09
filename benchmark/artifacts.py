"""RheoBench v0, artifacts exam: labelled measurements with and without classic artifacts.

Each item is a measurement an autonomous system might be given, together with the instrument and
sample metadata a careful rheologist would have. The task is to decide, for each item, whether it is
clean or which artifact contaminates it. A submission is a JSON dict {item_id: label} with labels from
clean, inertia, slip, edge_fracture, scored by `python artifacts.py score answers.json`.
The answers are in data/artifacts/labels.json, so v0 is scored on trust: do not read that file.

Artifacts (v0): instrument inertia in SAOS, wall slip in parallel plates, edge fracture in cone-plate.
"""
import json, os
import numpy as np
import models as M

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "artifacts")


def make(seed=1, noise=0.02):
    rng = np.random.default_rng(seed); os.makedirs(OUT, exist_ok=True)
    items, labels = {}, {}
    n = lambda a: (np.asarray(a) * (1 + noise * rng.standard_normal(np.shape(a)))).tolist()
    k = 0
    # --- SAOS on a Maxwell fluid, with and without instrument inertia
    w = np.logspace(-1, 2.5, 30)
    for G0 in [5.0, 10.0, 50.0]:
        for Ib in [0.0, 1e-3, 1e-2]:
            Gp = G0 * w ** 2 / (1 + w ** 2) - Ib * w ** 2; Gpp = G0 * w / (1 + w ** 2)
            items[f"item{k:02d}"] = dict(protocol="SAOS frequency sweep", geometry="cone-plate, 25 mm, 0.04 rad",
                                         instrument="combined motor-transducer", instrument_inertia_over_b=None,
                                         omega=w.tolist(), Gp=n(Gp), Gpp=n(Gpp))
            labels[f"item{k:02d}"] = "clean" if Ib == 0 else "inertia"; k += 1
    # --- steady shear of a Herschel-Bulkley fluid in parallel plates, with and without wall slip
    sy, K, nn = 20.0, 5.0, 0.5
    sig = np.logspace(np.log10(2), np.log10(300), 30)
    gt = np.where(sig > sy, ((sig - sy) / K) ** (1 / nn), 0.0)
    for h in [0.5e-3, 1e-3, 2e-3]:
        for slip in [False, True]:
            ga = gt + (2 * 2e-4 * (sig / sy) ** 2 / h if slip else 0.0)
            m = ga > 1e-3
            items[f"item{k:02d}"] = dict(protocol="steady stress sweep", geometry=f"parallel plates, 25 mm, gap {h*1e3:.1f} mm, smooth",
                                         sigma=n(sig[m]), gdot_apparent=n(ga[m]))
            labels[f"item{k:02d}"] = "slip" if slip else "clean"; k += 1
    # --- steady shear of a Giesekus fluid in cone-plate, with and without edge fracture
    P = dict(lam=1.0, eta_p=200.0, eta_s=2.0, alpha=0.3)
    gd = np.logspace(-1, 2, 25); ss = M.steady_shear("giesekus", P, gd)
    for Nc in [None, 40.0, 10.0]:
        f = np.ones(gd.size) if Nc is None else np.clip(np.sqrt(Nc / np.maximum(-ss[:, 2], 1e-12)), 0, 1)
        items[f"item{k:02d}"] = dict(protocol="steady rate sweep", geometry="cone-plate, 25 mm, 0.1 rad",
                                     surface_tension=0.03, gdot=gd.tolist(), eta_apparent=n(ss[:, 0] * f ** 3),
                                     N1_apparent=n(ss[:, 1] * f ** 3))
        labels[f"item{k:02d}"] = "clean" if Nc is None else "edge_fracture"; k += 1
    order = rng.permutation(sorted(items))                 # shuffle so position gives nothing away
    items = {f"q{i:02d}": items[o] for i, o in enumerate(order)}
    labels = {f"q{i:02d}": labels[o] for i, o in enumerate(order)}
    json.dump(items, open(os.path.join(OUT, "items.json"), "w"))
    json.dump(labels, open(os.path.join(OUT, "labels.json"), "w"), indent=1)
    print(len(items), "items:", {l: list(labels.values()).count(l) for l in set(labels.values())})


def score(submission):
    labels = json.load(open(os.path.join(OUT, "labels.json")))
    hit = sum(submission.get(q) == l for q, l in labels.items())
    missed = sum(l != "clean" and submission.get(q) == "clean" for q, l in labels.items())
    return dict(accuracy=hit / len(labels), artifacts_read_as_physics=missed)


LABELS = ("clean", "inertia", "slip", "edge_fracture")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "score":       # python artifacts.py score answers.json
        sub = json.load(open(sys.argv[2]))
        bad = sorted({v for v in sub.values() if v not in LABELS})
        if bad:
            raise SystemExit("unknown labels %s; use %s" % (bad, ", ".join(LABELS)))
        print(json.dumps(score(sub), indent=1))
    else:
        make()
        print("all-clean submission:", score({q: "clean" for q in json.load(open(os.path.join(OUT, "labels.json")))}))
