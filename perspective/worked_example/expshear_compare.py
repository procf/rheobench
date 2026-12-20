"""Exponential-shear training sets against T1 (rheometer), T2 (+start-up) and T3 (+N2), as in Figs. 4 and 6."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
fam = json.load(open(os.path.join(HERE, "family_results.json")))
new = sum((json.load(open(os.path.join(HERE, f))) for f in sorted(os.listdir(HERE)) if f.startswith("expshear_family") and f.endswith(".json")), [])
import sys
CUT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
trains = ["T1 rheometer (SAOS + eta + N1)", "T2 + start-up shear", "T3 + N2",
          "S3 control: steady shear to Wi = 1000", "E1 + exponential shear (lam*a = 0.1, 0.3)",
          "E2 + exponential shear (lam*a = 0.1, 0.3, 1)", "E3 + exponential shear (lam*a = 3, 10)"]
for ref in ["Giesekus", "FENE-P", "ePTT"]:
    print("=== reference:", ref)
    for t in trains:
        rr = [o for o in fam + new if o["ref"] == ref and o["train"] == t]
        acc = [o for o in rr if o["misfit"] <= CUT and not (ref == "FENE-P" and o["cand"] == "lPTT")]
        w = "x%.1f" % np.exp(max(abs(o["err_uni"][4]) for o in acc)) if acc else "none admissible"
        print("  %-46s worst at 100: %-16s survive: %s" % (t, w, ", ".join("%s(%.2f)" % (o["cand"], o["misfit"]) for o in acc)))
        print("  %-46s rejected: %s" % ("", ", ".join("%s(%.2f)" % (o["cand"], o["misfit"]) for o in rr if o["misfit"] > CUT)))
