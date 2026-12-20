"""Superposition training sets against T1 (rheometer), T2 (+start-up) and T3 (+N2), as in Figs. 4 and 6.
Usage: python superposition_compare.py [cutoff] [cons]   (cons: the 0.1 Pa scale of the signed logarithm)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CUT = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "cons" else 0.15
fam = json.load(open(os.path.join(HERE, "family_results.json")))
new = json.load(open(os.path.join(HERE, "superposition_family%s.json" % ("_cons" if "cons" in sys.argv else ""))))
trains = ["T1 rheometer (SAOS + eta + N1)", "T2 + start-up shear", "T3 + N2",
          "P1 + PSP (Wi = 1, 10, 100)", "O1 + OSP (Wi = 1, 10, 100)", "O2 + OSP (Wi = 1, 10)"]
for ref in ["Giesekus", "FENE-P", "ePTT"]:
    print("=== reference:", ref)
    for t in trains:
        rr = [o for o in fam + new if o["ref"] == ref and o["train"] == t]
        acc = [o for o in rr if o["misfit"] <= CUT and not (ref == "FENE-P" and o["cand"] == "lPTT")]
        w = "x%.1f" % np.exp(max(abs(o["err_uni"][4]) for o in acc)) if acc else "none admissible"
        print("  %-34s worst at 100: %-16s survive: %s" % (t, w, ", ".join("%s(%.2f)" % (o["cand"], o["misfit"]) for o in acc)))
        print("  %-34s rejected: %s" % ("", ", ".join("%s(%.2f)" % (o["cand"], o["misfit"]) for o in rr if o["misfit"] > CUT)))
