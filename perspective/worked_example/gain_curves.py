"""Curves for the structural-gain figure (Fig. 5): the Giesekus reference and the candidate models fitted to
(i) standard rheometer data (T1: SAOS, eta, N1) and (ii) the same data plus fast exponential shear (E3,
lam*alpha = 3 and 10). Fitted parameters are read from family_results.json and expshear_family_E3_S3.json;
this script only evaluates the fitted models in steady shear and steady uniaxial extension."""
import json
import numpy as np
import models as M
from family import REFS, CANDS

WI_S = np.logspace(-2, 2, 25)          # shear rates in the training data
WI_E = np.logspace(-1, np.log10(300), 30)
REF = "Giesekus"


def curves(model, p):
    ss = M.steady_shear(model, p, WI_S)
    eE = []
    for w in WI_E:   # point by point: the stiff FENE-P integrator can fail at isolated rates
        try:
            eE.append(float(M.steady_uniax(model, p, np.array([w]))[0]))
        except RuntimeError:
            eE.append(float("nan"))
    return dict(eta=ss[:, 0].tolist(), N1=ss[:, 1].tolist(), etaE=eE)


def main():
    rm, rp = REFS[REF]
    out = dict(wi_shear=WI_S.tolist(), wi_ext=WI_E.tolist(), ref=curves(rm, rp), sets={})
    for key, fn, train in [("T1", "family_results.json", "T1 rheometer (SAOS + eta + N1)"),
                           ("E3", "expshear_family_E3_S3.json", "E3 + exponential shear (lam*a = 3, 10)")]:
        rows = [o for o in json.load(open(fn)) if o["ref"] == REF and o["train"] == train]
        out["sets"][key] = []
        for o in rows:
            c = curves(CANDS[o["cand"]][0], o["params"])
            out["sets"][key].append(dict(cand=o["cand"], misfit=o["misfit"], params=o["params"], **c))
            print(key, o["cand"], round(o["misfit"], 3), "etaE ratio at 100:",
                  np.round((np.array(c["etaE"]) / np.array(out["ref"]["etaE"]))[[0, 20, 26, 29]], 3), "nan:", int(np.isnan(c["etaE"]).sum()))
    json.dump(out, open("gain_curves.json", "w"), indent=1)


if __name__ == "__main__":
    main()
