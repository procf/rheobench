"""King-McKinley test for the Oldroyd 8-constant family, the UCM stretch-reach cap, and the UCM/LCM pair.

Oldroyd 8-constant model, extra stress s, rate of deformation D, steady homogeneous flow with gradient L:
  s + l1 s^v + m0 tr(s) D - m1 (D.s + s.D) + n1 (s:D) I = 2 eta0 [D + l2 D^v - 2 m2 D.D + n2 (D:D) I],
  X^v = -(L.X + X.L^T) in steady homogeneous flow (upper-convected derivative).
The model is linear in s for a given L, so each steady state is one linear solve.
Special cases: UCM (only l1), LCM (m1 = -2 l1), Oldroyd-B (l2 = beta l1).
KM reconstruction: eta_[P1] = Ds^2/(gd s12) at edot_eff = gd s12/Ds, against eta_P1 = (s11 - s22)/edot.
"""
import json, os
import numpy as np

IDX = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def steady(p, L):
    l1, m0, m1, n1, l2, m2, n2 = (p.get(k, 0.0) for k in ("l1", "m0", "m1", "n1", "l2", "m2", "n2"))
    eta0 = p.get("eta0", 1.0)
    D = 0.5 * (L + L.T); I = np.eye(3)
    uc = lambda X: -(L @ X + X @ L.T)
    rhs = 2 * eta0 * (D + l2 * uc(D) - 2 * m2 * D @ D + n2 * np.sum(D * D) * I)
    A = np.zeros((6, 6)); b = np.array([rhs[i, j] for i, j in IDX])
    for k, (i, j) in enumerate(IDX):
        E = np.zeros((3, 3)); E[i, j] = E[j, i] = 1.0
        op = E + l1 * uc(E) + m0 * np.trace(E) * D - m1 * (D @ E + E @ D) + n1 * np.sum(E * D) * I
        A[:, k] = [op[a, c] for a, c in IDX]
    v = np.linalg.solve(A, b); S = np.zeros((3, 3))
    for k, (i, j) in enumerate(IDX): S[i, j] = S[j, i] = v[k]
    return S


def shear(p, gd):
    L = np.zeros((3, 3)); L[0, 1] = gd; return steady(p, L)


def planar(p, ed):
    return steady(p, np.diag([ed, -ed, 0.0]))


def uniaxial(p, ed):
    return steady(p, np.diag([ed, -ed / 2, -ed / 2]))


def km(p, gds, newtonian=0.0):
    """Ratio eta_[P1]/eta_P1; `newtonian` subtracts 2*eta_N*D from both flows (solvent-subtracted variant)."""
    out = []
    for gd in gds:
        S = shear(p, gd); s12 = S[0, 1] - newtonian * gd; N1 = S[0, 0] - S[1, 1]
        Ds = np.hypot(N1, 2 * s12); ee = gd * s12 / Ds; eKM = Ds ** 2 / (gd * s12)
        P = planar(p, ee); eP = (P[0, 0] - P[1, 1]) / ee - 4 * newtonian
        out.append((gd, ee, eKM / eP))
    return np.array(out)


CASES = {
    "UCM": dict(l1=1.0),
    "LCM": dict(l1=1.0, m1=-2.0),
    # retardation-free sets with positive shear stress and N1 at all rates (from a random scan)
    "Oldroyd 4-constant, set 1": dict(l1=1.0, m0=0.637, m1=0.27, n1=-0.459),
    "Oldroyd 4-constant, set 2": dict(l1=1.0, m0=0.615, m1=0.384, n1=0.497),
    "Oldroyd-B, beta=0.1": dict(l1=1.0, l2=0.1),
    # with retardation: splits into Oldroyd-4 + Newtonian solvent when m2 = m1 l2/l1 and n2 = n1 l2/l1
    "Oldroyd 8-constant, decomposable": dict(l1=1.0, m0=0.637, m1=0.27, n1=-0.459, l2=0.1, m2=0.027, n2=-0.0459),
    "Oldroyd 8-constant, m2=n2=0": dict(l1=1.0, m0=0.637, m1=0.27, n1=-0.459, l2=0.1),
    "Oldroyd 8-constant, m2=0, n2=0.05": dict(l1=1.0, m0=0.637, m1=0.27, n1=-0.459, l2=0.1, n2=0.05),
}

if __name__ == "__main__":
    gds = np.logspace(-2, 2, 41); res = {}
    for name, p in CASES.items():
        r = km(p, gds); err = np.max(np.abs(np.log(np.abs(r[:, 2]))))
        row = dict(max_abs_ln_ratio=float(err), any_negative=bool((r[:, 2] < 0).any()), raw_lam_edot_eff_max=float(r[:, 1].max()), min_ratio=float(r[:, 2].min()), lam_edot_eff_at_100=float(r[-1, 1]))
        if p.get("l2"):
            eN = p["l2"] / p["l1"]  # Newtonian part 2*eta0*(l2/l1)*D
            r2 = km(p, gds, newtonian=eN); row["solvent_subtracted_max_abs_ln_ratio"] = float(np.max(np.abs(np.log(r2[:, 2]))))
            row["solvent_subtracted_ratio"] = {f"{g:g}": float(q) for g, _, q in r2[::5]}
        res[name] = row
        print(f"{name:40s} max|ln KM ratio| = {err:.2e}  min ratio {row['min_ratio']:.3f}  "
              f"lam*edot_eff(lam*gd=100) = {row['lam_edot_eff_at_100']:.3f}"
              + (f"  | solvent-subtracted {row['solvent_subtracted_max_abs_ln_ratio']:.2e}" if "solvent_subtracted_max_abs_ln_ratio" in row else ""))
    # UCM stretch-reach cap: lam*(gd/2) sin 2chi = Wi/(2 sqrt(1+Wi^2))
    Wi = np.logspace(-2, 4, 13); num = []
    for w in Wi:
        S = shear(CASES["UCM"], w); N1 = S[0, 0] - S[1, 1]; s12 = S[0, 1]
        num.append(w * s12 / np.hypot(N1, 2 * s12))
    num = np.array(num); ana = Wi / (2 * np.sqrt(1 + Wi ** 2))
    print("UCM reach: max |num - analytic| =", np.max(np.abs(num - ana)), " value at Wi=1e4:", num[-1])
    res["UCM_reach"] = dict(Wi=Wi.tolist(), lam_edot=num.tolist())
    # UCM vs LCM: identical SAOS (linear), eta and N1; different N2 and extension
    pair = []
    for w in [0.1, 1, 10, 100]:
        a, b = shear(CASES["UCM"], w), shear(CASES["LCM"], w)
        pair.append(dict(Wi=w, eta=[a[0, 1] / w, b[0, 1] / w], N1=[a[0, 0] - a[1, 1], b[0, 0] - b[1, 1]],
                         N2=[a[1, 1] - a[2, 2], b[1, 1] - b[2, 2]]))
    for q in pair: print("shear", q)
    for e in [0.1, 0.3, 0.45, 0.49, 0.9]:
        out = []
        for nm in ("UCM", "LCM"):
            try:
                U = uniaxial(CASES[nm], e); out.append((U[0, 0] - U[1, 1]) / e)
            except np.linalg.LinAlgError:
                out.append(float("inf"))
        ana_u = 3 / ((1 - 2 * e) * (1 + e)); ana_l = 3 / ((1 + 2 * e) * (1 - e))
        print(f"uniaxial lam*edot={e}: UCM {out[0]:.4g} (analytic {ana_u:.4g})  LCM {out[1]:.4g} (analytic {ana_l:.4g})")
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "oldroyd8.json"), "w"), indent=1)
