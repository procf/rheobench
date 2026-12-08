"""Complete test of the King & McKinley (PRL 137, 144003, 2026) shear-to-planar reconstruction.

eta_[P1] = Dsigma^2 / (gdot sigma12) at edot_eff = gdot sigma12 / Dsigma, compared with the
computed steady planar extensional viscosity eta_P1(edot) = (s11 - s22)/edot.

Claim tested (derived in RESULTS_KM.md): the reconstruction is exact for any fluid whose stress
is carried by a single tensor obeying  lam tau^(a) + F(tau) = 2 eta_p g(tau) D  with F, g isotropic
functions of tau and a Gordon-Schowalter derivative of any slip a. It fails when (i) the stress is
a sum of contributions with non-coaxial principal axes in shear (solvent, several modes), or
(ii) the relaxation depends explicitly on the deformation rate (e.g. White-Metzner).

Mechanism diagnostic: each contribution k has its own orientation angle chi_k in shear, so it is
stretched at its own rate edot_k = (gdot/2) sin 2 chi_k, while planar extension stretches every
contribution at one rate. The stress-weighted spread of ln edot_k should control the error.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
import models as M

GD = np.logspace(-2, 2.5, 28)


# ---------- single-mode solver with optional rate-dependent relaxation time (White-Metzner)
def wm_tau(p, L, T=80.0):
    lam0, eta_p, n = p["lam"], p["eta_p"], p["n"]
    D = 0.5 * (L + L.T); gd = np.sqrt(2 * np.sum(D * D))
    lam = lam0 / (1 + (lam0 * gd) ** (1 - n))     # shear-thinning time constant from |D|
    eta = eta_p * lam / lam0
    def rhs(t, y):
        tau = y.reshape(3, 3)
        return (L @ tau + tau @ L.T + (2 * eta * D - tau) / lam).ravel()
    s = solve_ivp(rhs, (0, T * max(lam, 1e-3) + 40 * lam), np.zeros(9), method="LSODA", rtol=1e-9, atol=1e-12)
    return s.y[:, -1].reshape(3, 3)


def mode_tau(m, p, L):
    if m == "wm":
        return wm_tau(p, L)
    T = 60 * max(p["lam"], 1.0)
    return M.integrate(m, p, lambda t: L, np.array([T]))[-1]


def fluid_shear(modes, eta_s, gd):
    L = M.shear_L(gd)
    taus = [mode_tau(m, p, L) for m, p in modes]
    s = sum(taus) + eta_s * (L + L.T)
    return s, taus


def fluid_planar(modes, eta_s, ed):
    L = M.planar_L(ed)
    s = sum(mode_tau(m, p, L) for m, p in modes) + eta_s * (L + L.T)
    return (s[0, 0] - s[1, 1]) / ed


def angle(t):
    return 0.5 * np.arctan2(2 * t[0, 1], t[0, 0] - t[1, 1])


def evaluate(modes, eta_s, gds=GD):
    rows = []
    for gd in gds:
        s, taus = fluid_shear(modes, eta_s, gd)
        s12, N1 = s[0, 1], s[0, 0] - s[1, 1]
        ds = np.hypot(N1, 2 * s12); ee = gd * s12 / ds
        etaKM = ds / ee
        etaP = fluid_planar(modes, eta_s, ee)
        # contributions: each mode, plus the solvent (chi = 45 deg)
        contrib = [(np.hypot(t[0, 0] - t[1, 1], 2 * t[0, 1]), angle(t)) for t in taus]
        if eta_s > 0:
            contrib.append((2 * eta_s * gd, np.pi / 4))
        w = np.array([c[0] for c in contrib]); chi = np.array([c[1] for c in contrib])
        le = np.log(np.maximum(0.5 * gd * np.sin(2 * chi), 1e-300))
        wn = w / w.sum()
        spread = float(np.sqrt(np.sum(wn * (le - np.sum(wn * le)) ** 2)))
        rows.append(dict(gd=float(gd), edot_eff=float(ee), ratio=float(etaKM / etaP), spread=spread,
                         chi_tot=float(angle(s)), chi_modes=[float(c) for c in chi]))
    return rows


def G(lam, eta_p, **kw):
    return ("giesekus", dict(lam=lam, eta_p=eta_p, eta_s=0.0, alpha=kw.get("alpha", 0.3), slip=kw.get("slip", 1.0)))


SUITE = {}
# A. single-tensor models: expected exact
SUITE["A"] = {
    "Giesekus a=0.3": ([G(1, 1)], 0.0),
    "Giesekus a=0.1": ([G(1, 1, alpha=0.1)], 0.0),
    "Giesekus a=0.5": ([G(1, 1, alpha=0.5)], 0.0),
    "Giesekus + slip 0.7": ([G(1, 1, slip=0.7)], 0.0),
    "lPTT e=0.1": ([("lptt", dict(lam=1, eta_p=1, eta_s=0, eps=0.1))], 0.0),
    "ePTT e=0.1": ([("ptt", dict(lam=1, eta_p=1, eta_s=0, eps=0.1))], 0.0),
    "ePTT e=0.1 + slip 0.8": ([("ptt", dict(lam=1, eta_p=1, eta_s=0, eps=0.1, slip=0.8))], 0.0),
    "FENE-P b=50": ([("fenep", dict(lam=1, eta_p=1, eta_s=0, b=50.0))], 0.0),
    "FENE-CR b=100": ([("fenecr", dict(lam=1, eta_p=1, eta_s=0, b=100.0))], 0.0),
    "Johnson-Segalman a=0.5": ([("maxwell", dict(lam=1, eta_p=1, eta_s=0, slip=0.5))], 0.0),
    "corotational Maxwell": ([("maxwell", dict(lam=1, eta_p=1, eta_s=0, slip=0.0))], 0.0),
}
# B. explicit rate dependence of relaxation: expected to fail
SUITE["B"] = {"White-Metzner n=0.5": ([("wm", dict(lam=1, eta_p=1, n=0.5))], 0.0)}
# C. Newtonian solvent sweep
SUITE["C"] = {f"Giesekus, beta={b}": ([G(1, 1 - b)], b) for b in [0.001, 0.01, 0.05, 0.1, 0.3, 0.5]}
SUITE["C"].update({f"ePTT, beta={b}": ([("ptt", dict(lam=1, eta_p=1 - b, eta_s=0, eps=0.1))], b) for b in [0.01, 0.1, 0.5]})
# D. two modes
for r in [1.0, 0.3, 0.1, 0.03, 0.01]:
    for w2 in [0.1, 0.3, 0.5]:
        SUITE.setdefault("D", {})[f"2 Giesekus modes, lam2/lam1={r}, w2={w2}"] = ([G(1, 1 - w2), G(r, w2)], 0.0)
# E. broad spectrum: 8 Giesekus modes, lam_k from 1e-3 to 1, G_k ~ lam_k^-1/2 (Rouse-like)
lk = np.logspace(-3, 0, 8); Gk = lk ** -0.5; ek = Gk * lk; ek = ek / ek.sum()
SUITE["E"] = {"8 Giesekus modes, Rouse-like": ([G(l, e) for l, e in zip(lk, ek)], 0.0),
              "8 Giesekus modes + beta=0.05": ([G(l, 0.95 * e) for l, e in zip(lk, ek)], 0.05)}

def run(c):
    g, n = c; modes, es = SUITE[g][n]
    return g, n, evaluate(modes, es)


if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    cases = [(g, n) for g in SUITE for n in SUITE[g]]
    with Pool(8) as pool:
        res = pool.map(run, cases)
    out = {}
    for g, n, rows in res:
        out.setdefault(g, {})[n] = rows
        r = np.array([x["ratio"] for x in rows]); e = np.array([x["edot_eff"] for x in rows])
        ok = np.isfinite(r)
        i = np.argmax(np.abs(np.log(r[ok])))
        print("%s  %-44s max|ln ratio| %.2e (ratio %.3f at lam*edot_eff %.2g)" % (g, n, abs(np.log(r[ok][i])), r[ok][i], e[ok][i]))
        sys.stdout.flush()
    json.dump(out, open("km_suite.json", "w"))
