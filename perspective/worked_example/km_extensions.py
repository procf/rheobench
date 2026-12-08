"""Extensions of the King-McKinley reconstruction beyond a single tensor.

(1) Solvent-subtracted reconstruction (single-tensor polymer + Newtonian solvent, eta_s known):
      tau_12 = sigma_12 - eta_s gdot,  N1 unchanged,  edot_p = gdot tau_12 / Dtau,
      eta_P1(edot_p) = Dtau^2 / (gdot tau_12) + 4 eta_s.            (exact by the theorem)

(2) Spectral reconstruction (independent modes sharing one dimensionless nonlinear law, spectrum known):
      sigma_12(gdot) - eta_s gdot = sum_k G_k W_k s(W_k),   N1(gdot) = sum_k 2 G_k W_k^2 q(W_k),  W_k = lam_k gdot,
    where s(W) = eta_mode/(G lam) and q(W) = Psi1_mode/(2 G lam^2) are universal. Both are recovered by
    penalized B-spline fits of ln s and ln q against ln W. The unit mode is a single tensor,
    so the theorem maps it to planar extension:
      S = W s, N = 2 W^2 q, D = (N^2 + 4 S^2)^(1/2),  E = W S / D,  P(E) = D^2 / (W S),
    and the fluid's planar viscosity is eta_P1(edot) = sum_k G_k lam_k P(lam_k edot) + 4 eta_s.
"""
import json
import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.interpolate import BSpline
import models as M

GD = np.logspace(-2, 2.5, 30)           # measured steady shear rates
NK, REG = 10, 0.03                     # spline knots and smoothing for the inversion


# ------------------------------------------------------------------ fluids and exact answers
def shear_data(modes, eta_s, gd=GD):
    s12 = np.zeros(gd.size); n1 = np.zeros(gd.size)
    for m, p in modes:
        r = M.steady_shear(m, dict(p, eta_s=0.0), gd); s12 += r[:, 0] * gd; n1 += r[:, 1]
    return s12 + eta_s * gd, n1


def planar_truth(modes, eta_s, ed):
    return sum(M.steady_planar(m, dict(p, eta_s=0.0), ed) for m, p in modes) + 4 * eta_s


def km_plain(gd, s12, n1):
    ds = np.hypot(n1, 2 * s12); ee = gd * s12 / ds; return ee, ds / ee


def km_solvent(gd, s12, n1, eta_s):
    t12 = s12 - eta_s * gd; dt = np.hypot(n1, 2 * t12); ee = gd * t12 / dt
    return ee, dt ** 2 / (gd * t12) + 4 * eta_s


# ------------------------------------------------------------------ spectral reconstruction
def _basis(u, kn, k=3):
    t = np.concatenate([[kn[0]] * k, kn, [kn[-1]] * k]); n = len(t) - k - 1
    uu = np.clip(u, kn[0], kn[-1])
    return np.column_stack([BSpline(t, np.eye(n)[i], k)(uu) for i in range(n)])


def invert(gd, data, G, lam, kind, reg=REG, nk=NK):
    """Recover s(W) (kind='s') or q(W) (kind='q') from total shear data.
    ln f(ln W) is a cubic B-spline with nk knots spanning the measured W range; it is fitted to the
    logarithmic residuals of the modal sum, with a second-difference penalty and the linear limit f -> 1."""
    lo, hi = np.log(lam.min() * gd.min()), np.log(lam.max() * gd.max()); kn = np.linspace(lo, hi, nk)
    Wk = np.outer(gd, lam); B = _basis(np.log(Wk.ravel()), kn).reshape(Wk.shape + (-1,))
    w = G * Wk if kind == "s" else 2 * G * Wk ** 2
    nb = B.shape[-1]; Dm = np.diff(np.eye(nb), 2, axis=0); B0 = _basis(np.array([lo]), kn)[0]

    def res(c):
        return np.concatenate([np.log((w * np.exp(B @ c)).sum(1) / data), reg * Dm @ c, [10 * (B0 @ c)]])
    c = least_squares(res, np.zeros(nb), method="lm").x
    return (lambda W: np.exp(_basis(np.log(W), kn) @ c)), (np.exp(lo), np.exp(hi))


def spectral_reconstruct(gd, s12, n1, eta_s, G, lam, ed_query):
    sf, (wlo, whi) = invert(gd, s12 - eta_s * gd, G, lam, "s"); qf, _ = invert(gd, n1, G, lam, "q")
    Wg = np.logspace(np.log10(wlo), np.log10(whi), 400); s, q = sf(Wg), qf(Wg)
    S = Wg * s; N = 2 * Wg ** 2 * q; D = np.hypot(N, 2 * S)
    E = Wg * S / D; P = D ** 2 / (Wg * S)
    o = np.argsort(E); E, P = E[o], P[o]
    eta, ins = [], []
    for ed in ed_query:
        x = lam * ed
        ins.append(bool(np.all(x <= E[-1])))          # every mode inside the stretch reach of the data
        eta.append(np.sum(G * lam * np.interp(np.log(x), np.log(E), P, left=4.0)) + 4 * eta_s)
    Wk = np.outer(gd, lam)
    fit12 = (G * Wk * sf(Wk.ravel()).reshape(Wk.shape)).sum(1) + eta_s * gd
    fitN1 = (2 * G * Wk ** 2 * qf(Wk.ravel()).reshape(Wk.shape)).sum(1)
    return dict(W=Wg, s=s, q=q, E=E, P=P, eta=np.array(eta), inside=np.array(ins), fit12=fit12, fitN1=fitN1)


def unit_truth(model, prm, Wg):
    p = dict(prm, lam=1.0, eta_p=1.0, eta_s=0.0)
    r = M.steady_shear(model, p, Wg); return r[:, 0], r[:, 1] / (2 * Wg ** 2)


def fit_spectrum(G, lam, noise, rng, lam_grid):
    """Discrete spectrum fitted (NNLS, relative residuals) to noisy SAOS of the true spectrum."""
    w = np.logspace(np.log10(0.1 / lam.max()), np.log10(10 / lam.min()), 40)
    Gp = sum(g * (l * w) ** 2 / (1 + (l * w) ** 2) for g, l in zip(G, lam))
    Gpp = sum(g * l * w / (1 + (l * w) ** 2) for g, l in zip(G, lam))
    Gp *= 1 + noise * rng.standard_normal(w.size); Gpp *= 1 + noise * rng.standard_normal(w.size)
    A = np.vstack([np.column_stack([(l * w) ** 2 / (1 + (l * w) ** 2) for l in lam_grid]) / Gp[:, None],
                   np.column_stack([l * w / (1 + (l * w) ** 2) for l in lam_grid]) / Gpp[:, None]])
    Gk, _ = nnls(A, np.ones(2 * w.size)); keep = Gk > 0
    return Gk[keep], lam_grid[keep]


if __name__ == "__main__":
    out = {}
    # ---------------- (1) solvent-subtracted fix
    sol = {}
    for name, (m, prm) in {"Giesekus": ("giesekus", dict(alpha=0.3)), "ePTT": ("ptt", dict(eps=0.1)),
                           "FENE-P": ("fenep", dict(b=50.0))}.items():
        for beta in [1e-3, 1e-2, 0.1, 0.3]:
            modes = [(m, dict(prm, lam=1.0, eta_p=1 - beta))]
            s12, n1 = shear_data(modes, beta)
            e0, k0 = km_plain(GD, s12, n1); e1, k1 = km_solvent(GD, s12, n1, beta)
            r0 = k0 / planar_truth(modes, beta, e0); r1 = k1 / planar_truth(modes, beta, e1)
            sol[f"{name}, beta={beta:g}"] = dict(e_plain=e0.tolist(), r_plain=r0.tolist(), e_fix=e1.tolist(), r_fix=r1.tolist())
            print("solvent fix  %-9s beta=%-5g  plain min ratio %.3f   fixed max|ln| %.1e" % (name, beta, r0.min(), np.max(np.abs(np.log(r1)))))
    out["solvent_fix"] = sol

    # ---------------- (2) spectral reconstruction
    lam = np.logspace(-3, 0, 8); Gw = lam ** -0.5; Gw = Gw / np.sum(Gw * lam)   # Rouse-like, sum G lam = 1
    beta = 0.05; eta_s = beta / (1 - beta)
    EQ = np.logspace(-2, 1.6, 30)
    cases = {
        "Giesekus, shared alpha": [("giesekus", dict(lam=l, eta_p=g * l, alpha=0.3)) for l, g in zip(lam, Gw)],
        "ePTT, shared eps": [("ptt", dict(lam=l, eta_p=g * l, eps=0.1)) for l, g in zip(lam, Gw)],
        "Giesekus, alpha varies 0.05-0.5": [("giesekus", dict(lam=l, eta_p=g * l, alpha=a)) for l, g, a in zip(lam, Gw, np.linspace(0.05, 0.5, 8))],
        "Two-fluid blend": [("giesekus", dict(lam=l, eta_p=g * l, alpha=0.3)) for l, g in zip(lam[4:], Gw[4:])]
                           + [("ptt", dict(lam=l, eta_p=g * l, eps=0.02)) for l, g in zip(lam[:4], Gw[:4])],
    }
    spec = {}
    rng = np.random.default_rng(3)
    for name, modes in cases.items():
        s12, n1 = shear_data(modes, eta_s); truth = planar_truth(modes, eta_s, EQ)
        e0, k0 = km_plain(GD, s12, n1); r0 = k0 / planar_truth(modes, eta_s, e0)
        rec = spectral_reconstruct(GD, s12, n1, eta_s, Gw, lam, EQ)
        r = rec["eta"] / truth
        entry = dict(EQ=EQ.tolist(), truth=truth.tolist(), rec=rec["eta"].tolist(), inside=rec["inside"].tolist(),
                     e_plain=e0.tolist(), r_plain=r0.tolist(), W=rec["W"].tolist(), s=rec["s"].tolist(), q=rec["q"].tolist(),
                     fit12_ratio=(rec["fit12"] / s12).tolist(), fitN1_ratio=(rec["fitN1"] / n1).tolist(),
                     plain_maxln=float(np.max(np.abs(np.log(r0)))))
        if "shared" in name:
            mdl, prm = modes[0][0], {k: v for k, v in modes[0][1].items() if k in ("alpha", "eps")}
            st, qt = unit_truth(mdl, prm, rec["W"]); entry.update(s_true=st.tolist(), q_true=qt.tolist())
        # noise: 2 % and 5 % on sigma_12 and N1, true spectrum; then fitted spectrum from noisy SAOS
        sq = []
        for noise in [0.02, 0.05]:
            errs = []
            for rep in range(10):
                a = s12 * (1 + noise * rng.standard_normal(GD.size)); b = n1 * (1 + noise * rng.standard_normal(GD.size))
                rn = spectral_reconstruct(GD, a, b, eta_s, Gw, lam, EQ); errs.append(np.abs(np.log(rn["eta"] / truth)))
                if noise == 0.02: sq.append((rn["s"], rn["q"]))
            entry[f"noise{noise:g}_median"] = np.median(errs, axis=0).tolist(); entry[f"noise{noise:g}_p90"] = np.percentile(errs, 90, axis=0).tolist()
        errs = []
        for rep in range(10):
            Gf, lf = fit_spectrum(Gw, lam, 0.02, rng, np.logspace(-3.3, 0.3, 12))
            a = s12 * (1 + 0.02 * rng.standard_normal(GD.size)); b = n1 * (1 + 0.02 * rng.standard_normal(GD.size))
            rr = spectral_reconstruct(GD, a, b, eta_s, Gf, lf, EQ)["eta"] / truth; errs.append(np.abs(np.log(rr)))
        entry["fitted_spectrum_median"] = np.median(errs, axis=0).tolist(); entry["fitted_spectrum_p90"] = np.percentile(errs, 90, axis=0).tolist()
        sq = np.array(sq); entry.update(s_band=np.percentile(sq[:, 0], [5, 95], axis=0).tolist(), q_band=np.percentile(sq[:, 1], [5, 95], axis=0).tolist())
        spec[name] = entry
        print("   shear fit max dev: sigma12 %.2f%%  N1 %.2f%%   plain KM max|ln| %.3f" % (100 * np.max(np.abs(rec["fit12"] / s12 - 1)), 100 * np.max(np.abs(rec["fitN1"] / n1 - 1)), entry["plain_maxln"]))
        ins = rec["inside"]
        print("spectral  %-34s clean max|ln| %.3f (plain KM min ratio %.2f) | 2%% noise median %.3f | 5%% %.3f | fitted spectrum %.3f   [within reach: %d/%d]"
              % (name, np.max(np.abs(np.log(r[ins]))), r0.min(), np.max(np.array(entry["noise0.02_median"])[ins]),
                 np.max(np.array(entry["noise0.05_median"])[ins]), np.max(np.array(entry["fitted_spectrum_median"])[ins]), ins.sum(), ins.size))
    out["spectral"] = spec
    json.dump(out, open("km_extensions.json", "w"))
