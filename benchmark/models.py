"""Homogeneous-flow solvers for Giesekus and exponential PTT, and protocol observables.

Polymer stress tau obeys  lam * tau_UCD + f(tau) tau + g(tau) = 2 eta_p D
  Giesekus: f = 1, g = (alpha lam / eta_p) tau.tau
  ePTT:     f = exp(eps lam tr(tau) / eta_p), g = 0
tau_UCD = dtau/dt - L.tau - tau.L^T,  L_ij = d v_i / d x_j.
Total stress sigma = tau + 2 eta_s D (isotropic pressure dropped).
"""
import numpy as np
from scipy.integrate import solve_ivp

# Experimental inputs are physical (s^-1, s): rates are given as Wi_ref = LAM_REF * rate with a fixed
# reference time, so perturbing the model parameter lam does not move the experiment.
LAM_REF = 1.0


def rhs_factory(model, p, Lfun):
    lam, eta_p = p["lam"], p["eta_p"]

    def rhs(t, y):
        tau = y.reshape(3, 3)
        L = Lfun(t)
        D = 0.5 * (L + L.T)
        a = p.get("slip", 1.0)   # Gordon-Schowalter slip: 1 upper convected, 0 corotational
        if model == "giesekus":
            src = tau + (p["alpha"] * lam / eta_p) * tau @ tau
        elif model == "ptt":
            src = np.exp(p["eps"] * lam * np.trace(tau) / eta_p) * tau
        elif model == "lptt":
            src = (1 + p["eps"] * lam * np.trace(tau) / eta_p) * tau
        elif model == "maxwell":     # with slip: Johnson-Segalman (0<a<1), corotational (a=0)
            src = tau
        elif model == "fenecr":      # FENE-CR in stress form, extensibility b = L^2
            f = (p["b"] + lam * np.trace(tau) / eta_p) / (p["b"] - 3)
            src = f * tau
            dtau = L @ tau + tau @ L.T + (2 * eta_p * f * D - src) / lam
            return dtau.ravel()
        else:
            raise ValueError(model)
        dtau = L @ tau + tau @ L.T - (1 - a) * (D @ tau + tau @ D) + (2 * eta_p * D - src) / lam
        return dtau.ravel()

    return rhs


def _fenep_f(A, b):
    return (b - 3.0) / (b - np.trace(A))


def integrate_fenep(p, Lfun, t_eval, t_end):
    """FENE-P in conformation form: lam A_UCD = -(f A - I), tau = (eta_p/lam)(f A - I),
    f = (b - 3)/(b - tr A), so the zero-shear polymer viscosity is eta_p."""
    lam, b = p["lam"], p["b"]
    I = np.eye(3)

    def rhs(t, y):
        A = y.reshape(3, 3); L = Lfun(t)
        return (L @ A + A @ L.T - (_fenep_f(A, b) * A - I) / lam).ravel()

    sol = solve_ivp(rhs, (0.0, t_end), I.ravel(), t_eval=t_eval, method="LSODA", rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    A = sol.y.T.reshape(-1, 3, 3)
    return np.array([(p["eta_p"] / lam) * (_fenep_f(a, b) * a - I) for a in A])


def _ks(lmb, Lmax):
    """Cohen-Pade spring law normalized to ks(1) = 1."""
    x2, l2 = lmb ** 2 / Lmax ** 2, 1.0 / Lmax ** 2
    return (3 - x2) * (1 - l2) / ((1 - x2) * (3 - l2))


def integrate_rolie(p, Lfun, t_eval, t_end):
    """Rolie-Poly (King & McKinley 2026, Eqs. 8-9):
    c_UCD = -(c - I)/td - 2 ks(l)/tR (1 - 1/l)(c + b l^(2 d)(c - I)),  l = sqrt(tr c / 3),
    tau = G ks(l) (c - I)."""
    td, tR, b, dd, Lm, Gm = p["td"], p["tR"], p["beta"], p["delta"], p["Lmax"], p["G"]
    I = np.eye(3)

    def rhs(t, y):
        c = y.reshape(3, 3); L = Lfun(t)
        l = np.sqrt(np.trace(c) / 3.0)
        dc = L @ c + c @ L.T - (c - I) / td - 2 * _ks(l, Lm) / tR * (1 - 1 / l) * (c + b * l ** (2 * dd) * (c - I))
        return dc.ravel()

    sol = solve_ivp(rhs, (0.0, t_end), I.ravel(), t_eval=t_eval, method="LSODA", rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    C = sol.y.T.reshape(-1, 3, 3)
    return np.array([Gm * _ks(np.sqrt(np.trace(c) / 3), Lm) * (c - I) for c in C])


def integrate(model, p, Lfun, t_eval, t_end=None):
    t_end = t_eval[-1] if t_end is None else t_end
    if model == "fenep":
        return integrate_fenep(p, Lfun, t_eval, t_end)
    if model == "rolie":
        return integrate_rolie(p, Lfun, t_eval, t_end)
    sol = solve_ivp(rhs_factory(model, p, Lfun), (0.0, t_end), np.zeros(9),
                    t_eval=t_eval, method="LSODA", rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T.reshape(-1, 3, 3)


def shear_L(gd):
    L = np.zeros((3, 3)); L[0, 1] = gd
    return L


def steady_shear(model, p, wis):
    """eta, N1, N2 at Wi = lam * gdot."""
    out = []
    for wi in wis:
        gd = wi / LAM_REF
        T = max(40 * p["lam"], 40 / gd)
        tau = integrate(model, p, lambda t: shear_L(gd), np.array([T]))[-1]
        out.append([tau[0, 1] / gd + p["eta_s"], tau[0, 0] - tau[1, 1], tau[1, 1] - tau[2, 2]])
    return np.array(out)


def saos(p, wl):
    """Linear viscoelastic moduli (identical for Giesekus and PTT, independent of alpha, eps)."""
    lam, eta_p, eta_s = p["lam"], p["eta_p"], p["eta_s"]
    w = wl / LAM_REF
    Gp = eta_p * lam * w**2 / (1 + (lam * w) ** 2)
    Gpp = eta_p * w / (1 + (lam * w) ** 2) + eta_s * w
    return np.column_stack([Gp, Gpp])


def startup_shear(model, p, wis, ts_over_lam):
    out = []
    for wi in wis:
        gd = wi / LAM_REF
        tau = integrate(model, p, lambda t: shear_L(gd), ts_over_lam * LAM_REF)
        out.append(np.column_stack([tau[:, 0, 1] + p["eta_s"] * gd, tau[:, 0, 0] - tau[:, 1, 1]]))
    return np.array(out)


def uniax_L(ed):
    return np.diag([ed, -ed / 2, -ed / 2])


def startup_uniax(model, p, wis, ts_over_lam):
    """Transient uniaxial extensional viscosity eta_E+ (t)."""
    out = []
    for wi in wis:
        ed = wi / LAM_REF
        tau = integrate(model, p, lambda t: uniax_L(ed), ts_over_lam * LAM_REF)
        out.append((tau[:, 0, 0] - 0.5 * (tau[:, 1, 1] + tau[:, 2, 2])) / ed + 3 * p["eta_s"])
    return np.array(out)


def steady_uniax(model, p, wis):
    T = np.array([60.0 * max(1.0, p["lam"])])
    return startup_uniax(model, p, wis, T)[:, -1]


def planar_L(ed):
    return np.diag([ed, -ed, 0.0])


def steady_planar(model, p, eds):
    """Steady planar extensional viscosity eta_P1 = (s11 - s22)/edot at physical rates eds."""
    out = []
    for ed in eds:
        T = 60 * max(p["lam"], 1.0)
        tau = integrate(model, p, lambda t: planar_L(ed), np.array([T]))[-1]
        out.append((tau[0, 0] - tau[1, 1]) / ed + 4 * p["eta_s"])
    return np.array(out)


def king_mckinley(model, p, gds):
    """Composite planar viscosity from steady shear (King & McKinley, PRL 137, 144003, 2026):
    eps_eff = gd * s12 / Dsigma,  eta_[P1] = Dsigma / eps_eff = 4 eta [1 + (N1 / 2 s12)^2]."""
    r = steady_shear(model, p, gds)
    s12 = r[:, 0] * gds; N1 = r[:, 1]
    ds = np.hypot(N1, 2 * s12)
    return gds * s12 / ds, ds / (gds * s12 / ds)


def mixed_L(G, chi):
    """Planar linear flow; flow-type parameter xi equals chi (-1 rotation, 0 shear, 1 extension)."""
    L = np.zeros((3, 3)); L[0, 1] = G; L[1, 0] = chi * G
    return L


def mixed_flow(model, p, xis, wis):
    """Steady birefringence observables in planar mixed flows.

    Wi is based on the strain-rate magnitude sqrt(2 D:D) = G (1 + chi).
    Returns principal stress difference (stress-optic law: proportional to Delta n)
    and the orientation angle of the principal axis (radians).
    """
    out = []
    for xi, wi in zip(xis, wis):
        G = wi / (LAM_REF * (1 + xi))
        T = 60 * max(p["lam"], 1.0)
        tau = integrate(model, p, lambda t: mixed_L(G, xi), np.array([T]))[-1]
        s = tau + p["eta_s"] * (mixed_L(G, xi) + mixed_L(G, xi).T)
        d = s[0, 0] - s[1, 1]
        out.append([np.hypot(d, 2 * s[0, 1]), 0.5 * np.arctan2(2 * s[0, 1], d)])
    return np.array(out)
