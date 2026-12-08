"""RheoBench v0: a small, runnable benchmark for learned constitutive models.

A model is any object with a method
    stress(L_of_t, t_eval) -> array (n_t, 3, 3)
returning the total stress for a homogeneous flow with velocity-gradient tensor L(t), starting from
rest at t = 0. Everything else here is built on that one interface, so learned operators, closed-form
models, and simulation-based surrogates can be scored the same way.

v0 covers tiers 0 (material point) and 2 (flow type) of the proposed benchmark, plus the artifacts
exam. Reference fluids are synthetic with known answers; experimental entries are the next step.

  python rheobench.py generate    -> writes data/ (training sets and held-out targets, clean and noisy)
  python rheobench.py baseline    -> scores two baseline models and writes results/
"""
import json, os, sys
import numpy as np
import models as M

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, RES = os.path.join(HERE, "data"), os.path.join(HERE, "results")

# ---------------------------------------------------------------- reference fluids (known answers)
FLUIDS = {
    "giesekus_1mode": [("giesekus", dict(lam=1.0, eta_p=0.9, eta_s=0.0, alpha=0.3))],
    "fenep_1mode": [("fenep", dict(lam=1.0, eta_p=0.9, eta_s=0.0, b=50.0))],
    "eptt_1mode": [("ptt", dict(lam=1.0, eta_p=0.9, eta_s=0.0, eps=0.1))],
    "giesekus_2mode": [("giesekus", dict(lam=1.0, eta_p=0.63, eta_s=0.0, alpha=0.3)),
                       ("giesekus", dict(lam=0.1, eta_p=0.27, eta_s=0.0, alpha=0.3))],
}
ETA_S = 0.1      # Newtonian solvent added to every fluid (Pa s); total eta_0 = 1 Pa s


class Fluid:
    """Reference fluid: sum of single-tensor modes plus a Newtonian solvent."""
    def __init__(self, modes, eta_s=ETA_S):
        self.modes, self.eta_s = modes, eta_s

    def stress(self, Lfun, t):
        s = sum(M.integrate(m, p, Lfun, t) for m, p in self.modes)
        L = np.array([Lfun(tt) for tt in t])
        return s + self.eta_s * (L + np.transpose(L, (0, 2, 1)))


# ---------------------------------------------------------------- protocols
def shear(g):   return lambda t: M.shear_L(g)
def uniax(e):   return lambda t: M.uniax_L(e)
def planar(e):  return lambda t: M.planar_L(e)
def laos(g0, w): return lambda t: M.shear_L(g0 * w * np.cos(w * t))

TRAIN = {  # what a rotational rheometer provides (tier 0)
    "steady_shear": dict(kind="shear", rates=np.logspace(-2, 2, 15).tolist(), t_end=60.0),
    "startup_shear": dict(kind="shear", rates=[1.0, 10.0, 30.0], t=np.logspace(-2, 1.3, 40).tolist()),
    "laos": dict(kind="laos", amps=[0.1, 1.0, 3.0], omega=1.0, cycles=8),
}
TARGET = {  # held out (tier 2: flow type, and high-rate transients)
    "steady_uniaxial": dict(kind="uniax", rates=np.logspace(-1, 2, 10).tolist(), t_end=60.0),
    "steady_planar": dict(kind="planar", rates=np.logspace(-1, 2, 10).tolist(), t_end=60.0),
    "startup_uniaxial": dict(kind="uniax", rates=[1.0, 10.0], t=np.logspace(-2, 1.3, 40).tolist()),
    "startup_shear_high": dict(kind="shear", rates=[100.0], t=np.logspace(-2, 1.3, 40).tolist()),
}


def run_protocol(model, spec):
    """Returns a dict of arrays: for each rate (or amplitude), the time and the relevant stresses."""
    out = []
    if spec["kind"] == "laos":
        w = spec["omega"]; t = np.linspace(0, spec["cycles"] * 2 * np.pi / w, 800)
        for g0 in spec["amps"]:
            s = model.stress(laos(g0, w), t)
            out.append(dict(amp=g0, t=t.tolist(), gdot=(g0 * w * np.cos(w * t)).tolist(),
                            s12=s[:, 0, 1].tolist(), N1=(s[:, 0, 0] - s[:, 1, 1]).tolist()))
        return out
    make = dict(shear=shear, uniax=uniax, planar=planar)[spec["kind"]]
    for r in spec["rates"]:
        t = np.array(spec["t"]) if "t" in spec else np.array([spec["t_end"]])
        s = model.stress(make(r), t)
        row = dict(rate=r, t=t.tolist())
        if spec["kind"] == "shear":
            row.update(s12=s[:, 0, 1].tolist(), N1=(s[:, 0, 0] - s[:, 1, 1]).tolist(), N2=(s[:, 1, 1] - s[:, 2, 2]).tolist())
        elif spec["kind"] == "uniax":
            row.update(etaE=((s[:, 0, 0] - s[:, 1, 1]) / r).tolist())
        else:
            row.update(etaP1=((s[:, 0, 0] - s[:, 1, 1]) / r).tolist())
        out.append(row)
    return out


# ---------------------------------------------------------------- metrics
def stretch_reach(model, rates, lam):
    """Stretch Weissenberg number of a set of steady shear rates: lam * max (gdot/2) sin 2 chi_p, with
    chi_p the orientation of the principal axes of the polymer stress, obtained from measurable
    quantities by subtracting the solvent (Newtonian, infinite-shear) contribution 2 eta_s D."""
    best = 0.0
    eta_s = getattr(model, "eta_s", 0.0)
    for g in rates:
        s = model.stress(shear(g), np.array([60.0]))[-1] - eta_s * (M.shear_L(g) + M.shear_L(g).T)
        chi = 0.5 * np.arctan2(2 * s[0, 1], s[0, 0] - s[1, 1])
        best = max(best, lam * 0.5 * g * np.sin(2 * chi))
    return best


def certificate(model):
    """Physical pass criteria that need no reference answer (Table III of the Perspective)."""
    rep = {}
    # non-negative dissipation in steady shear
    sig = np.array([model.stress(shear(g), np.array([60.0]))[-1][0, 1] for g in np.logspace(-2, 2, 9)])
    rep["dissipation_nonnegative"] = bool(np.all(sig * np.logspace(-2, 2, 9) >= 0))
    rep["flow_curve_monotonic"] = bool(np.all(np.diff(sig) > 0))
    # bounded start-up shear and extension at high rate
    for name, L in [("startup_shear_bounded", shear(100.0)), ("uniaxial_bounded", uniax(100.0))]:
        try:
            s = model.stress(L, np.linspace(0, 20, 50)); rep[name] = bool(np.all(np.isfinite(s)) and np.max(np.abs(s)) < 1e6)
        except Exception:
            rep[name] = False
    # frame invariance: rotate a planar extension by 30 degrees; stress must rotate with it
    th = np.pi / 6; Q = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    s0 = model.stress(planar(1.0), np.array([30.0]))[-1]
    s1 = model.stress(lambda t: Q @ M.planar_L(1.0) @ Q.T, np.array([30.0]))[-1]
    rep["frame_invariant"] = bool(np.allclose(Q @ s0 @ Q.T, s1, rtol=1e-4, atol=1e-8))
    return rep


def score(model, truth_dir):
    """Errors on held-out targets: pointwise (relative L2) and physical (factor at each rate)."""
    res = {}
    for name, spec in TARGET.items():
        truth = json.load(open(os.path.join(truth_dir, name + ".json")))["clean"]
        pred = run_protocol(model, spec)
        key = [k for k in truth[0] if k not in ("rate", "t", "amp", "gdot")][0]
        tv = np.concatenate([np.atleast_1d(r[key]) for r in truth]); pv = np.concatenate([np.atleast_1d(r[key]) for r in pred])
        res[name] = dict(relL2=float(np.linalg.norm(pv - tv) / np.linalg.norm(tv)),
                         worst_factor=float(np.exp(np.max(np.abs(np.log(np.abs(pv) / np.abs(tv) + 1e-300))))),
                         sign_errors=int(np.sum(np.sign(pv) != np.sign(tv))))
    return res


# ---------------------------------------------------------------- generate data
def generate(noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    for fname, modes in FLUIDS.items():
        d = os.path.join(DATA, fname); os.makedirs(d, exist_ok=True)
        fl = Fluid(modes)
        meta = dict(fluid=fname, modes=modes, eta_s=ETA_S, noise=noise, units="Pa, s, Pa s",
                    note="stress components are total stresses; N1 = s11 - s22, N2 = s22 - s33")
        for group, specs in [("train", TRAIN), ("target", TARGET)]:
            for name, spec in specs.items():
                clean = run_protocol(fl, spec)
                noisy = json.loads(json.dumps(clean))
                for row in noisy:
                    for k, v in row.items():
                        if k not in ("rate", "t", "amp", "gdot"):
                            a = np.array(v); row[k] = (a * (1 + noise * rng.standard_normal(a.shape))).tolist()
                json.dump(dict(group=group, protocol=name, spec=spec, clean=clean, noisy=noisy),
                          open(os.path.join(d, name + ".json"), "w"))
        lam = max(p["lam"] for _, p in modes)
        meta["stretch_reach_of_training"] = stretch_reach(fl, TRAIN["steady_shear"]["rates"], lam)
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
        print(fname, "written; stretch reach of the steady-shear training set: %.2f" % meta["stretch_reach_of_training"])


# ---------------------------------------------------------------- baselines
class ScalarLearned:
    """Baseline 2: a scalar sparse-regression model d sigma12/dt = sum xi_j sigma^p gdot^q (shear only).
    It has no tensorial structure, so it can only be scored on shear targets."""
    def __init__(self, terms, xi):
        self.terms, self.xi = terms, np.array(xi)

    def stress(self, Lfun, t):
        from scipy.integrate import solve_ivp
        f = lambda tt, y: [sum(x * y[0] ** p * Lfun(tt)[0, 1] ** q for (p, q), x in zip(self.terms, self.xi))]
        sol = solve_ivp(f, (0, t[-1]), [0.0], t_eval=t, method="LSODA", rtol=1e-6, atol=1e-9)
        s = np.full((t.size, 3, 3), np.nan); s[:, :, :] = 0.0
        s[: sol.y.shape[1], 0, 1] = s[: sol.y.shape[1], 1, 0] = sol.y[0]
        if sol.y.shape[1] < t.size:
            s[sol.y.shape[1]:] = np.nan
        return s


def baseline():
    os.makedirs(RES, exist_ok=True)
    fname = "giesekus_1mode"
    # baseline 1: an exponential PTT model fitted to the rheometer data of the Giesekus fluid (see worked example)
    ptt = Fluid([("ptt", dict(lam=1.0008, eta_p=0.8787, eta_s=0.0, eps=0.1725))], eta_s=0.0919)
    rep = dict(model="ePTT fitted to steady shear + SAOS", fluid=fname, certificate=certificate(ptt),
               scores=score(ptt, os.path.join(DATA, fname)))
    json.dump(rep, open(os.path.join(RES, "baseline_eptt.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"generate": generate, "baseline": baseline}[sys.argv[1]]()
