"""Regenerate the eight figures of the Perspective from the saved results in ../worked_example.
Run from the figures/ folder:  python make_paper_figures.py [name ...]"""
import json, os, sys
import numpy as np
import matplotlib
from style import *

HERE = os.path.dirname(os.path.abspath(__file__)); WE = os.path.join(HERE, "..", "worked_example")
sys.path.insert(0, WE)
import models as M
from schematic_figs import fig_reach_schematic, fig_gain_schematic
import results_figs
J = lambda name: json.load(open(os.path.join(WE, name)))
OUT = lambda name: os.path.join(HERE, name)


# ------------------------------------------------------------------ Fig: King-McKinley test
def fig_km():
    from km_suite import fluid_shear, angle, G
    d = J("km_suite.json")
    fig, axs = plt.subplots(2, 2, figsize=(COL2, 4.9))
    curve = lambda rows: (np.array([r["edot_eff"] for r in rows]), np.array([r["ratio"] for r in rows]))
    # (a) solvent
    ax = axs[0, 0]; betas = [0.001, 0.01, 0.05, 0.1, 0.3, 0.5]; cs = ramp(BLUES, len(betas))
    e, q = curve(d["A"]["Giesekus a=0.3"]); ax.plot(e, q, color=K, lw=1.8, label=r"$\beta=0$")
    for c, b in zip(cs, betas):
        e, q = curve(d["C"][f"Giesekus, beta={b}"]); ax.plot(e, q, color=c, label=rf"$\beta={b:g}$")
    ax.set_xscale("log"); ax.set_ylim(0, 1.08); ax.set_xlim(1e-2, 2e2)
    ax.set_xlabel(r"$\lambda\dot{\epsilon}_{\mathrm{eff}}$"); ax.set_ylabel(r"$\eta_{[P1]}\,/\,\eta_{P1}$")
    ax.legend(loc="lower left", ncol=2, title=r"solvent fraction $\beta=\eta_s/\eta_0$", title_fontsize=7)
    panel(ax, "a"); logminor(ax, "x")
    # (b) modes
    ax = axs[0, 1]; rs = [1.0, 0.3, 0.1, 0.03, 0.01]; cs = ramp(ORANGES, len(rs))
    for c, r in zip(cs, rs):
        e, q = curve(d["D"][f"2 Giesekus modes, lam2/lam1={r}, w2=0.3"]); ax.plot(e, q, color=c, label=rf"$\lambda_2/\lambda_1={r:g}$")
    e, q = curve(d["E"]["8 Giesekus modes, Rouse-like"]); ax.plot(e, q, "--", color=K, lw=1.2, label="8 modes, Rouse-like")
    ax.set_xscale("log"); ax.set_ylim(0, 1.08); ax.set_xlim(1e-2, 2e2)
    ax.set_xlabel(r"$\lambda_1\dot{\epsilon}_{\mathrm{eff}}$"); ax.set_ylabel(r"$\eta_{[P1]}\,/\,\eta_{P1}$")
    ax.legend(loc="lower left"); panel(ax, "b"); logminor(ax, "x")
    # (c) per-mode stretch rate
    ax = axs[1, 0]; gds = np.logspace(-2, 2.5, 50); modes = [G(1, 0.7), G(0.1, 0.3)]; c1, c2, ct = [], [], []
    for gd in gds:
        s, taus = fluid_shear(modes, 0.0, gd)
        c1.append(np.sin(2 * angle(taus[0]))); c2.append(np.sin(2 * angle(taus[1]))); ct.append(np.sin(2 * angle(s)))
    ax.axhline(1, color=GREY, lw=1.0, ls=":", label=r"solvent ($\chi=45^\circ$)")
    ax.plot(gds, c2, color=ORANGE, label=r"fast mode, $\lambda_2=0.1\lambda_1$")
    ax.plot(gds, c1, color=VERM, label=r"slow mode, $\lambda_1$")
    ax.plot(gds, ct, "--", color=K, lw=1.2, label=r"total stress (defines $\dot{\epsilon}_{\mathrm{eff}}$)")
    ax.set_xscale("log"); ax.set_ylim(0, 1.1); ax.set_xlim(1e-2, 3e2)
    ax.set_xlabel(r"$\lambda_1\dot{\gamma}$"); ax.set_ylabel(r"$\dot{\epsilon}_k\,/\,(\dot{\gamma}/2)=\sin 2\chi_k$")
    ax.legend(loc="lower left"); panel(ax, "c"); logminor(ax, "x")
    # (d) collapse
    ax = axs[1, 1]
    for g, mk, col, lab in [("C", "s", BLUE, "solvent"), ("D", "o", ORANGE, "two modes"), ("E", "^", K, "eight modes")]:
        X, Y = [], []
        for rows in d[g].values():
            for r in rows:
                if r["ratio"] > 0 and r["spread"] > 1e-3: X.append(r["spread"]); Y.append(-np.log(r["ratio"]))
        ax.plot(X, np.maximum(Y, 1e-4), mk, color=col, mfc="none", ms=3.2, mew=0.7, label=lab)
    xx = np.logspace(-3, 0.3, 10); ax.plot(xx, 1.0 * xx, color=GREY, lw=0.9, ls="--", label="slope 1")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-4, 5); ax.set_xlim(8e-4, 3)
    ax.set_xlabel(r"spread of $\ln\dot{\epsilon}_k$ (stress-weighted)"); ax.set_ylabel(r"$-\ln(\eta_{[P1]}/\eta_{P1})$")
    ax.legend(loc="upper left"); panel(ax, "d"); logminor(ax)
    fig.tight_layout(h_pad=1.2, w_pad=2.0); save(fig, OUT("fig_km"))


# ------------------------------------------------------------------ Fig: worked example
def fig_worked():
    Gp = dict(lam=1.0, eta_p=0.9, eta_s=0.1, alpha=0.3); Pp = J("results.json")["ptt_fit"]
    fig, axs = plt.subplots(2, 2, figsize=(COL2, 4.9))
    wi = np.logspace(-2, 2, 50); sg, sp = M.steady_shear("giesekus", Gp, wi), M.steady_shear("ptt", Pp, wi)
    # (a): eta and N1 have different units, so they get separate stacked axes on a shared rate axis
    ss = axs[0, 0].get_subplotspec().subgridspec(2, 1, hspace=0.08); axs[0, 0].remove()
    a1 = fig.add_subplot(ss[0]); a2 = fig.add_subplot(ss[1], sharex=a1)
    a1.plot(wi, sg[:, 0], color=K, label="Giesekus"); a1.plot(wi, sp[:, 0], "--", color=VERM, label="fitted PTT")
    a2.plot(wi, sg[:, 1], color=K); a2.plot(wi, sp[:, 1], "--", color=VERM)
    for a_ in (a1, a2): a_.set_xscale("log"); a_.set_yscale("log"); logminor(a_)
    a1.set_ylim(0.07, 2); a1.set_ylabel(r"$\eta$ (Pa s)"); a2.set_ylabel(r"$N_1$ (Pa)"); a2.set_ylim(5e-5, 200); a2.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e-4, 1e-2, 1, 1e2]))
    plt.setp(a1.get_xticklabels(), visible=False); a2.set_xlabel(r"$\lambda\dot{\gamma}$")
    a1.legend(loc="lower left"); a1.set_title("training data: steady-shear subset (SAOS also used)", loc="right", fontsize=7, color="#555555")
    panel(a1, "a", y=1.04)
    ax = axs[0, 1]; we = np.logspace(-1, 2, 40)
    ax.plot(we, M.steady_uniax("giesekus", Gp, we), color=K, label="uniaxial, Giesekus")
    ax.plot(we, M.steady_uniax("ptt", Pp, we), "--", color=VERM, label="uniaxial, fitted PTT")
    ax.plot(we, M.steady_planar("giesekus", Gp, we), color=BLUE, label="planar, Giesekus")
    ax.plot(we, M.steady_planar("ptt", Pp, we), "--", color=ORANGE, label="planar, fitted PTT")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$\lambda\dot{\epsilon}$"); ax.set_ylabel(r"$\eta_E$,  $\eta_{P1}$ (Pa s)")
    xg = 60.0; yg, yp = M.steady_uniax("giesekus", Gp, [xg])[0], M.steady_uniax("ptt", Pp, [xg])[0]
    ax.annotate("", xy=(xg, yp), xytext=(xg, yg), arrowprops=dict(arrowstyle="<->", color=K, lw=0.8, shrinkA=1, shrinkB=1))
    r100 = M.steady_uniax("giesekus", Gp, [100.0])[0] / M.steady_uniax("ptt", Pp, [100.0])[0]
    ax.text(xg * 0.85, np.sqrt(yg * yp), rf"uniaxial gap:" + "\n" + rf"$\times{yg/yp:.0f}$ at $\lambda\dot\epsilon={xg:g}$" + "\n" + rf"$\times{r100:.0f}$ at 100", ha="right", va="center", fontsize=6.8)
    ax.legend(loc="lower left"); ax.set_title("prediction", loc="right", fontsize=7, color="#555555"); panel(ax, "b"); logminor(ax)
    ax = axs[1, 0]
    ax.plot(wi, -sg[:, 2] / sg[:, 1], color=K, label="Giesekus"); ax.plot(wi, -sp[:, 2] / sp[:, 1], "--", color=VERM, label="fitted PTT")
    ax.axhline(0.15, color=GREY, lw=0.8, ls=":"); ax.text(1.3e-2, 0.157, r"$\alpha/2$", color=GREY, fontsize=7)
    ax.set_xscale("log"); ax.set_ylim(-0.01, 0.19); ax.set_xlabel(r"$\lambda\dot{\gamma}$"); ax.set_ylabel(r"$-N_2/N_1$")
    ax.legend(loc="center right"); ax.set_title("not in training data", loc="right", fontsize=7, color="#555555"); panel(ax, "c"); logminor(ax, "x")
    ax = axs[1, 1]; ts = np.logspace(-2, 1.2, 70)
    for w, lw in [(1.0, 1.4), (10.0, 1.4)]:
        eg, ep = M.startup_uniax("giesekus", Gp, [w], ts)[0], M.startup_uniax("ptt", Pp, [w], ts)[0]
        cg, cp = (K, VERM) if w == 1 else (BLUE, ORANGE)
        ax.plot(w * ts, eg, color=cg, label=rf"Giesekus, $\lambda\dot{{\epsilon}}={w:g}$"); ax.plot(w * ts, ep, "--", color=cp, label=rf"fitted PTT, $\lambda\dot{{\epsilon}}={w:g}$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-2, 2e2); ax.set_xlabel(r"Hencky strain $\dot{\epsilon}t$"); ax.set_ylabel(r"$\eta_E^+$ (Pa s)")
    ax.legend(loc="upper left"); panel(ax, "d"); logminor(ax)
    fig.tight_layout(h_pad=1.2, w_pad=2.0); save(fig, OUT("fig_worked"))


# ------------------------------------------------------------------ Fig: structural-gain map (single column)
def fig_gainmap():
    g = J("gainmap.json"); fam = J("family_results.json")
    s = np.array(g["s"]); wi = np.array(g["wis"]); F = np.exp(np.nanmax(np.array([g["grid"][r] for r in g["grid"]]), axis=0))
    o = np.argsort(s); s = s[o]; F = F[:, o]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL1, 4.7), gridspec_kw=dict(height_ratios=[1.35, 1]))
    lev = [1, 1.25, 1.5, 2, 3, 5, 10, 30]
    cmap = matplotlib.colors.ListedColormap(["#ffffff", "#f0f0f0", "#d9d9d9", "#bdbdbd", "#969696", "#737373", "#525252"])
    cf = ax.contourf(s, wi, F, levels=lev, cmap=cmap, extend="max")
    cs_ = ax.contour(s, wi, F, levels=[1.25, 2, 5, 10], colors=K, linewidths=0.6)
    ax.clabel(cs_, fmt=lambda v: rf"{v:g}$\times$", fontsize=6.5, inline=True, inline_spacing=2,
              manual=[(0.55, 0.38), (0.55, 2.3), (0.55, 10.0), (0.55, 31.0)])
    ax.axhspan(3.9, 12.1, color=VERM, alpha=0.12, lw=0)
    ax.plot([0, 0], [wi[0], 4.8], color=VERM, lw=2.2, solid_capstyle="butt")
    ax.text(-0.95, 6.2, "stretch reach of the\nshear training data", fontsize=6.5, color=VERM, va="center")
    ax.text(-0.05, 0.15, "shear data,\n$\\lambda\\dot{\\gamma}\\leq 100$", fontsize=6.5, color=VERM, ha="right")
    ax.set_yscale("log"); ax.set_xlim(-1, 1); ax.set_ylim(wi[0], wi[-1])
    ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_xticklabels(["-1\nbiaxial", "", "0\nplanar", "", "1\nuniaxial"])
    ax.set_xlabel(r"flow type $s^*$"); ax.set_ylabel(r"$\mathrm{Wi}=\lambda\dot{\epsilon}_1$"); logminor(ax, "y")
    cb = fig.colorbar(cf, ax=ax, pad=0.03, aspect=22, ticks=[1, 1.5, 2, 3, 5, 10, 30]); cb.set_label("worst-case disagreement", fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2); cb.ax.set_yticklabels(["1", "1.5", "2", "3", "5", "10", "30"])
    panel(ax, "a", x=-0.2)
    WE_T = np.array([1, 3, 10, 30, 100.0])
    sets = [("T1 rheometer (SAOS + eta + N1)", r"SAOS, $\eta$, $N_1$", K, "-"), ("T2 + start-up shear", "+ start-up shear", GREY, "--"),
            ("T3 + N2", r"+ $N_2$", BLUE, "-"), ("T4 + uniaxial start-up (lam*edot <= 3)", r"+ uniaxial, $\lambda\dot{\epsilon}\leq 3$", VERM, "-"),
            ("T5 + flow cell (planar mixed flows)", "+ planar flow cell", ORANGE, ":")]
    for t, lab, c, ls in sets:
        worst = np.zeros(WE_T.size)
        for r in ["Giesekus", "FENE-P", "ePTT"]:
            for o_ in fam:
                if o_["ref"] == r and o_["train"] == t and o_["misfit"] <= 0.15 and not (r == "FENE-P" and o_["cand"] == "lPTT"):
                    worst = np.maximum(worst, np.abs(o_["err_uni"]))
        bx.plot(WE_T, np.exp(worst), ls, color=c, marker="o", ms=3, label=lab)
    bx.axvspan(0.8, 3, color=VERM, alpha=0.08, lw=0)
    bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(0.8, 130); bx.set_ylim(1, 40)
    bx.set_xlabel(r"uniaxial $\lambda\dot{\epsilon}$"); bx.set_ylabel("worst-case error"); logminor(bx)
    bx.legend(loc="upper left", title="training data", title_fontsize=7); panel(bx, "b", x=-0.2)
    fig.tight_layout(h_pad=1.0); save(fig, OUT("fig_gainmap"))


# ------------------------------------------------------------------ Fig: stretch reach
def fig_reach():
    d = J("reach.json"); WT = np.array(d["targets"])
    def worst(ref, t):
        acc = [o for o in d["fits"] if o["ref"] == ref and o["train"] == t and o["misfit"] <= 0.15]
        return np.exp(np.nanmax([np.abs(o["err"]) for o in acc], axis=0)) if acc else None
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.9))
    sets = [("shear to 1", r"shear, $\lambda\dot{\gamma}\leq 1$"), ("shear to 10", r"shear, $\lambda\dot{\gamma}\leq 10$"),
            ("shear to 100", r"shear, $\lambda\dot{\gamma}\leq 10^2$"), ("shear to 1000", r"shear, $\lambda\dot{\gamma}\leq 10^3$"),
            ("shear to 100 + uniaxial to 10", r"+ uniaxial, $\lambda\dot{\epsilon}\leq 10$")]
    cs = ramp(BLUES, 4) + [VERM]
    for (t, lab), c in zip(sets, cs):
        R = d["reach"]["Giesekus"][t]
        a.plot(WT, worst("Giesekus", t), "o-", color=c, ms=3, label=lab + rf"  ($\mathrm{{Wi}}_s={R:.1f}$)")
        a.plot([R], [1.0], marker=7, color=c, ms=6, clip_on=False)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1, 30); a.set_xlim(0.3, 400)
    a.set_xlabel(r"target $\mathrm{Wi}_t=\lambda\dot{\epsilon}$ (uniaxial)"); a.set_ylabel("worst-case error")
    a.legend(loc="upper left", title="Giesekus reference; training data", title_fontsize=7); panel(a, "a"); logminor(a)
    X, Y = [], []
    for ref, mk in [("Giesekus", "o"), ("FENE-P", "s"), ("ePTT", "^")]:
        first = True
        for t, R in d["reach"][ref].items():
            w = worst(ref, t)
            if w is None: continue
            ext = "uniaxial" in t
            b.plot(WT / R, w, mk, color=VERM if ext else GREY, mfc=VERM if ext else "none", ms=3.2, mew=0.7, alpha=0.9)
            X += list(WT / R); Y += list(w)
        b.plot([], [], mk, color=GREY, mfc="none", ms=3.2, label=f"{ref} reference")
    b.plot([], [], "o", color=VERM, ms=3.2, label="with uniaxial training data")
    X, Y = np.array(X), np.array(Y); ok = np.isfinite(Y)
    edges = np.logspace(-2, 3.5, 12); cen, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (X >= lo) & (X < hi)
        if m.sum() >= 3: cen.append(np.sqrt(lo * hi)); med.append(np.median(Y[m]))
    b.plot(cen, med, color=K, lw=1.8, label="median")
    m = ok & (X > 1); p = np.polyfit(np.log(X[m]), np.log(Y[m]), 1)
    xx = np.logspace(0, 3.5, 20); b.plot(xx, np.exp(p[1]) * xx ** p[0], "--", color=BLUE, lw=1.1, label=rf"$\propto\mathcal{{R}}^{{{p[0]:.2f}}}$")
    b.axvline(1, color=K, lw=0.6, ls=":")
    b.text(0.85, 70, "within reach", fontsize=7, color=GREY, ha="right"); b.text(1.2, 70, "beyond reach", fontsize=7, color=GREY, ha="left")
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(1, 100); b.set_xlim(1e-2, 3e3)
    b.set_xlabel(r"reach ratio $\mathcal{R}=\mathrm{Wi}_t/\mathrm{Wi}_s$"); b.set_ylabel("worst-case error")
    b.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86)); panel(b, "b"); logminor(b)
    fig.tight_layout(w_pad=2.0); save(fig, OUT("fig_reach"))


# ------------------------------------------------------------------ Fig: artifacts exam
def fig_artifacts():
    from scipy.optimize import curve_fit
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.45))
    ax = axs[0]; w = np.logspace(-1, 2.5, 300); G0 = 10.0
    Gp = G0 * w ** 2 / (1 + w ** 2); Gpp = G0 * w / (1 + w ** 2)
    ax.plot(w, Gp, color=K, label="G′"); ax.plot(w, Gpp, color=K, ls="--", lw=1.1, label="G″")
    for c, Ib in zip(ramp(ORANGES, 3), [1e-4, 1e-3, 1e-2]):
        Gr = Gp - Ib * w ** 2; m = Gr > 0
        ax.plot(w[m], Gr[m], color=c, label="raw G′, " + rf"$I/b=10^{{{int(np.log10(Ib))}}}$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-2, 2e4); ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)"); ax.set_ylabel("G′, G″ (Pa)")
    ax.legend(loc="upper left"); ax.set_title("instrument inertia", fontsize=7.5); panel(ax, "a", x=-0.27); logminor(ax)
    ax = axs[1]; sy, Kc, n = 20.0, 5.0, 0.5; sig = np.logspace(np.log10(2), np.log10(300), 300)
    gt = np.where(sig > sy, ((sig - sy) / Kc) ** (1 / n), 0.0)
    ax.plot(np.maximum(gt, 1e-6), sig, color=K, label="true")
    fits = []
    for c, h in zip(ramp(BLUES, 3), [2e-3, 1e-3, 0.5e-3]):
        ga = gt + 2 * 2e-4 * (sig / sy) ** 2 / h; ax.plot(ga, sig, color=c, label=rf"$h={h*1e3:.1f}$ mm")
        m = ga > 1e-1; popt, _ = curve_fit(lambda g, a, b, e: a + b * g ** e, ga[m], sig[m], p0=[10, 5, 0.5], maxfev=20000); fits.append(popt[0])
    ax.axhline(sy, color=GREY, lw=0.7, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-2, 1e3); ax.set_ylim(2, 400)
    ax.set_xlabel(r"apparent $\dot{\gamma}$ (s$^{-1}$)"); ax.set_ylabel(r"$\sigma$ (Pa)")
    ax.legend(loc="upper left", title=r"fitted $\sigma_y$: " + ", ".join(f"{f:.0f}" for f in fits) + " Pa", title_fontsize=6.5)
    ax.set_title("wall slip", fontsize=7.5); panel(ax, "b", x=-0.27); logminor(ax)
    ax = axs[2]; P = dict(lam=1.0, eta_p=200.0, eta_s=2.0, alpha=0.3); gd = np.logspace(-1, 2, 50); ss = M.steady_shear("giesekus", P, gd)
    ax.plot(gd, ss[:, 0], color=K, label="true")
    for c, Nc in zip(ramp(ORANGES, 3), [40.0, 20.0, 10.0]):
        f = np.clip(np.sqrt(Nc / np.maximum(-ss[:, 2], 1e-12)), 0, 1); ax.plot(gd, ss[:, 0] * f ** 3, color=c, label=rf"$2\Gamma/3a={Nc:.0f}$ Pa")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$\dot{\gamma}$ (s$^{-1}$)"); ax.set_ylabel(r"apparent $\eta$ (Pa s)")
    ax.legend(loc="lower left"); ax.set_title("edge fracture", fontsize=7.5); panel(ax, "c", x=-0.27); logminor(ax)
    fig.tight_layout(w_pad=1.6); save(fig, OUT("fig_artifacts"))


# ------------------------------------------------------------------ Fig: certificate
def fig_certificate():
    from scipy.integrate import solve_ivp
    d = J("certificate.json"); Mk = {m["k"]: m for m in d["models"]}
    TERMS = [(i, j) for dd in (1, 3, 5) for i in range(dd, -1, -1) for j in [dd - i]]
    fig, axs = plt.subplots(2, 2, figsize=(COL2, 4.9))
    show = [(3, BLUE), (4, VERM), (7, ORANGE), (10, GREEN)]
    ax = axs[0, 0]; ks = sorted(Mk)
    ax.plot(ks, [Mk[k]["L"] / 1e3 for k in ks], color=GREY, lw=1.0, zorder=1)
    for k in ks:
        m = Mk[k]; bad = not all(m["bounded"].values()); neg = Mk[k]["startup"]["100.0"][1] and Mk[k]["startup"]["100.0"][1][-1] < 0
        col = VERM if bad else (ORANGE if neg else K)
        ax.plot(k, m["L"] / 1e3, "o" if m["monotonic"] else "s", color=col, mfc=col if m["monotonic"] else "white", ms=5, zorder=2)
    for lab, mk, col, fill in [("monotonic flow curve", "o", K, True), ("non-monotonic", "s", K, False),
                               ("diverges in start-up", "s", VERM, False), ("wrong-sign stress", "o", ORANGE, True)]:
        ax.plot([], [], mk, color=col, mfc=col if fill else "white", ms=5, label=lab)
    ax.set_xlabel("number of terms $k$"); ax.set_ylabel(r"relative description length ($10^3$ bits)"); ax.legend(loc="upper right")
    panel(ax, "a")
    ax = axs[0, 1]; g, s = map(np.array, d["lissajous"]["3.0"])
    ax.plot(g, s, ".", color=GREY, ms=2, label=r"data, $\gamma_0=3$")
    for k, c in [(3, BLUE), (4, VERM), (10, GREEN)]:
        cols, xi = Mk[k]["cols"], np.array(Mk[k]["xi"])
        f = lambda t, y: [sum(x * y[0] ** TERMS[c_][0] * (3.0 * np.cos(t)) ** TERMS[c_][1] for c_, x in zip(cols, xi))]
        sol = solve_ivp(f, (0, 16 * np.pi), [0.0], method="LSODA", t_eval=np.linspace(8 * np.pi, 16 * np.pi, 600), rtol=1e-7)
        ax.plot(3.0 * np.cos(sol.t), sol.y[0], color=c, lw=1.1, label=rf"learned, $k={k}$")
    ax.set_xlabel(r"$\dot{\gamma}$ (s$^{-1}$)"); ax.set_ylabel(r"$\sigma$ (Pa)"); ax.legend(loc="upper left")
    ax.set_title("training data (LAOS, 2% noise)", loc="right", fontsize=7, color=GREY); panel(ax, "b")
    ax = axs[1, 0]; gd = np.array(d["gds"])
    ax.axvspan(gd[0], 3.0, color="#f0f0f0", lw=0)
    ax.plot(gd, d["flow_true"], color=K, lw=1.8, label="Giesekus (truth)")
    for k, c in show:
        ax.plot(gd, Mk[k]["flow"], "-" if Mk[k]["monotonic"] else "--", color=c, label=rf"$k={k}$" + ("" if Mk[k]["monotonic"] else " (non-monotonic)"))
    ax.text(1.3e-2, 20, "training range", fontsize=6.5, color=GREY)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(5e-3, 60); ax.set_xlabel(r"$\dot{\gamma}$ (s$^{-1}$)"); ax.set_ylabel(r"steady $\sigma$ (Pa)")
    ax.legend(loc="lower right", fontsize=6.5); panel(ax, "c"); logminor(ax)
    ax = axs[1, 1]; t, s = d["startup_true"]["100.0"]; ax.plot(t, s, color=K, lw=1.8, label="Giesekus (truth)")
    for k, c in show:
        tt, ss = map(np.array, Mk[k]["startup"]["100.0"])
        if Mk[k]["bounded"]["100.0"]:
            ax.plot(tt, ss, color=c, label=rf"$k={k}$")
        else:
            ax.plot([], [], color=c, ls=":", label=rf"$k={k}$ (diverges)")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel(r"$t/\lambda$"); ax.set_ylabel(r"$\sigma$ (Pa)"); ax.set_ylim(-25, 100); ax.set_xlim(0, 20); ax.set_yticks([-20, 0, 20, 40])
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.50), fontsize=6.5, ncol=3, labelspacing=0.25, columnspacing=1.0, handlelength=1.5); ax.set_title(r"start-up, $\lambda\dot{\gamma}=100$ (not in training)", loc="right", fontsize=7, color="#555555")
    panel(ax, "d")
    # inset: signed steady states of each learned model at the target rate, and the one start-up reaches
    ins = ax.inset_axes([0.40, 0.62, 0.58, 0.34]); gdt = 100.0
    rows = [("truth", K, None)] + [(rf"$k={k}$", c, k) for k, c in show]
    for iy, (lab, c, k) in enumerate(rows):
        y = len(rows) - 1 - iy
        if k is None:
            ins.plot(s[-1], y, "o", color=c, ms=4, zorder=3); reached = s[-1]
        else:
            co = np.zeros(6)
            for cc, x in zip(Mk[k]["cols"], Mk[k]["xi"]): i, j = TERMS[cc]; co[i] += x * gdt ** j
            P = np.polynomial.Polynomial(co); dP = P.deriv()
            rts = [r.real for r in P.roots() if abs(r.imag) < 1e-8 * max(1, abs(r))]
            end = Mk[k]["startup"]["100.0"][1]; reached = end[-1] if (end and Mk[k]["bounded"]["100.0"]) else None
            for r in rts:
                stab = dP(r) < 0
                if abs(r) > 60:
                    ins.annotate(f"{r:.1e}".replace("e+0", r"$\times10^{") + "}$", xy=(60, y), xytext=(38, y), fontsize=6, color=c, va="center",
                                 arrowprops=dict(arrowstyle="->", color=c, lw=0.7)); continue
                ins.plot(r, y, "o", color=c, mfc=c if stab else "white", ms=4, mew=0.9, zorder=3)
            if reached is not None:
                ins.plot(reached, y, "o", mfc="none", mec=K, ms=8, mew=0.7, zorder=4)
    ins.axvline(0, color=GREY, lw=0.5); ins.set_xlim(-30, 60); ins.set_ylim(-0.7, len(rows) - 0.3)
    ins.set_yticks(range(len(rows))[::-1], [r[0] for r in rows], fontsize=6)
    for tl, (lab, c, k) in zip(ins.get_yticklabels(), rows): tl.set_color(c)
    ins.tick_params(labelsize=6, length=2, top=False); ins.set_xlabel(r"steady $\sigma$ at $\lambda\dot\gamma=100$ (Pa)", fontsize=6, labelpad=1)

    fig.tight_layout(h_pad=1.2, w_pad=2.0); save(fig, OUT("fig_certificate"))


# ------------------------------------------------------------------ Fig (discussion note): experiments of the Letter
def fig_km_exp():
    d = J("km_experiments.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.6))
    for name, c, ls, lab in [("RP only", K, "-", "one-mode Rolie-Poly (Letter's fit)"), ("RP + solvent 18 mPa s", BLUE, "--", r"same, with solvent $\eta_s=18$ mPa s")]:
        r = np.array(d[name]); a.plot(r[:, 1], r[:, 2], ls, color=c, label=lab)
    a.set_xscale("log"); a.set_ylim(0.8, 1.03); a.set_xlabel(r"$\dot{\epsilon}_{\mathrm{eff}}$ (s$^{-1}$)"); a.set_ylabel(r"$\eta_{[P1]}/\eta_{P1}$")
    a.legend(loc="lower left"); a.set_title("2 wt% PIB in paraffin oil", loc="right", fontsize=7, color=GREY); panel(a, "a"); logminor(a, "x")
    for key, c, ls, lab in [("true N1", K, "-", r"true $N_1$"), ("Laun l=0.7", ORANGE, "--", r"$N_1$ from Laun rule, $l=0.7$"), ("Laun l=2.23", VERM, "-.", r"$N_1$ from Laun rule, $l=2.23$")]:
        r = np.array(d["LDPE-like"][key]); b.plot(r[:, 1], r[:, 2], ls, color=c, label=lab)
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(0.01, 1.5); b.set_xlabel(r"$\dot{\epsilon}_{\mathrm{eff}}$ (s$^{-1}$)"); b.set_ylabel(r"$\eta_{[P1]}/\eta_{P1}$")
    b.legend(loc="lower left"); b.set_title(r"11 Giesekus modes, $10^{-3}\leq\lambda_k\leq 10^2$ s", loc="right", fontsize=7, color=GREY); panel(b, "b"); logminor(b)
    fig.tight_layout(w_pad=2.0); save(fig, OUT("fig_km_exp"))


# ------------------------------------------------------------------ Fig (discussion note): first-order solvent correction
def fig_km_firstorder():
    d = J("km_firstorder.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.7))
    styles = [("Giesekus alpha=0.3, beta=0.001", BLUE, r"Giesekus, $\beta=10^{-3}$"), ("Giesekus alpha=0.3, beta=0.01", K, r"Giesekus, $\beta=10^{-2}$"),
              ("ePTT eps=0.1, beta=0.001", ORANGE, r"PTT, $\beta=10^{-3}$"), ("ePTT eps=0.1, beta=0.01", VERM, r"PTT, $\beta=10^{-2}$")]
    for key, c, lab in styles:
        r = d[key]; g = np.array([q["gd"] for q in r]); ex = -np.array([q["exact"] for q in r]); pr = -np.array([q["pred"] for q in r])
        a.plot(g, ex, color=c, label=lab); a.plot(g, pr, "o", color=c, mfc="none", ms=3.2)
    a.plot([], [], "o", color=GREY, mfc="none", ms=3.2, label="first-order formula")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1e-6, 2); a.set_xlabel(r"$\lambda\dot{\gamma}$"); a.set_ylabel(r"$-\ln(\eta_{[P1]}/\eta_{P1})$")
    a.legend(loc="lower right"); panel(a, "a"); logminor(a)
    X, Y, C = [], [], []
    for key in d:
        for q in d[key]:
            if q["exact"] < 0 and q["pred"] < 0: X.append(-q["pred"]); Y.append(-q["exact"]); C.append(q["x"])
    sc = b.scatter(X, Y, c=np.log10(C), cmap="viridis", s=9, vmin=-4, vmax=1, edgecolors="none")
    xx = np.logspace(-7, 1, 10); b.plot(xx, xx, color=K, lw=0.8)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(1e-7, 10); b.set_ylim(1e-7, 10)
    b.set_xlabel(r"first order: $x\,\cos^2 2\chi_p\,(1+n)$"); b.set_ylabel(r"exact: $-\ln(\eta_{[P1]}/\eta_{P1})$")
    cb = fig.colorbar(sc, ax=b, pad=0.02); cb.set_label(r"$\log_{10}x$", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    panel(b, "b"); logminor(b)
    fig.tight_layout(w_pad=2.0); save(fig, OUT("fig_km_firstorder"))


# ------------------------------------------------------------------ Fig: extensions of the reconstruction (note)
def fig_km_extensions():
    d = J("km_extensions.json"); sf, sp = d["solvent_fix"], d["spectral"]
    CASES = [("Giesekus, shared alpha", BLUE, r"Giesekus, shared $\alpha$"), ("ePTT, shared eps", GREEN, r"PTT, shared $\epsilon$"),
             ("Giesekus, alpha varies 0.05-0.5", ORANGE, r"Giesekus, $\alpha_k$ = 0.05 to 0.5"), ("Two-fluid blend", VERM, "Giesekus + PTT blend")]
    fig, axs = plt.subplots(2, 3, figsize=(COL2, 4.75))
    # (a) solvent-subtracted reconstruction
    ax = axs[0, 0]
    bc = ramp(BLUES, 3)
    for fam, ls in [("Giesekus", "-"), ("FENE-P", "--")]:
        for c, b in zip(bc, [0.01, 0.1, 0.3]):
            r = sf[f"{fam}, beta={b:g}"]; ax.plot(r["e_plain"], r["r_plain"], ls, color=c, lw=1.2)
    for c, b in zip(bc, [0.01, 0.1, 0.3]): ax.plot([], [], color=c, lw=1.2, label=rf"$\beta={b:g}$")
    ax.plot([], [], "-", color=GREY, lw=1.0, label="Giesekus"); ax.plot([], [], "--", color=GREY, lw=1.0, label="FENE-P")
    for k, r in sf.items():
        ax.plot(r["e_fix"][::3], r["r_fix"][::3], "o", color=K, mfc="white", ms=2.6, mew=0.7, zorder=5)
    ax.text(1.3e-2, 1.075, "solvent subtracted: symbols, 12 cases", fontsize=6.3, va="bottom")
    ax.set_xscale("log"); ax.set_xlim(1e-2, 3e2); ax.set_ylim(0, 1.2)
    ax.set_xlabel(r"$\lambda\dot{\epsilon}_{\mathrm{eff}}$"); ax.set_ylabel(r"$\eta_{[P1]}\,/\,\eta_{P1}$")
    ax.legend(loc="lower left", fontsize=6.3, handlelength=1.6, title="total stress", title_fontsize=6.3); panel(ax, "a"); logminor(ax, "x")
    # (b) recovered universal modal functions
    ax = axs[0, 1]; e = sp["Giesekus, shared alpha"]; W = np.array(e["W"])
    for key, band, tru, c, lab in [("s", "s_band", "s_true", BLUE, r"$s=\eta_k/G_k\lambda_k$"),
                                   ("q", "q_band", "q_true", VERM, r"$q=\Psi_{1,k}/2G_k\lambda_k^2$")]:
        lo, hi = np.array(e[band]); ax.fill_between(W, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(W, e[tru], color=c, lw=1.4, label=lab)
        ax.plot(W[::22], np.array(e[key])[::22], "o", color=c, mfc="white", ms=3.0, mew=0.8)
    ax.plot([], [], "o", color=GREY, mfc="white", ms=3.0, label="recovered")
    ax.fill_between([], [], [], color=GREY, alpha=0.25, lw=0, label="2% noise, 5 to 95%")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(W[0], W[-1]); ax.set_ylim(1e-5, 2)
    ax.set_xlabel(r"$W=\lambda_k\dot{\gamma}$"); ax.set_ylabel("modal function")
    ax.legend(loc="lower left", fontsize=6.3); panel(ax, "b"); logminor(ax)
    # (c) planar viscosity of the 8-mode fluid
    ax = axs[0, 2]; EQ = np.array(e["EQ"]); ins = np.array(e["inside"]); eta0 = 1 + 0.05 / 0.95
    ax.plot(EQ, np.array(e["truth"]) / eta0, color=K, lw=1.4, label="exact")
    ep = np.array(e["e_plain"]); kp = np.array(e["r_plain"])
    # plain KM: eta_[P1] at its own rates = ratio x truth at those rates
    import km_extensions as X
    lam = np.logspace(-3, 0, 8); Gw = lam ** -0.5; Gw = Gw / np.sum(Gw * lam)
    modes = [("giesekus", dict(lam=l, eta_p=g * l, alpha=0.3)) for l, g in zip(lam, Gw)]
    ax.plot(ep, kp * X.planar_truth(modes, 0.05 / 0.95, ep) / eta0, "--", color=BLUE, lw=1.2, label="KM, total stress")
    ax.plot(EQ[ins], np.array(e["rec"])[ins] / eta0, "o", color=ORANGE, mfc="white", ms=3.4, mew=0.9, label="spectral")
    ax.plot(EQ[~ins], np.array(e["rec"])[~ins] / eta0, "o", color=GREY, mfc="white", ms=3.4, mew=0.9, label="beyond reach")
    if (~ins).any(): ax.axvspan(EQ[~ins][0] / 1.08, 60, color=GREY, alpha=0.12, lw=0)
    ax.set_xscale("log"); ax.set_xlim(8e-3, 50); ax.set_ylim(0, 8)
    ax.set_xlabel(r"$\lambda_{\max}\dot{\epsilon}$"); ax.set_ylabel(r"$\eta_{P1}\,/\,\eta_0$")
    ax.legend(loc="lower left", fontsize=6.3); panel(ax, "c"); logminor(ax, "x")
    # (d) error of the spectral reconstruction, four fluids
    ax = axs[1, 0]
    for key, c, lab in CASES:
        r = sp[key]; EQ = np.array(r["EQ"]); ins = np.array(r["inside"]); err = np.abs(np.log(np.array(r["rec"]) / np.array(r["truth"])))
        ax.plot(EQ[ins], np.maximum(err[ins], 1e-5), "-o", color=c, ms=2.4, lw=1.1, label=lab)
    ax.axhline(np.log(1.1), color=GREY, lw=0.7, ls=":"); ax.text(40, np.log(1.1) / 1.25, "10%", fontsize=6.5, color=GREY, ha="right", va="top")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(8e-3, 50); ax.set_ylim(1e-5, 30)
    ax.set_xlabel(r"$\lambda_{\max}\dot{\epsilon}$"); ax.set_ylabel(r"$|\ln(\eta_{P1}^{\mathrm{rec}}/\eta_{P1})|$")
    ax.legend(loc="upper left", fontsize=6.3); panel(ax, "d"); logminor(ax)
    # (e) same shear, different extension
    ax = axs[1, 1]
    for key, c, ls, tag in [("Two-fluid blend", VERM, "-", "blend"), ("Giesekus, alpha varies 0.05-0.5", ORANGE, "--", r"$\alpha_k$ varies")]:
        r = sp[key]; GDs = np.logspace(-2, 2.5, 30); EQ = np.array(r["EQ"]); ins = np.array(r["inside"])
        ax.plot(GDs, r["fit12_ratio"], ls, color=GREY, lw=1.0)
        ax.plot(GDs, r["fitN1_ratio"], ls, color=K, lw=1.0)
        ax.plot(EQ[ins], (np.array(r["rec"]) / np.array(r["truth"]))[ins], ls, color=c, lw=1.5, label=rf"$\eta_{{P1}}$, {tag}")
    ax.plot([], [], color=GREY, lw=1.0, label=r"$\sigma_{12}$ fit / data"); ax.plot([], [], color=K, lw=1.0, label=r"$N_1$ fit / data")
    ax.axhline(1, color=K, lw=0.5)
    ax.set_xscale("log"); ax.set_xlim(8e-3, 3.5e2); ax.set_ylim(0.7, 1.12)
    ax.set_xlabel(r"$\lambda_{\max}\dot{\gamma}$  or  $\lambda_{\max}\dot{\epsilon}$"); ax.set_ylabel("reconstructed / true")
    ax.legend(loc="lower left", fontsize=6.3); panel(ax, "e"); logminor(ax, "x")
    # (f) robustness summary
    ax = axs[1, 2]
    conds = [("clean", None, K, "o"), ("2% noise", "noise0.02_median", SKY, "s"), ("5% noise", "noise0.05_median", BLUE, "D"),
             ("fitted spectrum", "fitted_spectrum_median", ORANGE, "^")]
    for i, (key, c, lab) in enumerate(CASES):
        r = sp[key]; ins = np.array(r["inside"]); y = len(CASES) - 1 - i
        clean = np.abs(np.log(np.array(r["rec"]) / np.array(r["truth"])))
        ax.plot([np.max(clean[ins]), r["plain_maxln"]], [y, y], color=GREY, lw=0.6, zorder=1)
        for j, (cl, fld, cc, mk) in enumerate(conds):
            v = np.max(clean[ins]) if fld is None else np.max(np.array(r[fld])[ins])
            ax.plot(v, y + (j - 1.5) * 0.13, mk, color=cc, ms=3.6, mew=0.7, mfc=cc if j == 0 else "white", label=cl if i == 0 else None, zorder=3)
        ax.plot(r["plain_maxln"], y, "x", color=VERM, ms=4.5, mew=1.1, label="KM, total stress" if i == 0 else None, zorder=3)
    short = [r"shared $\alpha$", r"shared $\epsilon$", r"$\alpha_k$ varies", "blend"]
    ax.set_yticks(range(len(CASES))); ax.set_yticklabels(short[::-1], fontsize=7)
    for t, (_, c, _) in zip(ax.get_yticklabels(), CASES[::-1]): t.set_color(c)
    ax.set_xscale("log"); ax.set_xlim(3e-3, 5); ax.set_ylim(-2.3, len(CASES) - 0.4)
    ax.axhline(-0.65, color=K, lw=0.5)
    ax.set_xlabel(r"max $|\ln(\eta_{P1}^{\mathrm{rec}}/\eta_{P1})|$ within reach"); ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", ncol=2, fontsize=6.0, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
    panel(ax, "f", x=-0.36); logminor(ax, "x")
    fig.tight_layout(w_pad=1.2, h_pad=1.0); save(fig, OUT("fig_km_extensions"))


# ------------------------------------------------------------------ Concept figure: the stretch reach
def fig_reach_concept():
    from matplotlib.patches import Ellipse, Arc, FancyArrowPatch, Rectangle
    d = J("schematics.json")["reach"]
    fig = plt.figure(figsize=(COL2, 2.6))
    gsp = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 1], wspace=0.42, left=0.0, right=0.99, top=0.93, bottom=0.17)
    ax = fig.add_subplot(gsp[0]); ax.set_xlim(0, 10.2); ax.set_ylim(-1.45, 4.15); ax.set_aspect("equal", anchor="C"); ax.axis("off")
    def arrow(p, q, color=K, lw=0.9, style="-|>"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, lw=lw, color=color, shrinkA=0, shrinkB=0))
    # steady shear
    x0, x1, yb, yt = 0.25, 4.35, 0.45, 3.15
    ax.add_patch(Rectangle((x0, yb - 0.16), x1 - x0, 0.16, color="#d9d9d9", lw=0))
    ax.add_patch(Rectangle((x0, yt), x1 - x0, 0.16, color="#d9d9d9", lw=0))
    for y in (yb, yt): ax.plot([x0, x1], [y, y], color=K, lw=0.9)
    arrow((2.5, yt + 0.42), (3.75, yt + 0.42)); ax.text(3.85, yt + 0.42, r"$\dot\gamma$", ha="left", va="center", fontsize=8)
    for y in np.linspace(yb, yt, 5)[1:-1]:
        arrow((0.45, y), (0.45 + 1.2 * (y - yb) / (yt - yb), y), color=GREY, lw=0.8)
    ax.plot([0.45, 1.65], [yb, yt], color=GREY, lw=0.6, ls=":")
    cx, cy, chi = 2.85, 1.8, 22.0
    c, s_ = np.cos(np.deg2rad(chi)), np.sin(np.deg2rad(chi))
    ax.add_patch(Ellipse((cx, cy), 1.9, 0.6, angle=chi, facecolor=SKY, edgecolor=BLUE, lw=1.0))
    ax.plot([cx - 1.2 * c, cx + 1.2 * c], [cy - 1.2 * s_, cy + 1.2 * s_], color=BLUE, lw=0.8, ls="--")
    ax.plot([cx + 0.6 * s_, cx - 0.6 * s_], [cy - 0.6 * c, cy + 0.6 * c], color=BLUE, lw=0.8, ls="--")
    ax.plot([cx, cx + 1.3], [cy, cy], color=K, lw=0.6, ls=":")
    ax.add_patch(Arc((cx, cy), 2.4, 2.4, theta1=0, theta2=chi, color=K, lw=0.8))
    ax.text(cx + 1.32, cy + 0.24, r"$\chi$", fontsize=8, va="center")
    ax.text((x0 + x1) / 2, -0.25, "steady shear", ha="center", va="center", fontsize=7.5)
    # equivalence
    ax.text(5.05, cy + 0.25, r"$\equiv$", ha="center", va="center", fontsize=15)
    # steady planar extension
    ex, ey = 7.9, 1.8
    xs = np.linspace(0.16, 1.85, 80)
    for cc in (0.22, 0.62):
        for sx in (1, -1):
            for sy in (1, -1):
                yy = sy * cc / xs; m = np.abs(yy) < 1.35
                ax.plot(ex + sx * xs[m], ey + yy[m], color=GREY, lw=0.6)
    for sx in (1, -1):
        arrow((ex + sx * 1.3, ey), (ex + sx * 1.95, ey), color=GREY, lw=0.8)
        arrow((ex, ey + sx * 1.42), (ex, ey + sx * 0.92), color=GREY, lw=0.8)
    ax.add_patch(Ellipse((ex, ey), 1.9, 0.6, facecolor=SKY, edgecolor=BLUE, lw=1.0, zorder=3))
    ax.text(ex + 1.95, ey + 0.28, r"$\dot\epsilon$", fontsize=8, va="bottom", ha="right")
    ax.text(ex, -0.25, "steady planar extension", ha="center", va="center", fontsize=7.5)
    ax.text(5.1, -1.0, r"stretch rate in the principal frame: $\dot\epsilon = \frac{\dot\gamma}{2}\sin 2\chi$",
            ha="center", va="center", fontsize=7)
    fig.text(0.005, 0.965, "(a)", fontsize=9, fontweight="bold", va="center")
    # (b) the stretch rate that shear imposes
    b = fig.add_subplot(gsp[1]); gd = np.array(d["gd"])
    b.plot(gd, gd / 2, color=GREY, lw=1.0, ls="--", label=r"no rotation")
    for name, cl, lab in [("ePTT", ORANGE, "PTT"), ("Giesekus", K, "Giesekus"), ("FENE-P", BLUE, "FENE-P")]:
        b.plot(gd, d["rate"][name], color=cl, lw=1.4 if name == "Giesekus" else 1.1, label=lab)
    g = np.array(d["rate"]["Giesekus"])
    b.fill_between(gd, g, gd / 2, where=gd >= 0.3, color=GREY, alpha=0.13, lw=0)
    b.annotate("lost to\nrotation", xy=(250, 50), xytext=(8, 200), fontsize=6.5, color=GREY, ha="center", va="center",
               arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY), linespacing=1.0)
    ws = d["bars"]["Giesekus"]["shear to 100"]
    b.plot([100, 100], [1e-3, ws], color=K, lw=0.6, ls=":"); b.plot([1e-2, 100], [ws, ws], color=K, lw=0.6, ls=":")
    b.plot(100, ws, "o", color=K, ms=3.5, zorder=5)
    b.text(0.02, ws * 1.3, rf"$\mathrm{{Wi}}_s = {ws:.1f}$", fontsize=7, va="bottom")
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(1e-2, 1e3); b.set_ylim(3e-3, 1e3)
    b.set_xlabel(r"$\lambda\dot\gamma$"); b.set_ylabel(r"$\lambda\,(\dot\gamma/2)\sin 2\chi_p$")
    b.legend(loc="upper left", fontsize=6.5, handlelength=1.4); panel(b, "b", x=-0.3); logminor(b)
    # (c) the reach of training sets against a target
    cax = fig.add_subplot(gsp[2]); bars = d["bars"]["Giesekus"]
    rows = [(r"shear, $\lambda\dot\gamma \leq 1$", "shear to 1"), (r"shear, $\leq 10$", "shear to 10"),
            (r"shear, $\leq 10^2$", "shear to 100"), (r"shear, $\leq 10^3$", "shear to 1000"),
            (r"+ uniaxial, $\lambda\dot\epsilon \leq 10$", "shear to 100 + uniaxial to 10"),
            (r"+ uniaxial, $\leq 30$", "shear to 100 + uniaxial to 30")]
    cols = ramp(BLUES, 4) + [VERM, VERM]
    n = len(rows)
    for i, ((lab, key), cl) in enumerate(zip(rows, cols)):
        y = n - 1 - i; v = bars[key]
        cax.barh(y - 0.12, v - 0.1, left=0.1, height=0.42, color=cl, lw=0)
        cax.text(0.115, y + 0.28, lab, va="center", ha="left", fontsize=6.3)
        cax.text(v * 1.15, y - 0.12, f"{v:.1f}" if v < 10 else f"{v:.0f}", va="center", fontsize=6.5)
    cax.set_yticks([])
    cax.axvline(100, color=K, lw=0.9, ls="--"); cax.text(100 / 1.1, n - 0.5, r"target $\mathrm{Wi}_t$", ha="right", va="center", fontsize=6.5)
    y2 = n - 3; v2 = bars["shear to 100"]
    cax.add_patch(FancyArrowPatch((v2 * 2.7, y2 - 0.12), (100, y2 - 0.12), arrowstyle="<|-|>", mutation_scale=6, lw=0.7, color=K, shrinkA=0, shrinkB=0))
    cax.text(np.sqrt(v2 * 2.7 * 100), y2 + 0.28, rf"$\mathcal{{R}} = {100 / v2:.0f}$", ha="center", va="center", fontsize=6.5)
    cax.set_xscale("log"); cax.set_xlim(0.1, 300); cax.set_ylim(-0.6, n - 0.1)
    cax.set_xlabel(r"stretch reach $\mathrm{Wi}_s$"); panel(cax, "c", x=-0.1); logminor(cax, "x")
    save(fig, OUT("fig_reach_concept"))


# ------------------------------------------------------------------ Concept figure: the structural gain
def fig_gain_concept():
    d = J("schematics.json")["gain"]
    gs, we, G = np.array(d["gs"]), np.array(d["we"]), np.array(d["G"])
    col = {"ePTT": VERM, "lPTT": ORANGE, "FENE-P": BLUE, "ePTT+slip": PURPLE}
    lab = {"ePTT": "exponential PTT", "lPTT": "linear PTT", "FENE-P": "FENE-P", "ePTT+slip": "PTT with slip"}
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.45), gridspec_kw=dict(wspace=0.45))
    ws = d["wis"]
    def ticks(ax, vals):
        ax.set_yticks(vals); ax.set_yticklabels([f"{v:g}" for v in vals]); ax.yaxis.set_minor_formatter(plt.NullFormatter())
    # (a) training flows
    a = axs[0]
    for cv in d["curves"]:
        a.plot(gs, cv["eta"], color=col[cv["cand"]], lw=1.1, label=lab[cv["cand"]])
        a.plot(gs, cv["n1"], color=col[cv["cand"]], lw=1.1, ls="--")
    a.axhline(1, color=K, lw=0.8)
    a.plot([], [], color=GREY, lw=1.0, label=r"$\eta$ solid, $N_1$ dashed")
    a.text(1.3e-2, 1.75, r"rms misfit $\leq 0.15$ for every model" + "\n" + r"(SAOS, $\eta$, $N_1$)", fontsize=6.3, color=GREY, va="top", linespacing=1.1)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-2, 1e2); a.set_ylim(0.5, 2); ticks(a, [0.5, 0.7, 1, 1.4, 2])
    a.set_xlabel(r"$\lambda\dot\gamma$"); a.set_ylabel("fitted model / reference")
    a.legend(loc="lower left", fontsize=6.2, handlelength=1.4); a.set_title("training: rheometer data", fontsize=7.5, color=GREY)
    panel(a, "a"); logminor(a, "x")
    # (b) target flow
    b = axs[1]
    b.axvspan(ws, 1.25e2, color=GREY, alpha=0.10, lw=0)
    b.text(ws * 1.12, 1.8, "beyond\nreach", fontsize=6.5, color=GREY, va="top", linespacing=1.0)
    for cv in d["curves"]:
        b.plot(we, cv["ext"], color=col[cv["cand"]], lw=1.1)
    b.axhline(1, color=K, lw=0.8)
    lo = min(cv["ext"][-1] for cv in d["curves"])
    b.annotate("", xy=(100, lo), xytext=(100, 1.0), arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=K, mutation_scale=6, shrinkA=0, shrinkB=0))
    b.text(85, np.sqrt(lo), rf"$\times{1 / lo:.0f}$", ha="right", va="center", fontsize=7)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(we[0], 1.25e2); b.set_ylim(0.05, 2); ticks(b, [0.05, 0.1, 0.2, 0.5, 1, 2])
    b.set_xlabel(r"$\lambda\dot\epsilon$"); b.set_ylabel(r"$\eta_E$, fitted / reference")
    b.set_title("prediction: uniaxial extension", fontsize=7.5, color=GREY)
    panel(b, "b"); logminor(b, "x")
    # (c) structural gain
    c = axs[2]
    c.axvspan(ws, 1.25e2, color=GREY, alpha=0.10, lw=0)
    c.plot(we, G, "-o", color=K, ms=2.6, lw=1.2)
    c.axhline(1, color=GREY, lw=0.8, ls="--"); c.text(0.37, 1.13, "no amplification", fontsize=6.5, color=GREY, va="bottom")
    c.plot(100, G[-1], "o", color=VERM, ms=4.2, zorder=5)
    c.text(60, G[-1] * 1.05, rf"$G \approx {G[-1]:.0f}$", ha="right", va="bottom", fontsize=7, color=VERM)
    c.text(0.37, 0.42, r"$G = \max\,|\ln(\eta_E/\eta_{E,\mathrm{ref}})|\,/\,\delta$", fontsize=6.8, va="center")
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(we[0], 1.25e2); c.set_ylim(0.2, 60)
    c.set_xlabel(r"$\lambda\dot\epsilon$"); c.set_ylabel(r"structural gain $G$")
    c.set_title("amplification of the misfit", fontsize=7.5, color=GREY)
    panel(c, "c"); logminor(c)
    save(fig, OUT("fig_gain_concept"))

# The eight figures of the Perspective, in order (Figs. 1-8)
ALL = dict(km=fig_km, worked=fig_worked, reach_schematic=fig_reach_schematic, reach=results_figs.fig_reach,
           gain_schematic=fig_gain_schematic, gainmap=results_figs.fig_gainmap, artifacts=fig_artifacts,
           certificate=fig_certificate)
if __name__ == "__main__":
    os.chdir(WE)          # data files and helper modules live in worked_example/
    for n in (sys.argv[1:] or ALL):
        ALL[n](); print("made", n)
