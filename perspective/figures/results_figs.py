"""Redesigned results figures: stretch reach against error (fig_reach) and the structural-gain map (fig_gainmap).
Same data and the same reductions as the earlier versions; only the presentation changed."""
import json, os
import numpy as np
import matplotlib
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, LogLocator
from style import *

HERE = os.path.dirname(os.path.abspath(__file__)); WE = os.path.join(HERE, "..", "worked_example")
J = lambda name: json.load(open(os.path.join(WE, name)))
REACH_TINT = "#e3eef8"     # light blue: region covered by the training data (as in Fig. 3)
LIGHT = "#b8b8b8"


def factor_axis(ax, which, ticks):
    """Log axis labelled with plain numbers (factors), not powers of ten."""
    a = getattr(ax, which + "axis")
    a.set_major_locator(FixedLocator(ticks)); a.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    a.set_minor_locator(LogLocator(base=10, subs="auto", numticks=12)); a.set_minor_formatter(NullFormatter())


def clean(ax):
    ax.tick_params(which="both", top=False, right=False)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)


def fig_reach():
    d = J("reach.json"); WT = np.array(d["targets"])

    def worst(ref, t):
        acc = [o for o in d["fits"] if o["ref"] == ref and o["train"] == t and o["misfit"] <= 0.15]
        return np.exp(np.nanmax([np.abs(o["err"]) for o in acc], axis=0)) if acc else None

    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.95), gridspec_kw=dict(wspace=0.32))
    # ---------------- (a)
    sets = [("shear to 1", r"$\lambda\dot\gamma \leq 1$"), ("shear to 10", r"$\lambda\dot\gamma \leq 10$"),
            ("shear to 100", r"$\lambda\dot\gamma \leq 10^2$"), ("shear to 1000", r"$\lambda\dot\gamma \leq 10^3$"),
            ("shear to 100 + uniaxial to 10", r"+ uniaxial, $\lambda\dot\epsilon \leq 10$")]
    cs = ramp(BLUES, 4) + [VERM]
    a.axhline(2, color=LIGHT, lw=0.6, ls=(0, (4, 3)), zorder=0)
    a.text(0.33, 2.08, "factor of 2", fontsize=6.3, color=GREY, va="bottom")
    for (t, lab), c in zip(sets, cs):
        R = d["reach"]["Giesekus"][t]; w = worst("Giesekus", t)
        a.plot(WT, w, "-", color=c, lw=1.4, zorder=3)
        a.plot(WT, w, "o", color=c, ms=3.0, mec="white", mew=0.5, zorder=4)
        a.plot([R], [1.0], marker="^", color=c, ms=5.5, mec="white", mew=0.5, clip_on=False, zorder=5)
        n = len({o["cand"] for o in d["fits"] if o["ref"] == "Giesekus" and o["train"] == t and o["misfit"] <= 0.15})
        a.plot([], [], "-o", color=c, ms=3.0, mec="white", mew=0.5, label=lab + rf"   ($\mathrm{{Wi}}_s = {R:.2g}$, $n = {n}$)")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.3, 400); a.set_ylim(1, 25)
    factor_axis(a, "y", [1, 1.5, 2, 3, 5, 10, 20]); logminor(a, "x")
    a.set_xlabel(r"target $\mathrm{Wi}_t = \lambda\dot\epsilon$ (uniaxial)"); a.set_ylabel("worst-case error factor")
    leg = a.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.22), title="training data (Giesekus reference); $n$: candidate forms within the cutoff",
                   title_fontsize=6.5, fontsize=6.3, ncol=2, columnspacing=0.8, handlelength=1.4, borderaxespad=0.0, alignment="left")
    a.text(0.03, 0.97, r"$\blacktriangle$ stretch reach $\mathrm{Wi}_s$ of each set", transform=a.transAxes, ha="left",
           va="top", linespacing=1.1, fontsize=6.3, color=GREY)
    clean(a); panel(a, "a", x=-0.17)

    # ---------------- (b)
    X, Y, E, RJ = [], [], [], []
    for ref in ("Giesekus", "FENE-P", "ePTT"):
        for t, R in d["reach"][ref].items():
            w = worst(ref, t)
            if w is None:
                RJ.append(WT / R); continue
            X += list(WT / R); Y += list(w); E += ["uniaxial" in t] * len(w)
    X, Y, E = np.array(X), np.array(Y), np.array(E); ok = np.isfinite(Y)
    b.axvspan(1e-2, 1, color=REACH_TINT, lw=0, zorder=0)
    b.text(0.88, 0.975, "within reach", transform=matplotlib.transforms.blended_transform_factory(b.transData, b.transAxes), fontsize=6.8, color=BLUE, ha="right", va="top")
    b.text(1.14, 0.975, "beyond reach", transform=matplotlib.transforms.blended_transform_factory(b.transData, b.transAxes), fontsize=6.8, color=GREY, ha="left", va="top")
    b.scatter(X[ok & ~E], Y[ok & ~E], s=10, marker="o", facecolor="none", edgecolor="#9a9a9a", lw=0.6, zorder=2, label="shear only")
    b.scatter(X[ok & E], Y[ok & E], s=13, marker="^", facecolor=VERM, edgecolor="white", lw=0.3, alpha=0.9, zorder=3, label="shear + uniaxial")
    edges = np.logspace(-2, 3.5, 12)
    for sel, col, lab, band in [(~E, K, "median, shear only", True), (E, VERM, "median, shear + uniaxial", False)]:
        cen, med, q1, q3 = [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = ok & sel & (X >= lo) & (X < hi)
            if m.sum() >= 3:
                cen.append(np.sqrt(lo * hi)); med.append(np.median(Y[m])); q1.append(np.percentile(Y[m], 25)); q3.append(np.percentile(Y[m], 75))
        if band: b.fill_between(cen, q1, q3, color=K, alpha=0.10, lw=0, zorder=1, label="IQR, shear only")
        b.plot(cen, med, color=col, lw=1.6, zorder=4, label=lab)
    m = ok & ~E & (X > 1); p = np.polyfit(np.log(X[m]), np.log(Y[m]), 1)
    xx = np.logspace(0, 3.4, 20)
    b.plot(xx, np.exp(p[1]) * xx ** p[0], color=BLUE, lw=1.0, ls=(0, (5, 2.5)), zorder=4, label=rf"fit, shear only, $\mathcal{{R}}>1$: $\propto\mathcal{{R}}^{{{p[0]:.2f}}}$")
    print("Fig4b fit (shear only, R>1):", p[0], m.sum())
    b.plot([1, 1], [1, 100], color=K, lw=0.6, ls=":", zorder=1)
    # training sets that reject every incorrect candidate form (no admissible alternative), at a factor of 1
    xr = np.concatenate(RJ) if RJ else np.array([])
    # sets with no surviving alternative have no worst-case error: show them in a strip above the axis, not at 1
    st = b.inset_axes([0, 1.03, 1, 0.09], sharex=b)
    st.plot(xr, np.zeros_like(xr), "D", color=GREEN, ms=3.2, mec="white", mew=0.4, zorder=6)
    st.set_ylim(-1, 1); st.set_yticks([]); st.set_facecolor("#f4f4f4")
    st.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    for sp in st.spines.values(): sp.set_visible(False)
    st.text(0.985, 0.5, "no alternative left", transform=st.transAxes, fontsize=6.3, color=GREEN, va="center", ha="right")
    b.plot([], [], "D", color=GREEN, ms=3.2, mec="white", mew=0.4, ls="", label="no alternative left (strip above)")
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(1e-2, 3e3); b.set_ylim(1, 100)
    factor_axis(b, "y", [1, 3, 10, 30, 100]); logminor(b, "x")
    b.set_xlabel(r"reach ratio $\mathcal{R} = \mathrm{Wi}_t/\mathrm{Wi}_s$"); b.set_ylabel("worst-case error factor")
    h, l = b.get_legend_handles_labels(); order = [l.index(x) for x in ("shear only", "shear + uniaxial", "median, shear only", "IQR, shear only", "median, shear + uniaxial")] + [i for i, x in enumerate(l) if x.startswith("fit")] + [l.index("no alternative left (strip above)")]
    b.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", bbox_to_anchor=(-0.02, -0.22), ncol=2, columnspacing=0.8, title="training data", title_fontsize=6.5, alignment="left", fontsize=6.3, handlelength=1.6, borderaxespad=0.1)
    clean(b); panel(b, "b", x=-0.17)
    save(fig, os.path.join(HERE, "fig_reach"))


def fig_gainmap():
    g = J("gainmap.json"); fam = J("family_results.json")
    s = np.array(g["s"]); wi = np.array(g["wis"]); F = np.exp(np.nanmax(np.array([g["grid"][r] for r in g["grid"]]), axis=0))
    o = np.argsort(s); s = s[o]; F = F[:, o]
    fig = plt.figure(figsize=(COL1, 4.9))
    ax = fig.add_axes([0.17, 0.555, 0.62, 0.39]); cax = fig.add_axes([0.82, 0.555, 0.03, 0.39])
    bx = fig.add_axes([0.17, 0.085, 0.78, 0.33])
    # ---------------- (a)
    lev = [1, 1.25, 1.5, 2, 3, 5, 10, 20, 40]
    cmap = matplotlib.colormaps["YlOrRd"]
    cols = [cmap(x) for x in np.linspace(0.0, 0.8, len(lev) - 1)]
    cm = matplotlib.colors.ListedColormap(cols); norm = matplotlib.colors.BoundaryNorm(lev, cm.N)
    cf = ax.contourf(s, wi, np.clip(F, 1, 39.9), levels=lev, cmap=cm, norm=norm)
    cs_ = ax.contour(s, wi, F, levels=[2, 5, 10], colors=K, linewidths=0.6)
    ax.clabel(cs_, fmt=lambda v: rf"{v:g}$\times$", fontsize=6.3, inline=True, inline_spacing=3,
              manual=[(0.6, 2.3), (0.6, 10.0), (0.6, 31.0)])
    for y in (3.9, 12.1): ax.axhline(y, color=BLUE, lw=0.8, ls=(0, (4, 2)))
    ax.text(-0.96, 6.9, "stretch reach of the\nshear training data", fontsize=6.3, color=BLUE, va="center", linespacing=1.05)
    ax.set_yscale("log"); ax.set_xlim(-1, 1); ax.set_ylim(wi[0], wi[-1]); logminor(ax, "y")
    ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_xticklabels(["$-1$\nequibiaxial", "", "0\nplanar", "", "1\nuniaxial"], fontsize=6.8)
    for t, h in zip(ax.get_xticklabels(), ("left", "center", "center", "center", "right")): t.set_horizontalalignment(h)
    ax.set_xlabel(r"flow type, $s$*", labelpad=3); ax.set_ylabel(r"$\mathrm{Wi} = \lambda\dot\epsilon_1$")
    ax.tick_params(which="both", top=False, right=False)
    cb = fig.colorbar(cf, cax=cax, ticks=[1, 1.5, 2, 3, 5, 10, 20, 40], spacing="uniform")
    cb.ax.set_yticklabels(["1", "1.5", "2", "3", "5", "10", "20", "40"]); cb.ax.tick_params(labelsize=6.5, length=2, width=0.6)
    cb.set_label("worst-case error factor", fontsize=7); cb.outline.set_linewidth(0.6)
    panel(ax, "a", x=-0.27, y=1.03)
    # ---------------- (b)
    WE_T = np.array([1, 3, 10, 30, 100.0])
    sets = [("T1 rheometer (SAOS + eta + N1)", r"SAOS, $\eta$, $N_1$", K, "-", "o"),
            ("T2 + start-up shear", "+ start-up shear", GREY, "-", "s"),
            ("T3 + N2", r"+ $N_2$", BLUE, "-", "D"),
            ("T4 + uniaxial start-up (lam*edot <= 3)", r"+ uniaxial, $\lambda\dot\epsilon \leq 3$", VERM, "-", "^"),
            ("T5 + flow cell (planar mixed flows)", "+ planar mixed flow", ORANGE, "-", "v")]
    bx.axvspan(0.8, 3.85, color=REACH_TINT, lw=0, zorder=0)
    bx.text(0.86, 80, "within the stretch\nreach of the shear\ndata, all fluids", fontsize=6.3, color=BLUE, va="top", linespacing=1.05)
    # Candidate classes exclude the reference's own class. For the FENE-P reference they also exclude the
    # linear PTT model: in steady homogeneous flow, lPTT with eps = 1/b obeys the same equations as FENE-P
    # (fitted to the FENE-P fluid it returns eps = 0.020 = 1/b with zero misfit and zero error), so it is the
    # reference in disguise, not a competitor. It never sets the worst case; the curves are identical with it.
    for t, lab, c, ls, mk in sets:
        worst = np.zeros(WE_T.size)
        for r in ["Giesekus", "FENE-P", "ePTT"]:
            for o_ in fam:
                if o_["ref"] == r and o_["train"] == t and o_["misfit"] <= 0.15 and not (r == "FENE-P" and o_["cand"] == "lPTT"):
                    worst = np.maximum(worst, np.abs(o_["err_uni"]))
        bx.plot(WE_T, np.exp(worst), ls, color=c, lw=1.2 if c != K else 1.6, marker=mk, ms=3.6, mec="white", mew=0.5, label=lab, zorder=3)
    bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(0.8, 130); bx.set_ylim(1, 100)
    factor_axis(bx, "y", [1, 2, 5, 10, 20, 50, 100]); factor_axis(bx, "x", [1, 3, 10, 30, 100])
    bx.set_xlabel(r"target uniaxial $\lambda\dot\epsilon$"); bx.set_ylabel("worst-case error factor")
    bx.legend(loc="upper left", bbox_to_anchor=(0.36, 1.0), title="training data", title_fontsize=6.8, fontsize=6.5,
              handlelength=1.6, borderaxespad=0.1, alignment="left", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    clean(bx); panel(bx, "b", x=-0.2, y=1.03)
    save(fig, os.path.join(HERE, "fig_gainmap"))


def fig_protocols():
    """What each kind of training data adds, for the three reference fluids at lam*edot = 100.
    (a) Worst-case error in eta_E among the alternative forms that survive the 0.15 cutoff; sets that reject
    every alternative have no surviving model and are shown in a separate column, not on the error axis.
    (b) Number of alternative forms that survive, out of those fitted. Same family, cutoff, and exclusions as Figs. 4 and 6."""
    fam = J("family_results.json") + J("expshear_family_E1_E2.json") + J("expshear_family_E3_S3.json") + J("superposition_family.json")
    cons = J("superposition_family_cons.json")
    skipped = [o for o in J("superposition_skipped.json") if "misfit" in o]   # fits that converged but whose extension failed
    rows = [("standard rheometer data", None),
            (r"SAOS, $\eta$, $N_1$ ($\lambda\dot\gamma\leq10^2$)", ("T1 rheometer (SAOS + eta + N1)", fam)),
            ("more stretch", None),
            (r"steady shear only, to $\lambda\dot\gamma=10^3$", ("S3 control: steady shear to Wi = 1000", fam)),
            ("another flow type", None),
            (r"+ uniaxial start-up ($\lambda\dot\epsilon\leq3$)", ("T4 + uniaxial start-up (lam*edot <= 3)", fam)),
            (r"+ planar mixed flows", ("T5 + flow cell (planar mixed flows)", fam)),
            ("another stress component", None),
            (r"+ $N_2$", ("T3 + N2", fam)),
            ("richer deformation history", None),
            (r"+ start-up shear", ("T2 + start-up shear", fam)),
            (r"+ exponential shear, $\lambda\alpha\leq1$", ("E2 + exponential shear (lam*a = 0.1, 0.3, 1)", fam)),
            (r"+ exponential shear, $\lambda\alpha=3, 10$", ("E3 + exponential shear (lam*a = 3, 10)", fam)),
            (r"+ orthogonal superposition", ("O1 + OSP (Wi = 1, 10, 100)", fam)),
            (r"+ parallel superposition", ("P1 + PSP (Wi = 1, 10, 100)", fam)),
            (r"+ parallel superposition, small moduli down-weighted", ("P1 + PSP (Wi = 1, 10, 100)", cons))]
    refs = [("Giesekus", BLUE, "o", -0.22), ("FENE-P", ORANGE, "s", 0.0), ("ePTT", VERM, "^", 0.22)]
    fig = plt.figure(figsize=(COL2, 3.6))
    a = fig.add_axes([0.335, 0.11, 0.36, 0.78]); nn = fig.add_axes([0.705, 0.11, 0.06, 0.78], sharey=a)
    b = fig.add_axes([0.80, 0.11, 0.17, 0.78], sharey=a)
    y, ticks, labs, heads = 0.0, [], [], []
    for lab, spec in rows:
        if spec is None:
            y -= 0.35; heads.append((y, lab)); y -= 0.75
            continue
        train, src = spec
        for ref, c, mk, dy in refs:
            alt = [o for o in src + (skipped if src is fam else []) if o["ref"] == ref and o["train"] == train
                   and o["cand"] != ref and not (ref == "FENE-P" and o["cand"] == "lPTT")]
            seen = {}
            for o in alt:   # one entry per candidate form (a skipped record duplicates a failed fit)
                seen[o["cand"]] = min(seen.get(o["cand"], 9.9), o["misfit"])
            acc = [o for o in alt if o["misfit"] <= 0.15 and "err_uni" in o]
            if acc:
                a.plot(np.exp(max(abs(o["err_uni"][4]) for o in acc)), y + dy, mk, color=c, ms=4.6, mec="white", mew=0.4, zorder=3)
            else:
                nn.plot(dy, y + dy, mk, color=c, mfc="white", ms=4.6, mew=1.0, zorder=3)
            nsurv, ntest = sum(v <= 0.15 for v in seen.values()), len(seen)
            bx = {"Giesekus": 0, "FENE-P": 1, "ePTT": 2}[ref]
            b.text(bx, y, f"{nsurv}/{ntest}", color=c, ha="center", va="center", fontsize=7.2,
                   fontweight="bold" if nsurv == 0 else "normal")
        ticks.append(y); labs.append(lab); y -= 1.0
    for ax in (a, nn, b):
        for yy, _ in heads:
            ax.axhline(yy - 0.2, color="#e6e6e6", lw=0.6, zorder=0)
    for yy, lab in heads:
        a.text(-0.012, yy, lab, transform=matplotlib.transforms.blended_transform_factory(a.transAxes, a.transData),
               fontsize=7, color=GREY, style="italic", va="center", ha="right")
    a.set_yticks(ticks); a.set_yticklabels(labs, fontsize=7.2); a.set_ylim(y + 0.45, 0.1)
    a.set_xscale("log"); a.set_xlim(1, 30); factor_axis(a, "x", [1, 2, 3, 5, 10, 20, 30])
    a.axvline(2, color="#cccccc", lw=0.6, ls=(0, (4, 3)), zorder=0)
    a.set_xlabel(r"worst-case error in $\eta_E$ at $\lambda\dot\epsilon=100$ (surviving alternatives)")
    a.tick_params(axis="y", length=0); clean(a); panel(a, "a", x=-0.02, y=1.015)
    nn.set_xlim(-0.5, 0.5); nn.set_xticks([]); nn.tick_params(axis="y", left=False, right=False, labelleft=False)
    for sp in ("top", "right", "left"): nn.spines[sp].set_visible(False)
    nn.set_xlabel("none\nleft", fontsize=7, labelpad=4, linespacing=1.0); nn.set_facecolor("#f6f6f6")
    b.set_xlim(-0.6, 2.6); b.set_xticks([0, 1, 2]); b.tick_params(axis="both", length=0, labelleft=False, right=False)
    b.set_xticklabels([]); b.set_xlabel("surviving / fitted")
    for sp in ("top", "right", "left", "bottom"): b.spines[sp].set_visible(False)
    for bx, (_, c, mk, _) in enumerate(refs):
        b.plot(bx, 0.05, mk, color=c, ms=4.6, mec="white", mew=0.4, clip_on=False)
    panel(b, "b", x=0.0, y=1.015)
    hs = [plt.Line2D([], [], ls="", marker=mk, color=c, ms=4.6, mec="white", mew=0.4) for _, c, mk, _ in refs]
    fig.legend(hs, [r + " reference" for r, *_ in refs], loc="upper center", bbox_to_anchor=(0.6, 1.0), ncol=3, fontsize=7.2, columnspacing=1.6, handletextpad=0.3)
    save(fig, os.path.join(HERE, "fig_protocols"))
