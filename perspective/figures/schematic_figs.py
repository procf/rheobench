"""Conceptual schematics of the stretch reach and the structural gain (no simulation; numbers from the worked example)."""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from style import *
import os
HERE = os.path.dirname(os.path.abspath(__file__))


def _arrow(ax, p, q, color=K, lw=0.9, style="-|>", ms=7, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, **kw))


def _dumbbell(ax, c, half, ang, r=0.22, coils=7, amp=0.17):
    """Two beads joined by a spring with a fixed number of coils, so a longer spring looks more stretched."""
    u = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))]); n = np.array([-u[1], u[0]])
    c = np.array(c); p0, p1 = c - half * u, c + half * u
    t = np.linspace(0, 1, 4 * coils + 1); zz = np.zeros_like(t); zz[1:-1:2] = amp; zz[3:-1:4] = -amp
    zz[1::4] = amp; zz[3::4] = -amp; zz[0] = zz[-1] = 0
    s0, s1 = p0 + r * u, p1 - r * u
    pts = s0[None] + t[:, None] * (s1 - s0)[None] + zz[:, None] * n[None]
    ax.plot(pts[:, 0], pts[:, 1], color=BLUE, lw=0.8, zorder=4, solid_joinstyle="miter")
    for p in (p0, p1):
        ax.add_patch(Circle(p, r, facecolor=SKY, edgecolor=BLUE, lw=0.9, zorder=5))


def fig_reach_schematic():
    W, H = 20.0, 9.6
    fig = plt.figure(figsize=(COL2, COL2 * H / W))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # ---------------- (a) what the material feels
    ax.text(0.15, H - 0.2, "(a)", fontsize=9, fontweight="bold", va="top")
    # shear cell
    x0, x1, yb, yt = 1.4, 8.6, 5.75, 8.35
    for y, d in ((yb, -0.17), (yt, 0.0)):
        ax.add_patch(Rectangle((x0, y + d), x1 - x0, 0.17, color="#d9d9d9", lw=0))
        ax.plot([x0, x1], [y, y], color=K, lw=0.9)
    _arrow(ax, (5.9, yt + 0.42), (7.6, yt + 0.42)); ax.text(7.75, yt + 0.42, r"$\dot\gamma$", va="center", fontsize=8)
    for y in np.linspace(yb, yt, 5)[1:-1]:
        _arrow(ax, (1.65, y), (1.65 + 1.4 * (y - yb) / (yt - yb), y), color=GREY, lw=0.8)
    ax.plot([1.65, 3.05], [yb, yt], color=GREY, lw=0.6, ls=":")
    cx, cy = 5.6, 7.05
    _dumbbell(ax, (cx, cy), 0.95, 14)
    # rotation arrow around the dumbbell
    th = np.linspace(np.deg2rad(60), np.deg2rad(160), 40); R = 1.25
    ax.plot(cx + R * np.cos(th), cy + 0.75 * R * np.sin(th), color=VERM, lw=0.9)
    _arrow(ax, (cx + R * np.cos(th[-2]), cy + 0.75 * R * np.sin(th[-2])), (cx + R * np.cos(th[-1]) - 0.05, cy + 0.75 * R * np.sin(th[-1]) - 0.08), color=VERM, ms=6)
    ax.text(cx - 1.45, cy + 1.05, "rotation", color=VERM, fontsize=6.5, ha="right", va="center")
    ax.text((x0 + x1) / 2, H - 0.3, r"training: steady shear, $\lambda\dot\gamma = 100$", ha="center", va="top", fontsize=7.5)
    ax.text((x0 + x1) / 2, 5.05, "the microstructure rotates toward the flow\n"
            r"and is stretched only at $(\dot\gamma/2)\sin 2\chi_p$", ha="center", va="center", fontsize=6.8, linespacing=1.15)

    # orientation angle chi_p between the flow direction and the dumbbell axis
    ax.plot([cx - 1.9, cx + 1.9], [cy, cy], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ang = np.linspace(0, np.deg2rad(14), 30); Ra = 1.4
    ax.plot(cx + Ra * np.cos(ang), cy + Ra * np.sin(ang), color=K, lw=0.7)
    ax.text(cx + Ra + 0.1, cy + 0.15, r"$\chi_p$", fontsize=7.5, va="center")

    # extension: an axisymmetric element stretched along its axis and contracting equally in both transverse directions
    from matplotlib.patches import Ellipse
    ex, ey = 15.0, 7.05
    ax.add_patch(Circle((ex, ey), 0.95, facecolor="none", edgecolor=GREY, lw=0.6, ls=(0, (3, 2))))
    hl, rr, ew = 2.7, 0.5, 0.34
    ax.add_patch(Rectangle((ex - hl, ey - rr), 2 * hl, 2 * rr, facecolor="#fbe3cc", edgecolor="none", zorder=1))
    ax.plot([ex - hl, ex + hl], [ey + rr, ey + rr], color=ORANGE, lw=0.9, zorder=2)
    ax.plot([ex - hl, ex + hl], [ey - rr, ey - rr], color=ORANGE, lw=0.9, zorder=2)
    ax.add_patch(Ellipse((ex + hl, ey), ew, 2 * rr, facecolor="#fbe3cc", edgecolor=ORANGE, lw=0.9, zorder=2))
    th = np.linspace(np.pi / 2, 3 * np.pi / 2, 40)
    ax.plot(ex - hl + ew / 2 * np.cos(th), ey + rr * np.sin(th), color=ORANGE, lw=0.9, zorder=2)
    ax.plot(ex - hl - ew / 2 * np.cos(th), ey + rr * np.sin(th), color=ORANGE, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    for sx in (1, -1):
        _arrow(ax, (ex + sx * (hl + 0.25), ey), (ex + sx * (hl + 1.1), ey), color=ORANGE, lw=1.0)
        _arrow(ax, (ex + 0.9, ey + sx * 1.45), (ex + 0.9, ey + sx * (rr + 0.08)), color=ORANGE, lw=0.8)
    _arrow(ax, (ex - 0.55, ey - 1.25), (ex - 0.2, ey - rr * 0.55), color=ORANGE, lw=0.8)   # transverse arrow out of the page
    ax.text(ex + hl + 1.2, ey + 0.3, r"$\dot\epsilon$", fontsize=7.5, color=ORANGE, va="bottom", ha="center")
    ax.text(ex + 1.08, ey + 1.32, r"$-\dot\epsilon/2$", fontsize=7, color=ORANGE, va="center", ha="left")
    _dumbbell(ax, (ex, ey), 2.25, 0, coils=7)
    ax.text(ex, H - 0.3, r"target: uniaxial extension, $\lambda\dot\epsilon = 100$", ha="center", va="top", fontsize=7.5)
    ax.text(ex, 5.05, "no rotation: the microstructure is stretched\n"
            r"along the axis at the full rate $\dot\epsilon$", ha="center", va="center", fontsize=6.8, linespacing=1.15)

    # ---------------- (b) applied rate versus stretch felt
    ax.text(0.15, 4.25, "(b)", fontsize=9, fontweight="bold", va="top")
    L, Rr = 3.2, 18.6; lo, hi = -1, 3
    X = lambda w: L + (Rr - L) * (np.log10(w) - lo) / (hi - lo)
    yA, yF = 3.35, 0.95
    for y in (yA, yF):
        ax.plot([L, Rr], [y, y], color=K, lw=0.8)
        for e in range(lo, hi + 1):
            ax.plot([X(10.0 ** e)] * 2, [y, y - 0.13], color=K, lw=0.7)
            for m in range(2, 10):
                if e < hi: ax.plot([X(m * 10.0 ** e)] * 2, [y, y - 0.07], color=K, lw=0.4)
    for e in range(lo, hi + 1):
        ax.text(X(10.0 ** e), yF - 0.22, rf"$10^{{{e}}}$", ha="center", va="top", fontsize=6.5)
    ax.text(L - 0.25, yA, "rate applied\nby the flow", ha="right", va="center", fontsize=6.8, linespacing=1.1)
    ax.text(L - 0.25, yF, "stretch rate\nfelt, Wi", ha="right", va="center", fontsize=6.8, linespacing=1.1)

    ws, wt = 4.8, 100.0
    # reach bar on the felt axis
    ax.add_patch(Rectangle((X(0.1), yF), X(ws) - X(0.1), 0.34, facecolor=BLUES[3] if isinstance(BLUES, list) else SKY,
                           edgecolor="none", alpha=0.85, zorder=2))
    ax.text((X(0.1) + X(ws)) / 2, yF + 0.17, "covered by the training data", ha="center", va="center", fontsize=6.5, color="white", zorder=3)
    # extrapolation gap
    ax.add_patch(Rectangle((X(ws), yF), X(wt) - X(ws), 0.34, facecolor="none", edgecolor=VERM, hatch="////", lw=0, alpha=0.5, zorder=1))
    ax.text((X(ws) + X(wt)) / 2, yF + 0.17, "extrapolation", ha="center", va="center", fontsize=6.5, color=VERM,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=3)
    _arrow(ax, (X(ws), yF + 0.62), (X(wt), yF + 0.62), style="<|-|>", ms=6, lw=0.8)
    ax.text(X(30), yF + 0.82, r"reach ratio $\mathcal{R} = \mathrm{Wi}_t/\mathrm{Wi}_s = 21$", ha="center", va="bottom", fontsize=7)

    # markers on the applied axis
    ax.plot([X(wt)], [yA], "o", ms=4.5, color=K, zorder=5)
    ax.text(X(wt) - 0.25, yA + 0.28, r"shear, $\lambda\dot\gamma = 100$", ha="right", va="bottom", fontsize=6.8, color=BLUE)
    ax.text(X(wt) + 0.25, yA + 0.28, r"extension, $\lambda\dot\epsilon = 100$", ha="left", va="bottom", fontsize=6.8, color=ORANGE)
    # mapping arrows
    _arrow(ax, (X(wt) - 0.12, yA - 0.12), (X(ws) + 0.05, yF + 0.40), color=BLUE, lw=1.0,
           connectionstyle="arc3,rad=0.2")
    ax.text(X(4.5), (yA + yF) / 2 + 0.6, r"projected on the principal axes, $\times\frac{1}{2}\sin 2\chi_p$", ha="right", va="center", fontsize=6.8, color=BLUE)
    _arrow(ax, (X(wt) + 0.12, yA - 0.12), (X(wt) + 0.12, yF + 0.40), color=ORANGE, lw=1.0)
    ax.text(X(wt) + 0.35, (yA + yF) / 2 + 0.55, "full rate", ha="left", va="center", fontsize=6.8, color=ORANGE)
    ax.plot([X(ws)], [yF], "v", ms=5, color=BLUE, zorder=6, clip_on=False)
    ax.plot([X(wt)], [yF], "v", ms=5, color=ORANGE, zorder=6, clip_on=False)
    ax.text(X(ws), yF - 0.55, r"$\mathrm{Wi}_s = 4.8$", ha="center", va="top", fontsize=6.8, color=BLUE)
    ax.text(X(wt), yF - 0.55, r"$\mathrm{Wi}_t = 100$", ha="center", va="top", fontsize=6.8, color=ORANGE)
    save(fig, os.path.join(HERE, "fig_reach_schematic"))


def fig_gain_schematic():
    """Structural gain for the Giesekus fluid, drawn from computed responses (worked_example/gain_curves.py):
    (a) the admissible models in training, (b) the same models in uniaxial extension, (c) which added
    measurement removes which model."""
    import json
    from matplotlib.ticker import FixedLocator, FixedFormatter, LogLocator, NullFormatter
    WE = os.path.join(HERE, "..", "worked_example")
    J = lambda f: json.load(open(os.path.join(WE, f)))
    g = J("gain_curves.json"); dl = 0.15
    ws, we = np.array(g["wi_shear"]), np.array(g["wi_ext"]); ref = g["ref"]
    cols = {"ePTT": VERM, "lPTT": ORANGE, "FENE-P": BLUE, "ePTT+slip": PURPLE}
    names = {"ePTT": "exponential PTT", "lPTT": "linear PTT", "FENE-P": "FENE-P", "ePTT+slip": "exp. PTT + slip"}

    def fac(ax, ticks):
        ax.set_yscale("log"); ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs="auto", numticks=12)); ax.yaxis.set_minor_formatter(NullFormatter())

    fig = plt.figure(figsize=(COL2, 2.75))
    a = fig.add_axes([0.075, 0.15, 0.24, 0.67]); b = fig.add_axes([0.395, 0.15, 0.24, 0.67])
    c = fig.add_axes([0.80, 0.15, 0.13, 0.67])

    # (a) training: eta and N1 of each admissible model relative to the reference
    a.axhline(1, color=K, lw=1.6, zorder=4)
    for m in g["sets"]["T1"]:
        a.plot(ws, np.array(m["eta"]) / np.array(ref["eta"]), color=cols[m["cand"]], lw=1.1)
        a.plot(ws, np.array(m["N1"]) / np.array(ref["N1"]), color=cols[m["cand"]], lw=0.9, ls=(0, (3, 1.5)))
    a.set_xscale("log"); a.set_xlim(1e-2, 1e2); fac(a, [0.5, 0.7, 1, 1.5, 2]); a.set_ylim(0.5, 2)
    a.set_xlabel(r"$\lambda\dot\gamma$"); a.set_ylabel("model / reference")
    a.plot([], [], color=GREY, lw=1.1, label=r"$\eta$"); a.plot([], [], color=GREY, lw=0.9, ls=(0, (3, 1.5)), label=r"$N_1$")
    a.legend(loc="upper left", ncol=2)
    a.text(0.97, 0.05, "rms misfits 0.09 to 0.14\n(SAOS, $\\eta$, $N_1$)", transform=a.transAxes, fontsize=6.5, color=GREY, ha="right", linespacing=1.1)
    a.set_title("training", loc="right", fontsize=7, color=GREY)
    panel(a, "a", x=-0.3); logminor(a, "x")

    # (b) prediction: steady uniaxial extensional viscosity relative to the reference
    b.axhline(1, color=K, lw=1.6, zorder=4)
    vals = []
    for m in g["sets"]["T1"]:
        r = np.array(m["etaE"]) / np.array(ref["etaE"])
        b.plot(we, r, color=cols[m["cand"]], lw=1.1)
        vals.append(np.interp(np.log(100), np.log(we), r))
    b.axvline(4.8, color=K, lw=0.7, ls="--"); b.axvline(100, color=K, lw=0.7, ls=":")
    b.text(4.8, 2.05, r"$\mathrm{Wi}_s$", ha="center", va="bottom", fontsize=7)
    b.text(100, 2.05, r"$\mathrm{Wi}_t$", ha="center", va="bottom", fontsize=7)
    lo = min(vals)
    b.annotate("", xy=(140, lo), xytext=(140, 1), arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=K, mutation_scale=6, shrinkA=0, shrinkB=0))
    b.text(88, 0.33, r"$\Delta = \ln %.0f$" % (1 / lo), ha="right", va="center", fontsize=7)
    b.set_xscale("log"); b.set_xlim(0.1, 300); fac(b, [0.05, 0.1, 0.2, 0.5, 1, 2]); b.set_ylim(0.04, 2)
    b.set_xlabel(r"$\lambda\dot\epsilon$"); b.set_ylabel(r"$\eta_E$ model / reference")
    b.text(0.04, 0.05, "prediction:\nuniaxial extension", transform=b.transAxes, fontsize=6.5, color=GREY, linespacing=1.1)
    panel(b, "b", x=-0.3); logminor(b, "x")
    hs = [plt.Line2D([], [], color=K, lw=1.6)] + [plt.Line2D([], [], color=cols[k], lw=1.1) for k in cols]
    fig.legend(hs, ["Giesekus (reference)"] + [names[k] for k in cols], loc="upper center", bbox_to_anchor=(0.36, 1.0), ncol=5, fontsize=6.8, handlelength=1.6, columnspacing=1.2)

    # (c) misfit of each candidate after one added measurement; worst error at lam*edot = 100 on the right
    rows = [("standard data", "family_results.json", "T1 rheometer (SAOS + eta + N1)"),
            ("+ start-up shear", "family_results.json", "T2 + start-up shear"),
            (r"+ uniaxial, $\lambda\dot\epsilon\leq3$", "family_results.json", "T4 + uniaxial start-up (lam*edot <= 3)"),
            (r"+ $N_2$", "family_results.json", "T3 + N2"),
            (r"+ exp. shear, $\lambda\alpha=3,10$", "expshear_family_E3_S3.json", "E3 + exponential shear (lam*a = 3, 10)"),
            ("+ parallel superposition", "superposition_family.json", "P1 + PSP (Wi = 1, 10, 100)")]
    c.axvspan(0.04, dl, color=SKY, alpha=0.18, lw=0); c.axvline(dl, color=K, lw=0.7, ls="--")
    dy = {"ePTT": -0.24, "lPTT": -0.08, "FENE-P": 0.08, "ePTT+slip": 0.24}
    for i, (lab, fn, tr) in enumerate(rows):
        rs = [o for o in J(fn) if o["ref"] == "Giesekus" and o["train"] == tr]
        for o in rs:
            c.plot(o["misfit"], i + dy[o["cand"]], "o", ms=3.4, color=cols[o["cand"]],
                   mfc=cols[o["cand"]] if o["misfit"] <= dl else "white", mew=0.9)
        acc = [o for o in rs if o["misfit"] <= dl]
        txt = (r"$\times$%.0f" % np.exp(max(abs(o["err_uni"][4]) for o in acc))) if acc else "none left"
        c.text(1.04, i, txt, transform=c.get_yaxis_transform(), ha="left", va="center", fontsize=6.6)
    c.text(1.04, -0.75, "worst error\nat " + r"$\lambda\dot\epsilon=100$", transform=c.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.2, color=GREY, linespacing=1.0)
    c.set_yticks(range(len(rows))); c.set_yticklabels([r[0] for r in rows], fontsize=6.6); c.set_ylim(len(rows) - 0.5, -0.5)
    c.set_xscale("log"); c.set_xlim(0.04, 1.5)
    c.xaxis.set_major_locator(FixedLocator([0.05, 0.15, 0.5, 1.5])); c.xaxis.set_major_formatter(FixedFormatter(["0.05", "0.15", "0.5", "1.5"]))
    c.xaxis.set_minor_formatter(NullFormatter()); c.tick_params(axis="y", length=0)
    c.text(-1.12, 1.02, "(c)", transform=c.transAxes, fontsize=9, fontweight="bold", va="bottom")
    c.set_xlabel("training misfit (open: rejected)")
    save(fig, os.path.join(HERE, "fig_gain_schematic"))
