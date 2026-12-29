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
    fig = plt.figure(figsize=(COL2, 2.55))
    a = fig.add_axes([0.06, 0.14, 0.53, 0.76])
    # ---------------- (a) the fan
    rng = np.random.default_rng(3)
    xr, xt, dl = 5.0, 9.2, 0.22
    x = np.linspace(0, 10, 400)
    a.axhline(0, color=K, lw=1.6, zorder=4)
    a.fill_between(x[x <= xr], -dl, dl, color=SKY, alpha=0.35, lw=0)
    cols = [VERM, ORANGE, BLUE, PURPLE]; amps = [-1.05, -0.45, 0.35, 0.75]; ph = [0.3, 1.7, 3.1, 4.4]
    curves = []
    for cl, A, p in zip(cols, amps, ph):
        y = 0.75 * dl * np.sin(1.1 * x + p) * np.exp(-0.08 * x) + A * np.clip(x - xr, 0, None) ** 1.5 / 6.0
        curves.append(y); a.plot(x, y, color=cl, lw=1.1, zorder=3)
    C = np.array(curves); m = x >= xr
    a.fill_between(x[m], C.min(0)[m], C.max(0)[m], color=ORANGE, alpha=0.12, lw=0)
    xd = np.linspace(0.5, 4.6, 9); yd = rng.normal(0, 0.05, xd.size)
    a.errorbar(xd, yd, yerr=dl * 0.6, fmt="o", ms=3.2, color=GREY, mfc="white", mew=0.9, lw=0.7, capsize=0, zorder=5)
    a.axvline(xr, color=K, lw=0.7, ls="--"); a.axvline(xt, color=K, lw=0.7, ls=":")
    a.text(xr - 0.12, 2.05, r"stretch reach $\mathrm{Wi}_s$", ha="right", va="top", fontsize=6.8)
    a.text(xt - 0.12, 2.05, r"target $\mathrm{Wi}_t$", ha="right", va="top", fontsize=6.8)
    # delta and Delta
    _arrow(a, (2.55, -dl), (2.55, dl), style="<|-|>", ms=5, lw=0.7)
    a.text(2.75, -0.55, r"misfit $\delta$", ha="center", va="top", fontsize=7)
    yl, yh = C.min(0)[np.argmin(abs(x - xt))], C.max(0)[np.argmin(abs(x - xt))]
    _arrow(a, (xt + 0.35, yl), (xt + 0.35, yh), style="<|-|>", ms=6, lw=0.9)
    a.text(xt + 0.5, 0.25, r"$\Delta$", ha="left", va="center", fontsize=9)
    a.text(0.25, 1.55, "training: every admissible\nmodel fits the data to within $\\delta$", fontsize=6.8, va="center", linespacing=1.15)
    a.text(7.1, -1.85, "prediction: the same models\ndisagree by $\\Delta$", fontsize=6.8, ha="center", va="center", linespacing=1.15)
    a.set_xlim(0, 10.6); a.set_ylim(-2.25, 2.15); a.set_xticks([]); a.set_yticks([])
    a.set_xlabel(r"stretch rate felt by the microstructure, Wi $\rightarrow$")
    a.set_ylabel(r"$\ln$(model / truth)")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    a.text(-0.1, 1.04, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")

    # ---------------- (b) the amplifier
    b = fig.add_axes([0.62, 0.05, 0.38, 0.9]); b.set_xlim(0, 10); b.set_ylim(0, 8.4); b.axis("off")
    b.text(0.0, 8.35, "(b)", fontsize=9, fontweight="bold", va="top")
    tri = Polygon([[3.7, 2.4], [3.7, 6.0], [6.4, 4.2]], closed=True, facecolor="#f2f2f2", edgecolor=K, lw=1.0)
    b.add_patch(tri); b.text(4.55, 4.2, r"$\mathcal{A}$", fontsize=11, ha="center", va="center")
    t = np.linspace(0, 1, 200)
    b.plot(0.6 + 2.8 * t, 4.2 + 0.18 * np.sin(2 * np.pi * 3 * t), color=BLUE, lw=1.0)
    b.plot([3.4, 3.7], [4.2, 4.2], color=K, lw=0.8); b.plot([6.4, 6.7], [4.2, 4.2], color=K, lw=0.8)
    b.plot(6.7 + 3.0 * t, 4.2 + 1.55 * np.sin(2 * np.pi * 3 * t), color=VERM, lw=1.0)
    b.text(2.0, 3.35, "tolerance in\ntraining, $\\delta$", ha="center", va="top", fontsize=6.8, color=BLUE, linespacing=1.1)
    b.text(8.2, 2.25, "spread in\nprediction, $\\Delta$", ha="center", va="top", fontsize=6.8, color=VERM, linespacing=1.1)
    b.text(5.0, 7.4, r"structural gain $\mathcal{A} = \Delta/\delta$", ha="center", va="center", fontsize=8)
    b.text(5.0, 1.0, "Giesekus fluid, rheometer data, $\\lambda\\dot\\epsilon = 100$:\n"
           r"$\delta = 0.15,\ \ \Delta = \ln 11 = 2.4,\ \ \mathcal{A} \approx 16$", ha="center", va="center", fontsize=6.8, linespacing=1.25)
    save(fig, os.path.join(HERE, "fig_gain_schematic"))
