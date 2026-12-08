"""Sec. IV figure: the artifacts exam. Three classic artifacts applied to known fluids, and what an
unguarded fit infers from the contaminated data.

(a) Instrument inertia in SAOS on a combined-motor-transducer rheometer: the raw complex modulus
    G*_raw = G* - (I/b) omega^2, with I the moment of inertia and b the geometry factor.
(b) Wall slip of a Herschel-Bulkley fluid in parallel plates: gdot_app = gdot_true + 2 V_s / h with a
    slip law V_s = V0 (sigma / sigma_y)^p below and above yield; apparent flow curves at several gaps.
(c) Edge fracture of a Giesekus fluid in cone-plate: fracture starts when -N2 exceeds 2 Gamma / (3 a)
    (Tanner-Keentok); the effective wetted radius shrinks and the apparent stress drops.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, curve_fit
import sys
sys.path.insert(0, "../worked_example")

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.7,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "pdf.fonttype": 42, "mathtext.fontset": "cm"})
cmap = plt.get_cmap("viridis")


def label(ax, s):
    ax.text(0.04, 0.94, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top",
            bbox=dict(fc="white", ec="k", lw=0.6, pad=1.5))


fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5))

# ---------------- (a) inertia
ax = axs[0]
G0, lam = 10.0, 1.0       # Maxwell fluid, Pa and s
w = np.logspace(-1, 2.5, 200)
Gp = G0 * (lam * w) ** 2 / (1 + (lam * w) ** 2); Gpp = G0 * lam * w / (1 + (lam * w) ** 2)
ax.loglog(w, Gp, "k-", lw=1.2, label=r"$G'$ true"); ax.loglog(w, Gpp, "k--", lw=1.2, label=r"$G''$ true")
for k, Ib in enumerate([1e-4, 1e-3, 1e-2]):           # I/b in Pa s^2
    Gr = Gp - Ib * w ** 2
    c = cmap(0.15 + 0.3 * k)
    pos = Gr > 0
    ax.loglog(w[pos], Gr[pos], "-", c=c, lw=1.0, label=r"$G'_{\rm raw}$, $I/b=10^{%d}$" % int(np.log10(Ib)))
    wc = w[np.argmax(~pos)] if np.any(~pos) else None
    if wc is not None:
        ax.axvline(wc, c=c, lw=0.5, ls=":")
ax.set_xlabel(r"$\omega$ [rad s$^{-1}$]"); ax.set_ylabel(r"$G'$, $G''$ [Pa]"); ax.set_ylim(1e-2, 30)
ax.text(0.30, 0.10, r"$G^*_{\rm raw}=G^*-\frac{I}{b}\,\omega^2$", transform=ax.transAxes, fontsize=8)
ax.legend(frameon=False, fontsize=5.8, loc="lower right", bbox_to_anchor=(1.0, 0.18)); label(ax, "a")

# ---------------- (b) wall slip
ax = axs[1]
sy, K, n = 20.0, 5.0, 0.5            # Herschel-Bulkley: sigma = sy + K gdot^n
V0, p = 2e-4, 2.0                    # slip velocity scale (m/s) at sigma = sy, slip exponent
sig = np.logspace(np.log10(2.0), np.log10(300), 200)
gtrue = np.where(sig > sy, ((sig - sy) / K) ** (1 / n), 0.0)
ax.loglog(np.maximum(gtrue, 1e-6), sig, "k-", lw=1.2, label="true flow curve")
fits = []
for k, h in enumerate([2e-3, 1e-3, 0.5e-3]):        # gap in m
    Vs = V0 * (sig / sy) ** p
    gapp = gtrue + 2 * Vs / h
    c = cmap(0.15 + 0.3 * k)
    ax.loglog(gapp, sig, "-", c=c, lw=1.0, label=r"apparent, $h=%.1f$ mm" % (h * 1e3))
    m = gapp > 1e-1
    popt, _ = curve_fit(lambda g, a, b, e: a + b * g ** e, gapp[m], sig[m], p0=[10, 5, 0.5], maxfev=20000)
    fits.append((h, popt[0]))
ax.set_xlim(1e-2, 1e3); ax.set_ylim(2, 400)
ax.set_xlabel(r"$\dot\gamma$ [s$^{-1}$]"); ax.set_ylabel(r"$\sigma$ [Pa]")
txt = "fitted $\\sigma_y$ (true 20 Pa):\n" + "\n".join(r"$h=%.1f$ mm: %.1f Pa" % (h * 1e3, s) for h, s in fits)
ax.text(0.40, 0.08, txt, transform=ax.transAxes, fontsize=6.0)
ax.legend(frameon=False, fontsize=5.8, loc="upper left", bbox_to_anchor=(0.0, 0.88)); label(ax, "b")

# ---------------- (c) edge fracture (Tanner-Keentok onset, shrinking wetted radius)
import models as M
ax = axs[2]
P = dict(lam=1.0, eta_p=200.0, eta_s=2.0, alpha=0.3)
gd = np.logspace(-1, 2, 40)
ss = M.steady_shear("giesekus", P, gd)
s12 = ss[:, 0] * gd; N2 = ss[:, 2]
ax.loglog(gd, ss[:, 0], "k-", lw=1.2, label=r"true $\eta$")
for k, (Gam, a) in enumerate([(0.03, 0.5e-3), (0.03, 1e-3), (0.03, 2e-3)]):   # N/m, m
    Nc = 2 * Gam / (3 * a)
    # beyond onset, the fracture propagates until -N2 at the new free edge balances surface tension:
    # wetted fraction f = (Nc / -N2)^(1/2), apparent torque scales with f^3 for a cone-plate
    f = np.clip(np.sqrt(Nc / np.maximum(-N2, 1e-12)), 0, 1)
    c = cmap(0.15 + 0.3 * k)
    ax.loglog(gd, ss[:, 0] * f ** 3, "-", c=c, lw=1.0, label=r"apparent, $2\Gamma/3a=%.0f$ Pa" % Nc)
ax.set_xlabel(r"$\dot\gamma$ [s$^{-1}$]"); ax.set_ylabel(r"$\eta$ [Pa s]")
ax.text(0.05, 0.10, r"onset: $-N_2 > 2\Gamma/3a$", transform=ax.transAxes, fontsize=7)
ax.legend(frameon=False, fontsize=5.8, loc="lower left", bbox_to_anchor=(0.0, 0.18)); label(ax, "c")

fig.tight_layout(w_pad=1.0)
fig.savefig("fig_artifacts.pdf"); fig.savefig("fig_artifacts.png", dpi=220)
print("fitted yield stresses:", fits)
