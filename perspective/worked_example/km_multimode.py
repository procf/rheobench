import numpy as np, models as M
def shear_sum(modes, gds, eta_s):
    tot = sum(M.steady_shear(m, p, gds) for m, p in modes)
    tot[:, 0] += eta_s
    return tot
def planar_sum(modes, eds, eta_s):
    return sum(M.steady_planar(m, p, eds) for m, p in modes) + 4 * eta_s
def km(modes, gds, eta_s):
    r = shear_sum(modes, gds, eta_s); s12 = r[:, 0] * gds; N1 = r[:, 1]
    ds = np.hypot(N1, 2 * s12); ee = gds * s12 / ds
    return ee, ds / ee
gds = np.logspace(-2, 2.3, 30)
tests = {
 "Giesekus 1 mode, eta_s=0":   ([("giesekus", dict(lam=1, eta_p=1.0, eta_s=0, alpha=0.3))], 0.0),
 "Giesekus 1 mode, eta_s=0.01": ([("giesekus", dict(lam=1, eta_p=0.99, eta_s=0, alpha=0.3))], 0.01),
 "Giesekus 1 mode, eta_s=0.1": ([("giesekus", dict(lam=1, eta_p=0.9, eta_s=0, alpha=0.3))], 0.1),
 "Giesekus 2 modes (lam 1, 0.1), eta_s=0": ([("giesekus", dict(lam=1, eta_p=0.7, eta_s=0, alpha=0.3)),
                                    ("giesekus", dict(lam=0.1, eta_p=0.3, eta_s=0, alpha=0.3))], 0.0),
 "Giesekus 2 modes (lam 1, 0.01), eta_s=0": ([("giesekus", dict(lam=1, eta_p=0.7, eta_s=0, alpha=0.3)),
                                    ("giesekus", dict(lam=0.01, eta_p=0.3, eta_s=0, alpha=0.3))], 0.0),
 "ePTT 2 modes (lam 1, 0.1), eta_s=0": ([("ptt", dict(lam=1, eta_p=0.7, eta_s=0, eps=0.1)),
                                    ("ptt", dict(lam=0.1, eta_p=0.3, eta_s=0, eps=0.1))], 0.0),
}
for name, (modes, es) in tests.items():
    ee, c = km(modes, gds, es); t = planar_sum(modes, ee, es); err = np.log(c / t)
    picks = [np.argmin(np.abs(ee - x)) for x in [0.1, 0.4, 1, 3, 10]]
    print("%-42s max|err| %.3f   err at eps~0.1,0.4,1,3,10: %s" % (name, np.max(np.abs(err)), np.round(err[picks], 3)))
