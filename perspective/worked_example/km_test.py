import numpy as np, models as M
cases = {
 "UCM (eta_s=0)":               ("maxwell",  dict(lam=1, eta_p=1.0, eta_s=0.0)),
 "Giesekus a=0.3":      ("giesekus", dict(lam=1, eta_p=1.0, eta_s=0.0, alpha=0.3)),
 "linear PTT e=0.1":    ("lptt",     dict(lam=1, eta_p=1.0, eta_s=0.0, eps=0.1)),
 "exp PTT e=0.1":       ("ptt",      dict(lam=1, eta_p=1.0, eta_s=0.0, eps=0.1)),
 "FENE-CR b=100":       ("fenecr",   dict(lam=1, eta_p=1.0, eta_s=0.0, b=100.0)),
 "Johnson-Segalman a=0.8": ("maxwell", dict(lam=1, eta_p=1.0, eta_s=0.0, slip=0.8)),
 "Johnson-Segalman a=0.5": ("maxwell", dict(lam=1, eta_p=1.0, eta_s=0.0, slip=0.5)),
 "Corotational Maxwell":   ("maxwell", dict(lam=1, eta_p=1.0, eta_s=0.0, slip=0.0)),
 "Giesekus + JS slip a=0.7": ("giesekus", dict(lam=1, eta_p=1.0, eta_s=0.0, alpha=0.3, slip=0.7)),
}
gds = np.logspace(-2, 2.3, 30)
print("%-28s %8s %10s  %s" % ("model", "max|err|", "at eps_eff", "err at eps_eff ~ 0.1, 0.4, 1, 3"))
for name, (m, p) in cases.items():
    try:
        ee, km = M.king_mckinley(m, p, gds)
        true = M.steady_planar(m, p, ee)
        err = np.log(km / true)
        ok = np.isfinite(err)
        i = np.nanargmax(np.abs(np.where(ok, err, 0)))
        picks = [np.argmin(np.abs(ee - x)) for x in [0.1, 0.4, 1, 3]]
        print("%-28s %8.3f %10.3f  %s" % (name, abs(err[i]), ee[i], np.round(err[picks], 3)))
    except Exception as ex:
        print(name, "failed:", ex)
