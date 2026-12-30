"""Does the mesh-dependent part of the heave damping scale as a wall term rho a w h/(2H) summed over the pod?
dC/p = kappa * (gamma/a) * d(h_s/2) * L_gap * r_p * oint cos^2(psi)/H(psi) dpsi, with kappa of order one.
Geometries and dampings at 10 Hz from results_raw/gpu/beta_sweep.csv."""
import csv, os
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
R, L, Ln, Lt = 1.1554, 20.0, 2.5, 3.0
gam, a = 1.4, 343.2
rows = list(csv.DictReader(open(os.path.join(ROOT, "results_raw", "gpu", "beta_sweep.csv"))))
geo = {}
for r in rows:
    if r["derivatives"].startswith("extrap"):
        continue
    geo.setdefault(r["tag"], dict(beta=float(r["beta"]), e0=float(r["e0_m"]), h=[], C=[], K0=float(r["K0_over_p_3D_m"])))
    geo[r["tag"]]["h"].append(float(r["h0_m"]))
    geo[r["tag"]]["C"].append(float(r["C10_over_p_ms"]))
psi = np.linspace(0, 2 * np.pi, 20001)


def integral(beta, e0, power=1):
    rp = R * np.sqrt(beta)
    H = -e0 * np.cos(psi) + np.sqrt(R ** 2 - (e0 * np.sin(psi)) ** 2) - rp
    return rp * np.trapezoid(np.cos(psi) ** 2 / H ** power, psi), rp, H.min(), H.max()


print(f"{'tag':6s} {'beta':>5s} {'e0':>6s} {'r_p':>6s} {'Hmin':>6s} {'Hmax':>6s} {'I (-)':>7s}   {'dC c->m':>9s} {'kappa':>6s}   {'dC m->h':>9s} {'kappa':>6s}   slope dC/dh_s (c->m, m->h), predicted with kappa=1")
for tag, g in geo.items():
    I, rp, Hmin, Hmax = integral(g["beta"], g["e0"])
    pred_per_hs = (gam / a) * 0.5 * (L - Ln) * I            # per metre of surface cell size, gap from the throat to the end
    h = np.array(g["h"]); C = np.array(g["C"])
    s = f"{tag:6s} {g['beta']:5.2f} {g['e0']:6.3f} {rp:6.3f} {Hmin:6.3f} {Hmax:6.3f} {I:7.3f}   "
    slopes = []
    for i in range(len(h) - 1):
        dC = C[i] - C[i + 1]; dhs = 0.5 * (h[i] - h[i + 1])
        slopes.append(dC / dhs)
        s += f"{dC:9.5f} {dC / dhs / pred_per_hs:6.2f}   "
    if len(h) == 2:
        s += f"{'':9s} {'':6s}   "
    s += ", ".join(f"{x:.3f}" for x in slopes) + f"; {pred_per_hs:.3f}"
    print(s)
