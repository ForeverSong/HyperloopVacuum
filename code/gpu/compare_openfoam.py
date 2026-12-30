"""Compare GPU runs with the OpenFOAM reference of the same case (code/gpu/ref/<level>/<case>/).

  python code/gpu/compare_openfoam.py history coarse euler_zp5 [tag]   force history, row by row
  python code/gpu/compare_openfoam.py static coarse [tag]              K/p, F0/p, drag, shock, p field
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402

FAC = 2.0                                        # half domain


def load(level, case, tag=""):
    ref = os.path.join(HERE, "ref", level, case)
    md = json.load(open(os.path.join(ref, "case.json")))
    t, F = foam_io.read_forces(os.path.join(ref, "force.dat"))
    g = np.load(os.path.join(ROOT, "results_raw", "gpu", level, case + tag, "forces.npz"))
    return md, (t, FAC * F), (g["t"], FAC * g["F"])


def window(t, y, t0, t1):
    m = (t >= t0) & (t <= t1)
    half = t[m] < 0.5 * (t0 + t1)
    return y[m].mean(), y[m][~half].mean() - y[m][half].mean()


def history(level, case, tag=""):
    md, (t, F), (tg, Fg) = load(level, case, tag)
    n = min(len(t), len(tg))
    print(f"{case}{tag}: OpenFOAM {len(t)} samples to {t[-1]:.4f} s, GPU {len(tg)} samples to {tg[-1]:.4f} s")
    rows = sorted(set(i for i in (0, 1, 2, 5, 10, 50, 100, n // 4, n // 2, 3 * n // 4, n - 1) if i < n))
    for i in rows:
        print(f"  {i:6d}  t {t[i]:.9e} / {tg[i]:.9e}   Fz {F[i, 2]:+.7e} / {Fg[i, 2]:+.7e}   "
              f"Fx {F[i, 0]:+.7e} / {Fg[i, 0]:+.7e}")
    print(f"  largest |t_GPU - t_OF| / t over the common samples: {np.max(np.abs(tg[:n] - t[:n]) / t[:n]):.2e}")
    for k, nm in ((2, "Fz"), (0, "Fx")):
        Fi = np.interp(tg[:n], t, F[:, k])
        e = np.abs(Fg[:n, k] - Fi)
        print(f"  {nm}: largest difference {e.max():.3e} N, rms {np.sqrt(np.mean(e ** 2)):.3e} N "
              f"(largest |{nm}| {np.abs(Fi).max():.3e} N)")


def shock_speed(md, locs, t, P):
    sel = (np.abs(locs[:, 1] - 0.05) < 1e-6) & (np.abs(locs[:, 2]) < 1e-6) & (locs[:, 0] < -1.5)
    order = np.argsort(-locs[sel, 0])
    xs, Q = locs[sel, 0][order], P[:, sel][:, order]
    thr = 0.5 * (md["p"] + md["state2"]["p"])
    above = Q > thr
    n = len(xs)
    idx = np.where(above.any(axis=1), n - 1 - np.argmax(above[:, ::-1], axis=1), -1)
    x_s = np.where(idx >= 0, xs[np.clip(idx, 0, n - 1)], np.nan)
    ok = np.isfinite(x_s) & (t > 0.3 * t[-1])
    return -np.polyfit(t[ok], x_s[ok], 1)[0]


def static(level, tag=""):
    res = {}
    for code in ("OpenFOAM", "GPU"):
        r = {}
        for case in ("euler_zp5", "euler_zm5"):
            md, of, gp = load(level, case, tag)
            t, F = of if code == "OpenFOAM" else gp
            t0, t1 = md["t_avg"]
            r[case] = dict(Fz=window(t, F[:, 2], t0, t1), Fx=window(t, F[:, 0], t0, t1)[0], md=md)
            ref = os.path.join(HERE, "ref", level, case)
            if code == "OpenFOAM":
                locs, tp, P = foam_io.read_probes(os.path.join(ref, "probes_p"))
            else:
                g = np.load(os.path.join(ROOT, "results_raw", "gpu", level, case + tag, "probes.npz"))
                locs, tp, P = g["locs"], g["t"], g["p"]
                locs = locs[:P.shape[1]]
            locs = locs[:P.shape[1]]
            r[case]["shock"] = shock_speed(md, locs, tp, P)
            front = np.abs(locs[:, 0] + 1.0) < 1e-6
            r[case]["p21"] = P[tp >= t0][:, front].mean() / md["p"]
        p = md["p"]
        dz = r["euler_zp5"]["md"]["zs"] - r["euler_zm5"]["md"]["zs"]
        (Fp, dp), (Fm, dm) = r["euler_zp5"]["Fz"], r["euler_zm5"]["Fz"]
        res[code] = dict(K=-(Fp - Fm) / dz / p, F0=0.5 * (Fp + Fm) / p, drag=0.5 * (r["euler_zp5"]["Fx"] + r["euler_zm5"]["Fx"]) / p,
                         drift=abs((dp - dm) / dz) / abs((Fp - Fm) / dz), Fp=Fp / p, Fm=Fm / p,
                         shock=0.5 * (r["euler_zp5"]["shock"] + r["euler_zm5"]["shock"]),
                         p21=0.5 * (r["euler_zp5"]["p21"] + r["euler_zm5"]["p21"]))
    a, b = res["OpenFOAM"], res["GPU"]
    print(f"static pair, {level} mesh, window {md['t_avg'][0]}-{md['t_avg'][1]} s")
    print(f"{'quantity':38s} {'OpenFOAM':>12s} {'GPU':>12s} {'difference':>11s}")
    for key, nm, fmt in (("K", "heave stiffness K/p (m)", "{:12.4f}"), ("Fp", "Fz/p at +5 mm (m^2)", "{:12.5f}"),
                         ("Fm", "Fz/p at -5 mm (m^2)", "{:12.5f}"), ("F0", "mean lift F0/p (m^2)", "{:12.4f}"),
                         ("drag", "drag/p (m^2)", "{:12.4f}"), ("p21", "pressure ratio at x = -1 m", "{:12.4f}"),
                         ("shock", "shock speed rel. to pod (m/s)", "{:12.2f}"), ("drift", "drift of K in the window", "{:12.2e}")):
        d = "" if key == "drift" else f"{100 * (b[key] / a[key] - 1):+10.3f}%"
        print(f"{nm:38s} {fmt.format(a[key])} {fmt.format(b[key])} {d}")
    for case in ("euler_zp5", "euler_zm5"):
        fo = os.path.join(HERE, "ref", level, case, "0.6", "p")
        fg = os.path.join(ROOT, "results_raw", "gpu", level, case + tag, "p_0.60.npy")
        if os.path.exists(fo) and os.path.exists(fg):
            po, pg = foam_io.read_internal_field(fo), np.load(fg)
            e = np.abs(pg - po) / md["p"]
            print(f"pressure field at 0.6 s, {case}: mean |dp|/p_tube {e.mean():.2e}, 99th percentile "
                  f"{np.percentile(e, 99):.2e}, largest {e.max():.2e} (p/p_tube from {po.min() / md['p']:.3f} to {po.max() / md['p']:.3f})")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "history":
        history(*sys.argv[2:])
    else:
        static(*sys.argv[2:])
