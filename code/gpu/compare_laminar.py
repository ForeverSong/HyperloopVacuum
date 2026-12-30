"""Laminar static pair of the GPU solver (lam_zp5, lam_zm5) against OpenFOAM (lamM_zp5, lamM_zm5).

  python code/gpu/compare_laminar.py [level]

Whole force history (pressure and viscous part, as the forces function object of OpenFOAM defines them),
window averages (stiffness, lift, drag, pressure ratio ahead of the nose, shock speed) and the pressure
field at 0.6 s. The Euler pair of the same mesh is listed next to it. Reference data:
code/gpu/ref/<level>/lamM_*/ (bash code/gpu/fetch_ref_laminar.sh <level>).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
import compare_openfoam as cst                   # noqa: E402

FAC = 2.0
PAIRS = (("lam_zp5", "lamM_zp5"), ("lam_zm5", "lamM_zm5"))


def read_force_parts(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append([float(v) for v in line.replace("(", " ").replace(")", " ").split()])
    a = np.array(rows)
    return a[:, 0], FAC * a[:, 4:7], FAC * a[:, 7:10]


def gpu_force_parts(level, case):
    g = np.load(os.path.join(ROOT, "results_raw", "gpu", level, case, "forces.npz"))
    Fv = FAC * g["Fv"] if "Fv" in g.files else np.zeros_like(g["F"])
    return g["t"], FAC * g["F"], Fv


def history(level):
    for cg, co in PAIRS:
        t, Fp, Fv = read_force_parts(os.path.join(HERE, "ref", level, co, "force.dat"))
        tg, Gp, Gv = gpu_force_parts(level, cg)
        n = min(len(t), len(tg))
        same = np.max(np.abs(tg[:n] - t[:n]) / t[:n])
        print(f"{cg}: OpenFOAM {len(t)} rows to {t[-1]:.6f} s, GPU {len(tg)} rows to {tg[-1]:.6f} s; "
              f"largest |t_GPU - t_OF| / t {same:.1e}")
        for nm, A, B, k in (("pressure Fz", Fp, Gp, 2), ("pressure Fx", Fp, Gp, 0),
                            ("viscous  Fz", Fv, Gv, 2), ("viscous  Fx", Fv, Gv, 0)):
            ref = np.interp(tg[:n], t, A[:, k])
            e = np.abs(B[:n, k] - ref)
            m = tg[:n] >= 0.5
            print(f"   {nm}: largest difference {e.max():.3e} N (at t = {tg[np.argmax(e)]:.4f} s), rms {np.sqrt(np.mean(e ** 2)):.3e} N, "
                  f"rms over 0.5-0.6 s {np.sqrt(np.mean(e[m] ** 2)):.3e} N; largest |value| {np.abs(ref).max():.3e} N")


def pair(level, code):
    """Window averages of one code ('OpenFOAM', 'GPU' or 'Euler' = GPU Euler pair of the same mesh)."""
    r = {}
    names = {"OpenFOAM": ("lamM_zp5", "lamM_zm5"), "GPU": ("lam_zp5", "lam_zm5"), "Euler": ("euler_zp5", "euler_zm5")}[code]
    for key, case in zip(("p", "m"), names):
        mdc = "lam_z" + key + "5" if code != "Euler" else case
        md = json.load(open(os.path.join(HERE, "ref", level, mdc, "case.json")))
        if code == "OpenFOAM":
            t, Fp, Fv = read_force_parts(os.path.join(HERE, "ref", level, case, "force.dat"))
            locs, tp, P = foam_io.read_probes(os.path.join(HERE, "ref", level, case, "probes_p"))
        else:
            t, Fp, Fv = gpu_force_parts(level, case)
            q = np.load(os.path.join(ROOT, "results_raw", "gpu", level, case, "probes.npz"))
            locs, tp, P = q["locs"], q["t"], q["p"]
        locs = locs[:P.shape[1]]
        t0, t1 = md["t_avg"]
        w = lambda y: cst.window(t, y, t0, t1)
        front = np.abs(locs[:, 0] + 1.0) < 1e-6
        r[key] = dict(md=md, Fz=w(Fp[:, 2] + Fv[:, 2]), Fzp=w(Fp[:, 2])[0], Fzv=w(Fv[:, 2])[0], Fxp=w(Fp[:, 0])[0], Fxv=w(Fv[:, 0])[0],
                      shock=cst.shock_speed(md, locs, tp, P), p21=P[tp >= t0][:, front].mean() / md["p"])
    p = md["p"]
    dz = r["p"]["md"]["zs"] - r["m"]["md"]["zs"]
    (Fp_, dp), (Fm_, dm) = r["p"]["Fz"], r["m"]["Fz"]
    mean = lambda k: 0.5 * (r["p"][k] + r["m"][k])
    return dict(K=-(Fp_ - Fm_) / dz / p, Kp=-(r["p"]["Fzp"] - r["m"]["Fzp"]) / dz / p, Kv=-(r["p"]["Fzv"] - r["m"]["Fzv"]) / dz / p,
                F0=0.5 * (Fp_ + Fm_) / p, F0v=mean("Fzv") / p, dragp=mean("Fxp") / p, dragv=mean("Fxv") / p,
                drag=(mean("Fxp") + mean("Fxv")) / p, p21=mean("p21"), shock=mean("shock"),
                drift=abs((dp - dm) / dz) / abs((Fp_ - Fm_) / dz), window=md["t_avg"])


def main(level="coarse"):
    history(level)
    a, b = pair(level, "OpenFOAM"), pair(level, "GPU")
    have_euler = os.path.exists(os.path.join(ROOT, "results_raw", "gpu", level, "euler_zp5", "forces.npz"))
    e = pair(level, "Euler") if have_euler else None
    print(f"\nlaminar static pair, {level} mesh, window {a['window'][0]}-{a['window'][1]} s")
    print(f"{'quantity':40s} {'OpenFOAM':>11s} {'GPU':>11s} {'difference':>11s} {'Euler (GPU)':>12s}")
    rows = (("K", "heave stiffness K/p (m)", "{:11.4f}"), ("Kp", "  pressure part", "{:11.4f}"), ("Kv", "  viscous part", "{:11.5f}"),
            ("F0", "mean lift F0/p (m^2)", "{:11.4f}"), ("F0v", "  viscous part", "{:11.5f}"),
            ("drag", "drag/p (m^2)", "{:11.4f}"), ("dragp", "  pressure part", "{:11.4f}"), ("dragv", "  viscous part", "{:11.4f}"),
            ("p21", "pressure ratio at x = -1 m", "{:11.4f}"), ("shock", "shock speed rel. to pod (m/s)", "{:11.2f}"),
            ("drift", "drift of K in the window", "{:11.2e}"))
    out = []
    for key, nm, fmt in rows:
        d = "" if key == "drift" or abs(a[key]) < 1e-12 else f"{100 * (b[key] / a[key] - 1):+10.3f}%"
        eu = fmt.format(e[key]) if e else ""
        print(f"{nm:40s} {fmt.format(a[key])} {fmt.format(b[key])} {d:>11s} {eu:>12s}")
        out.append((key, a[key], b[key], e[key] if e else np.nan))
    for cg, co in PAIRS:
        fo = os.path.join(HERE, "ref", level, co, "0.6", "p")
        fg = os.path.join(ROOT, "results_raw", "gpu", level, cg, "p_0.60.npy")
        if os.path.exists(fo) and os.path.exists(fg):
            md = json.load(open(os.path.join(HERE, "ref", level, cg, "case.json")))
            po, pg = foam_io.read_internal_field(fo), np.load(fg)
            d = np.abs(pg - po) / md["p"]
            print(f"pressure field at 0.6 s, {cg}: mean |dp|/p_tube {d.mean():.2e}, 99th percentile {np.percentile(d, 99):.2e}, "
                  f"largest {d.max():.2e} (p/p_tube from {po.min() / md['p']:.3f} to {po.max() / md['p']:.3f})")
    f = os.path.join(ROOT, "results_raw", "gpu", f"laminar_static_{level}.csv")
    with open(f, "w") as fh:
        fh.write("quantity,OpenFOAM,GPU,Euler_GPU\n")
        for k, x, y, z in out:
            fh.write(f"{k},{x:.8g},{y:.8g},{z:.8g}\n")
    print("written", f)


if __name__ == "__main__":
    main(*sys.argv[1:])
