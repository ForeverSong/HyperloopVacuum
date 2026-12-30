"""End-of-run check of a dynamic GPU run (reference run of a forced-heave pair):
force history of the pod in consecutive windows, and the section-mean flow along the tube from the last
checkpoint (state.npz). What to look for: lift and drag of the fixed pod constant to the end of the run;
flow behind the pod supersonic relative to it (a - u < 0), so that the expansion sent by the outlet
(README, "How long a run may be") cannot reach the pod; the reflection from the inlet still ahead of the pod.

    python code/gpu/run_check.py LEVEL CASE [T0 [WIDTH]]      e.g.  run_check.py b06_c euler_ref_long

The cell centres of the level are cached in results_raw/gpu/LEVEL/cell_centres.npz (CPU, about a minute)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)


def centres(level):
    cache = os.path.join(ROOT, "results_raw", "gpu", level, "cell_centres.npz")
    if os.path.exists(cache):
        g = np.load(cache)
        return g["x"], g["V"]
    import foam_io
    from euler_gpu import Mesh
    raw = foam_io.read_mesh(os.path.join(HERE, "ref", level, "mesh"), points="points_zp5")
    m = Mesh(raw, device="cpu")
    x, V = m.C[:, 0].numpy(), m.V.numpy()
    np.savez(cache, x=x, V=V)
    return x, V


def main(level, case, t0=0.8, w=0.15):
    x, V = centres(level)
    md = json.load(open(os.path.join(HERE, "ref", level, case, "case.json")))
    p1 = md["p"]
    d = os.path.join(ROOT, "results_raw", "gpu", level, case)
    print(f"{level} {case}: V = {md['V']} m/s, beta = {md['mesh'].get('geo', {}).get('beta', 0.5)}, {x.size} cells")
    fn = os.path.join(d, "forces.npz")
    if os.path.exists(fn):
        f = np.load(fn)
        t, Fz, Fx = f["t"], md.get("force_factor", 2.0) * f["F"][:, 2], md.get("force_factor", 2.0) * f["F"][:, 0]
        print(f"  forces to t = {t[-1]:.4f} s")
        print("   window (s)      lift/p (m2)   drag/p (m2)")
        for i in range(int(round((t[-1] - t0) / w))):
            a, b = t0 + i * w, t0 + (i + 1) * w
            k = (t >= a - 1e-9) & (t <= b + 1e-9)
            T = t[k][-1] - t[k][0]
            print(f"   {a:.2f}-{b:.2f}   {np.trapezoid(Fz[k], t[k]) / T / p1:11.5f}   {np.trapezoid(Fx[k], t[k]) / T / p1:11.5f}")
    s = np.load(os.path.join(d, "state.npz"))
    p, T, U = s["p"], s["T"], s["U"]
    print(f"  state at t = {s['scalars'][1]:.4f} s (section means)")
    print("    x (m)    p/p1     T (K)    u (m/s)   a - u (m/s)")
    for a in (-250, -150, -50, -10, 22, 25, 30, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 290, 295, 299.5):
        k = np.abs(x - a) < (1.0 if abs(a) < 299 else 0.5)
        wt = V[k] / V[k].sum()
        pm, Tm, um = (p[k] * wt).sum(), (T[k] * wt).sum(), (U[k, 0] * wt).sum()
        print(f"   {a:6.1f}  {pm / p1:7.4f}  {Tm:8.2f}  {um:8.2f}   {np.sqrt(1.4 * 287.05 * Tm) - um:8.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(float(v) for v in sys.argv[3:5]))
