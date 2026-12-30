"""Cell-by-cell comparison of the first time steps of the laminar solver (ns_gpu.py) with OpenFOAM.

  bash code/gpu/of_steps.sh coarse lamM_zp5 9e-6 '1 2 3 5 10 15'      (in WSL, serial, about 20 s)
  python code/gpu/compare_steps_ns.py [LEVEL] [GPU case] [OpenFOAM case]     (default coarse lam_zp5 lamM_zp5)

Prints, for every exported step, the largest difference of p, T, rho and U relative to the largest value of
the field, and where the largest difference of U is.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from backend import mesh_class, ns_solver_class  # noqa: E402

NSSolver = ns_solver_class()                     # HL_NS=kernels: the kernel version

POINTS = {0.005: "points_zp5", -0.005: "points_zm5", 0.0: "points_z0"}


def main(level="coarse", case="lam_zp5", of_case="lamM_zp5", **kw):
    ref = os.path.join(HERE, "ref", level)
    sd = os.path.join(ref, "steps_" + of_case)
    md = json.load(open(os.path.join(ref, case, "case.json")))
    mesh = mesh_class()(foam_io.read_mesh(os.path.join(ref, "mesh"), points=POINTS[round(md["zs"], 6)]))
    sol = NSSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], write_interval=None, **kw)
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    steps = sorted(int(d) for d in os.listdir(sd) if d.isdigit() and int(d) > 0)
    times = [float(x) for x in open(os.path.join(sd, "times.txt")).read().split()]
    print(f"{'step':>4s} {'time OF':>18s} {'time GPU':>18s}   largest relative difference in p, T, rho, |U|; where U differs most")
    res = {}
    for k in steps:
        while sol.n < k:
            sol.step()
        d = os.path.join(sd, f"{k:03d}")
        out, worst = [], -1
        for name, mine, nc in (("p", sol.p, 1), ("T", sol.T, 1), ("rho", sol.rho, 1), ("U", sol.U, 3)):
            a = foam_io.read_internal_field(os.path.join(d, name), nc)
            b = mine.cpu().numpy()
            if a.ndim == 0 or a.shape[0] != b.shape[0]:
                a = np.broadcast_to(a, b.shape)
            e = (np.linalg.norm(a - b, axis=1) if nc == 3 else np.abs(a - b)) / np.abs(a).max()
            if name == "U":
                worst = int(e.argmax())
            out.append(e.max())
        res[k] = out
        c = mesh.C[worst].tolist()
        print(f"{k:4d} {times[k - 1]:18.12e} {sol.t:18.12e}   " + " ".join(f"{v:9.2e}" for v in out)
              + f"   (cell {worst} at x = {c[0]:.3f}, y = {c[1]:.3f}, z = {c[2]:.3f})")
    return res


if __name__ == "__main__":
    main(*sys.argv[1:4])
