"""Cell-by-cell comparison of the first time steps with OpenFOAM (fields exported by of_steps.sh).

Run from the project root:  python code/gpu/compare_steps.py coarse euler_zp5 [vanLeer]
(with the limiter named, the OpenFOAM fields of of_steps.sh run with that limiter)
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from backend import mesh_class, solver_class    # noqa: E402

EulerSolver, Mesh = solver_class(), mesh_class()

POINTS = {0.005: "points_zp5", -0.005: "points_zm5", 0.0: "points_z0"}


def main(level, case, limiter="Minmod"):
    ref = os.path.join(HERE, "ref", level)
    sd = os.path.join(ref, "steps_" + case + ("" if limiter == "Minmod" else "_" + limiter))
    md = json.load(open(os.path.join(ref, case, "case.json")))
    mesh = Mesh(foam_io.read_mesh(os.path.join(ref, "mesh"), points=POINTS[round(md["zs"], 6)]))
    sol = EulerSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], write_interval=None, limiter=limiter)
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")                 # as written to setFieldsDict
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    steps = sorted(int(d) for d in os.listdir(sd) if d.isdigit())
    times = [float(x) for x in open(os.path.join(sd, "times.txt")).read().split()]
    print(f"{'step':>4s} {'time OF':>18s} {'time GPU':>18s}   largest relative difference in  p, T, rho, |U| (cell index of the p difference)")
    for k in steps:
        while sol.n < k:
            sol.step()
        d = os.path.join(sd, f"{k:03d}")
        out = []
        worst = -1
        for name, mine, nc in (("p", sol.p, 1), ("T", sol.T, 1), ("rho", sol.rho, 1), ("U", sol.U, 3)):
            fn = os.path.join(d, name)
            if not os.path.exists(fn):
                out.append("      -")
                continue
            a = foam_io.read_internal_field(fn, nc)
            b = mine.cpu().numpy()
            if a.ndim == 0 or a.shape[0] != b.shape[0]:
                a = np.broadcast_to(a, b.shape)
            if nc == 3:
                e = np.linalg.norm(a - b, axis=1) / np.abs(a).max()
            else:
                e = np.abs(a - b) / np.abs(a).max()
            if name == "p":
                worst = int(e.argmax())
            out.append(f"{e.max():9.2e}")
        t_of = times[k - 1] if k > 0 else 0.0
        c = mesh.C[worst].tolist() if worst >= 0 else [float("nan")] * 3
        print(f"{k:4d} {t_of:18.12e} {sol.t:18.12e}   {' '.join(out)}   (cell {worst} at x = {c[0]:.3f}, y = {c[1]:.3f}, z = {c[2]:.3f})")


if __name__ == "__main__":
    main(*sys.argv[1:4])
