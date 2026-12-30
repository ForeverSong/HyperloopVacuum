"""Time per step of the GPU solver, static and with mesh motion, and where it goes.

Run from the project root:  python code/gpu/profile_step.py coarse [steps]
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from euler_gpu import DT                          # noqa: E402
from backend import mesh_class, solver_class    # noqa: E402

EulerSolver, Mesh = solver_class(), mesh_class()


def make(level, moving):
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, "euler_zp5", "case.json")))
    raw = foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0")
    mesh = Mesh(raw)
    motion = None
    if moving:
        dev = mesh.dev
        pp = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zp5")), dtype=DT, device=dev)
        pm = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zm5")), dtype=DT, device=dev)
        W = (pp - pm) / 0.01
        p0 = mesh.points.clone()
        motion = lambda t, k: p0 + (5e-4 * torch.sin(torch.tensor(2 * 3.141592653589793 * 40.0 * t))).item() * W
    sol = EulerSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving" if moving else "slip",
                      motion=motion)
    s2 = md["state2"]
    sol.set_leaky_piston(md["x_shock0"], s2["p"], s2["T"], s2["U"])
    return sol


def main(level, n):
    for moving in (False, True):
        sol = make(level, moving)
        for _ in range(40):
            sol.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            sol.step()
        torch.cuda.synchronize()
        el = (time.perf_counter() - t0) / n
        print(f"{'moving' if moving else 'static'} mesh: {1e3 * el:.2f} ms per step, "
              f"{sol.m.nc / el / 1e6:.1f} M cell-steps/s ({sol.m.nc} cells)")
        if moving:
            m = sol.m
            p_new = m.points.clone()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                m.swept_volumes(m.points, p_new)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(50):
                m.update_geometry()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            print(f"   swept volumes {1e3 * (t1 - t0) / 50:.2f} ms, geometry {1e3 * (t2 - t1) / 50:.2f} ms per call")
        del sol
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "coarse", int(sys.argv[2]) if len(sys.argv) > 2 else 300)
