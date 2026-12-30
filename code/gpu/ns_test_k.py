"""Kernel version of the laminar solver (ns_kernels.NSSolverK) against the PyTorch version (ns_gpu.NSSolver).

  python code/gpu/ns_test_k.py [LEVEL] [steps] [static|moving]

Both start from the initial state of the static cases and take the same number of steps; printed are the
largest differences of the fields relative to the largest value of each field, the forces and the time per
step. "moving" moves the pod with a sine of 3.5 mm at 8.86 Hz from t = 0 (mesh points points0 + z W as in
run_dynamic.py).
"""
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from euler_gpu import DT                          # noqa: E402
from euler_kernels import MeshK                   # noqa: E402
from ns_gpu import NSSolver                       # noqa: E402
from ns_kernels import NSSolverK                  # noqa: E402


def make(cls, level, moving, **kw):
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, "euler_zp5", "case.json")))
    mesh = MeshK(foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0"))
    heave = None
    if moving:
        pp = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zp5")), dtype=DT, device=mesh.dev)
        pm = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zm5")), dtype=DT, device=mesh.dev)
        mesh.set_linear_motion((pp - pm) / 0.01)
        heave = lambda t: 3.5e-3 * math.sin(2.0 * math.pi * 8.86 * t)
    sol = cls(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", heave=heave, force_every=1, **kw)
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    return sol


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def main(level="coarse", steps=50, mode="static"):
    steps, moving = int(steps), mode == "moving"
    a, b = make(NSSolver, level, moving), make(NSSolverK, level, moving)
    marks = sorted(set(k for k in (1, 2, 5, 10, 20, 50, 100, 200, 500, steps) if k <= steps))
    print(f"{level}, {mode} mesh: kernel version against the PyTorch version")
    print(f"{'step':>5s} {'dt diff':>9s} {'rho':>9s} {'p':>9s} {'T':>9s} {'U':>9s} {'Fz (N)':>12s} {'dFz':>9s} {'dFv,x':>9s} {'dFv,z':>9s}")
    ta = tb = 0.0
    for k in range(1, steps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        a.step()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        b.step()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if k > 3:
            ta, tb = ta + t1 - t0, tb + t2 - t1
        if k in marks:
            Fa, Fb = a.force_log[-1], b.force_log[-1]
            va, vb = a.visc_log[-1], b.visc_log[-1]
            print(f"{k:5d} {abs(a.dt - b.dt) / a.dt:9.1e} " + " ".join(f"{rel(getattr(b, q), getattr(a, q)):9.1e}" for q in ("rho", "p", "T", "U"))
                  + f" {float(Fa[3]):12.5f} {abs(float(Fb[3] - Fa[3])):9.1e} {abs(float(vb[0] - va[0])):9.1e} {abs(float(vb[2] - va[2])):9.1e}")
    n = max(steps - 3, 1)
    print(f"time per step: PyTorch {1e3 * ta / n:.2f} ms, kernels {1e3 * tb / n:.2f} ms ({a.m.nc * n / tb / 1e6:.0f} M cell-steps/s), "
          f"ratio {ta / tb:.1f}; all finite: {bool(torch.isfinite(b.p).all())}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
