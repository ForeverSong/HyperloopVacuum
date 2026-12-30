"""Checks of the laminar solver ns_gpu.py that need no OpenFOAM run.

  python code/gpu/ns_test.py [LEVEL] [steps]

1. With zero viscosity, slip walls and the tube wall at rest it must repeat the Euler solver (PyTorch version)
   to round-off.
2. With the Sutherland viscosity: a short run from the initial state of the static cases, its time per step,
   the size of the shear force on the pod and the change of the fields against the Euler run.
3. Convergence of the Jacobi sweeps: the state after one step with 2, 4 and 8 sweeps.
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from euler_gpu import EulerSolver, Mesh           # noqa: E402
from ns_gpu import NSSolver                       # noqa: E402


def make(cls, level, **kw):
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, "euler_zp5", "case.json")))
    mesh = Mesh(foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0"))
    sol = cls(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], **kw)
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    return sol


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def main(level="coarse", steps=50):
    steps = int(steps)
    e = make(EulerSolver, level)
    z = make(NSSolver, level, As=0.0, pod_bc="slip", tube_moving=False)
    for _ in range(steps):
        e.step()
        z.step()
    print(f"1. zero viscosity against the Euler solver after {steps} steps: dt {abs(e.dt - z.dt):.1e}, "
          + ", ".join(f"{k} {rel(getattr(z, k), getattr(e, k)):.1e}" for k in ("rho", "p", "T", "U")))
    del z
    v = make(NSSolver, level)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        v.step()
    torch.cuda.synchronize()
    el = (time.perf_counter() - t0) / steps
    F = v.force_log[-1].tolist()
    Fv = v.visc_log[-1].tolist()
    print(f"2. laminar, {steps} steps: {1e3 * el:.1f} ms per step ({v.m.nc / el / 1e6:.0f} M cell-steps/s), t = {v.t:.3e} s, "
          f"finite {bool(torch.isfinite(v.p).all())}; pressure force on the half pod (x, z) {F[1]:.3f}, {F[3]:.3f} N, "
          f"shear force (x, z) {Fv[0]:.3f}, {Fv[2]:.4f} N")
    print("   against the Euler run: " + ", ".join(f"{k} {rel(getattr(v, k), getattr(e, k)):.1e}" for k in ("rho", "p", "T", "U")))
    print(f"   mu in the tube {float(v.mu(torch.tensor(v.T1, dtype=torch.float64))):.4e} Pa s; smallest p / p1 {float(v.p.min()) / v.p1:.3f}, "
          f"largest T {float(v.T.max()):.1f} K")
    del v, e
    out = []
    for sw in (2, 4, 8):
        s = make(NSSolver, level, sweeps=sw)
        for _ in range(3):
            s.step()
        out.append((s.U.clone(), s.T.clone()))
        del s
    print(f"3. Jacobi sweeps after three steps: 2 against 8 sweeps U {rel(out[0][0], out[2][0]):.1e}, T {rel(out[0][1], out[2][1]):.1e}; "
          f"4 against 8 sweeps U {rel(out[1][0], out[2][0]):.1e}, T {rel(out[1][1], out[2][1]):.1e}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
