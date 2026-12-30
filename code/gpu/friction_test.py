"""Checks of wall_friction.py.

  python code/gpu/friction_test.py [LEVEL] [steps]        (default: coarse 200)

1. With the friction switched off (scale 0) the solver repeats the Euler solver.
2. The kernel and the PyTorch form of the source give the same wall shear, face by face, on the same state.
3. The kernel solver and the PyTorch solver with friction agree after a number of steps.
4. On the Euler flow at the end of euler_ref: shear drag of the pod per unit tube pressure with the closure at
   1 atm, 10 kPa and 100 Pa, the friction coefficients, and the balance of the work of the tube wall.
5. Cost of the source per step.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from euler_gpu import EulerSolver, Mesh          # noqa: E402
from euler_kernels import EulerSolverK, MeshK   # noqa: E402
from wall_friction import friction_class, friction_args      # noqa: E402


def make(cls, mesh, md, **fr):
    kw = {}
    if fr:
        md2 = dict(md, wall_friction=fr)
        kw = dict(friction=friction_args(md2))
        cls = friction_class(cls)
    sol = cls(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", **kw)
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    return sol


def diff(a, b):
    return {k: float(((getattr(a, k) - getattr(b, k)).abs().max() / getattr(b, k).abs().max())) for k in ("rho", "p", "T", "U")}


def main(level="coarse", steps=200):
    steps = int(steps)
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, "euler_ref", "case.json")))
    raw = foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0")
    mk = MeshK(raw)
    # 1. friction off
    a, b = make(EulerSolverK, mk, md), make(EulerSolverK, mk, md, p=101325.0, scale=0.0)
    for _ in range(steps):
        a.step(); b.step()
    print(f"1. scale 0 against the Euler solver after {steps} steps (largest relative difference):", {k: f"{v:.1e}" for k, v in diff(b, a).items()},
          f" dt {a.dt:.6e} {b.dt:.6e}")
    # 2. kernel against PyTorch form of the source on one state
    c = make(EulerSolverK, mk, md, p=101325.0)
    for _ in range(steps):
        c.step()
    F, W, cf = c._friction_faces()
    c.dt = 0.0                                             # apply with zero step: only the shear array is written
    c._apply_friction()
    sh = c.f_shear
    print(f"2. wall shear, kernel against PyTorch: largest difference {float((sh + F).abs().max()):.2e} N of {float(F.abs().max()):.2e} N "
          f"({c.f_info})")
    # 3. kernel solver against PyTorch solver with friction
    n3 = min(steps, 60)
    mt = Mesh(raw)
    d, e = make(EulerSolverK, mk, md, p=101325.0), make(EulerSolver, mt, md, p=101325.0)
    for _ in range(n3):
        d.step(); e.step()
    print(f"3. kernel solver against PyTorch solver with friction after {n3} steps:", {k: f"{v:.1e}" for k, v in diff(d, e).items()},
          f" shear force {d.visc_log[-1].tolist()} / {e.visc_log[-1].tolist()}")
    # 4. size of the friction on the Euler flow
    st = os.path.join(ROOT, "results_raw", "gpu", level, "euler_ref", "state.npz")
    if os.path.exists(st):
        print("4. on the Euler flow at the end of euler_ref (full pod, per unit tube pressure):")
        for pf in (101325.0, 1.0e4, 100.0):
            s = make(EulerSolverK, mk, md, p=pf)
            s.load_state(st)
            F, W, cf = s._friction_faces()
            pod, tube = s.f_kind == 0, s.f_kind == 1
            A = mk.bmagSf[s.f_bl]
            x = mk.Cf_b[s.f_bl, 0]
            mid = pod & (x > 8) & (x < 12)
            print(f"   closure at {pf:8.0f} Pa: shear drag of the pod / p = {-2 * float(F[pod, 0].sum()) / md['p']:.4f} m^2, of the tube wall along the pod "
                  f"{-2 * float(F[tube, 0].sum()) / md['p']:+.4f} m^2 (force on the gas {2 * float(F[tube, 0].sum()):+.3f} N), work of the tube wall "
                  f"{2 * float(W.sum()):+.2f} W; c_f on the pod: area mean {float((cf[pod] * A[pod]).sum() / A[pod].sum()):.2e}, at 8-12 m "
                  f"{float((cf[mid] * A[mid]).sum() / A[mid].sum()):.2e}, on the tube {float((cf[tube] * A[tube]).sum() / A[tube].sum()):.2e}")
    # 5. cost
    for name, s in (("Euler", make(EulerSolverK, mk, md)), ("with friction", make(EulerSolverK, mk, md, p=101325.0))):
        for _ in range(20):
            s.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            s.step()
        torch.cuda.synchronize()
        print(f"5. {name}: {(time.perf_counter() - t0) / 200 * 1e3:.2f} ms per step (next to whatever else runs on the card)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
