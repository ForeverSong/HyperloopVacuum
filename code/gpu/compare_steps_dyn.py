"""Moving-mesh part of the GPU solver against OpenFOAM, step by step.

The OpenFOAM run (of_steps_dyn.sh) moves the pod with a test motion from t = 0 and writes the mesh
points of every step. The GPU solver takes the same points step by step, so that mesh fluxes,
cell volumes, the moving-wall velocity and the flow fields can be compared directly.

Run from the project root:  python code/gpu/compare_steps_dyn.py coarse
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from euler_gpu import DT                          # noqa: E402
from backend import mesh_class, solver_class    # noqa: E402

EulerSolver, Mesh = solver_class(), mesh_class()


def main(level, name="dynsteps", physics="euler"):
    ref = os.path.join(HERE, "ref", level)
    sd = os.path.join(ref, name)
    md = json.load(open(os.path.join(ref, "euler_zp5", "case.json")))
    raw = foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0")
    p0 = foam_io.read_points(os.path.join(sd, "points", "000"))
    print(f"reference points equal to the mesh at rest: {np.array_equal(p0, raw['points'])}")
    mesh = Mesh(raw)
    times = [float(x) for x in open(os.path.join(sd, "times.txt")).read().split()]

    def motion(t, k):
        return torch.as_tensor(foam_io.read_points(os.path.join(sd, "points", f"{k:03d}")), dtype=DT, device=mesh.dev)

    Solver = EulerSolver
    if physics == "laminar":
        from backend import ns_solver_class
        Solver = ns_solver_class()                     # HL_NS=kernels: the kernel version
    sol = Solver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], write_interval=None,
                 pod_bc="moving", motion=motion)
    sol.keep = True
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    steps = sorted(int(d) for d in os.listdir(sd) if d.isdigit() and int(d) > 0)
    sp = mesh.patch["pod"]
    print(f"{'step':>4s} {'time OF':>16s} {'time GPU':>16s} {'z_pod (m)':>11s} {'w_pod (m/s)':>11s}   "
          "largest relative difference:  meshPhi   phi     p        T        rho      |U|     U_b(pod)")
    for k in steps:
        while sol.n < k:
            sol.step()
        d = os.path.join(sd, f"{k:03d}")
        rel = lambda a, b: np.abs(a - b).max() / np.abs(b).max()
        out = []
        mp = foam_io.read_internal_field(os.path.join(d, "meshPhi"))
        out.append(rel(mesh.meshPhi.cpu().numpy(), mp))
        out.append(rel(sol.last["fl"][:, 0].cpu().numpy(), foam_io.read_internal_field(os.path.join(d, "phi"))))
        for name, mine, nc in (("p", sol.p, 1), ("T", sol.T, 1), ("rho", sol.rho, 1), ("U", sol.U, 3)):
            a = foam_io.read_internal_field(os.path.join(d, name), nc)
            b = mine.cpu().numpy()
            out.append(np.abs(a - b).max() / np.abs(a).max() if nc == 1 else np.linalg.norm(a - b, axis=1).max() / 300.0)
        ub = foam_io.read_patch_field(os.path.join(d, "U"), "pod", 3)
        mine_ub = sol.Ub[sp].cpu().numpy()
        out.append(np.linalg.norm(mine_ub - ub, axis=1).max() / max(np.abs(ub).max(), 1e-30))
        zp = float((mesh.points - torch.as_tensor(p0, dtype=DT, device=mesh.dev))[:, 2].abs().max())
        print(f"{k:4d} {times[k - 1]:16.10e} {sol.t:16.10e} {zp:11.3e} {np.abs(ub[:, 2]).max():11.3f}   "
              + "                             " + " ".join(f"{v:8.1e}" for v in out))
    V = mesh.V
    print(f"cell volumes after the last step: largest relative change from the start "
          f"{float(((V - Mesh(raw).V).abs() / V).max()):.2e}")


if __name__ == "__main__":
    main(*(sys.argv[1:4] or ["coarse"]))
