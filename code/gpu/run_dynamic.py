"""Forced-heave run (or its reference run without motion) on the GPU, set up as the OpenFOAM case.

The pod follows the table constant/heaveMotion of the OpenFOAM case (linear interpolation in time).
The mesh points are points0 + z(t) W, where W is the displacement field of the mesh per unit heave,
taken from the two statically deformed meshes of the same level, (points(+5 mm) - points(-5 mm)) / 10 mm.
OpenFOAM solves the mesh-motion equation at every step instead; near the pod the two agree, and
inside the gas the mesh motion does not enter the equations other than through the mesh flux.

Reads code/gpu/ref/<level>/ (fetch_ref.sh, fetch_ref_dyn.sh), writes results_raw/gpu/<level>/<case>/.
A run that was interrupted continues from its last checkpoint (state.npz, written every 0.05 s).

Run from the project root:  python code/gpu/run_dynamic.py coarse euler_osc
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from euler_gpu import DT                          # noqa: E402
from backend import mesh_class, solver_class    # noqa: E402

EulerSolver, Mesh = solver_class(), mesh_class()


def read_table(path):
    """Times and heave z of an OpenFOAM table file with rows (t (x y z))."""
    rows = re.findall(r"\(\s*([-+0-9.eE]+)\s*\(\s*[-+0-9.eE]+\s+[-+0-9.eE]+\s+([-+0-9.eE]+)\s*\)\s*\)", open(path).read())
    a = np.array(rows, float)
    return a[:, 0], a[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("level")
    ap.add_argument("case")
    ap.add_argument("--t-end", type=float, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ref = os.path.join(HERE, "ref", a.level)
    md = json.load(open(os.path.join(ref, a.case, "case.json")))
    if "p2" in md:                                     # heave-pitch runs with the moment recorded: run_2dof.py
        import run_2dof
        return run_2dof.main(a.level, a.case, a.t_end, a.tag)
    if "p2c" in md:                                    # two-way coupled runs with heave and pitch
        import run_2dof
        return run_2dof.coupled(a.level, a.case, a.t_end, a.tag)
    if "sections" in md:                               # force in strips and sectors: run_sections.py
        import run_sections
        return run_sections.main(a.level, a.case, a.t_end, a.tag)
    out = os.path.join(ROOT, "results_raw", "gpu", a.level, a.case + a.tag)
    os.makedirs(out, exist_ok=True)
    t_end = md["t_end"] if a.t_end is None else a.t_end
    log = open(os.path.join(out, "log.txt"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    mesh = Mesh(foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0"))
    heave = None
    tt, zz = read_table(os.path.join(ref, a.case, "heaveMotion"))
    if np.abs(zz).max() > 0:
        dev = mesh.dev
        pp = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zp5")), dtype=DT, device=dev)
        pm = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zm5")), dtype=DT, device=dev)
        mesh.set_linear_motion((pp - pm) / 0.01)
        del pp, pm
        heave = lambda t: float(np.interp(t, tt, zz))
    say(f"{a.case}: {mesh.nc} cells, motion table {len(tt)} rows, largest |z| {np.abs(zz).max():.3e} m, "
        f"{'with' if heave else 'without'} mesh motion, t_end {t_end} s")
    laminar = md.get("physics") == "laminar"
    if laminar:                                        # Navier-Stokes terms of rhoCentralFoam: ns_gpu.py, ns_kernels.py
        from backend import ns_solver_class
        NSSolver = ns_solver_class()
        sol = NSSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", heave=heave,
                       limiter=md.get("limiter", "Minmod"), limiter_zone=md.get("limiter_zone"), sweeps=md.get("sweeps", 4),
                       As=1.458e-6 * md.get("mu_scale", 1.0))
        say(f"laminar ({NSSolver.__name__}): Sutherland viscosity times {md.get('mu_scale', 1.0):g}, no-slip pod, tube wall moving at V")
    else:
        Solver, extra = EulerSolver, {}
        if md.get("wall_friction"):                    # wall shear as a source, closure of the ROM: wall_friction.py
            from wall_friction import friction_class, friction_args
            Solver, extra = friction_class(EulerSolver), dict(friction=friction_args(md))
        sol = Solver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", heave=heave,
                     limiter=md.get("limiter", "Minmod"), limiter_zone=md.get("limiter_zone"), **extra)
        if extra:
            say(f"wall friction ({Solver.__name__}): closure of the ROM at {md['wall_friction'].get('p', md['p']):g} Pa, {sol.f_info}")
    if sol.limiter != "Minmod":
        say(f"limiter {sol.limiter}, Minmod kept in {sol.limiter_zone}")
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")                 # as written to setFieldsDict
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    ck = os.path.join(out, "state.npz")
    if os.path.exists(ck):
        sol.load_state(ck)
        say(f"continuing from the checkpoint at t = {sol.t:.6f} s, step {sol.n}")
    sol.on_write = lambda s: s.save_state(ck)
    n0, t0 = sol.n, time.perf_counter()
    wall = sol.run(t_end, log=say)
    t, F = sol.forces()
    np.savez(os.path.join(out, "forces.npz"), t=t, F=F)
    if (laminar or md.get("wall_friction")) and len(sol.visc_log) == len(t):   # shear force on the half pod (not kept over a restart)
        np.savez(os.path.join(out, "forces.npz"), t=t, F=F, Fv=sol.viscous_forces())
    info = dict(level=a.level, case=a.case, steps=sol.n, t_end=sol.t, wall_s_this_session=wall, cells=mesh.nc,
                cell_steps_per_s=(sol.n - n0) * mesh.nc / max(wall, 1e-9), gpu=torch.cuda.get_device_name(0),
                peak_memory_GB=torch.cuda.max_memory_allocated() / 2 ** 30)
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
    say(json.dumps(info))


if __name__ == "__main__":
    main()
