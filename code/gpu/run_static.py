"""Static-offset Euler run on the GPU, set up as the OpenFOAM case of the same name.

Reads the mesh and case.json from code/gpu/ref/<level>/ (copied from ~/hl3d by fetch_ref.sh) and
writes forces, probe pressures and the pressure field at the write times to
results_raw/gpu/<level>/<case>/.

Run from the project root:  python code/gpu/run_static.py coarse euler_zp5 [--t-end 0.6]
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
from backend import mesh_class, solver_class    # noqa: E402

EulerSolver, Mesh = solver_class(), mesh_class()

POINTS = {0.005: "points_zp5", -0.005: "points_zm5", 0.0: "points_z0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("level")
    ap.add_argument("case")
    ap.add_argument("--t-end", type=float, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ref = os.path.join(HERE, "ref", a.level)
    md = json.load(open(os.path.join(ref, a.case, "case.json")))
    out = os.path.join(ROOT, "results_raw", "gpu", a.level, a.case + a.tag)
    os.makedirs(out, exist_ok=True)
    t_end = md["t_end"] if a.t_end is None else a.t_end

    t0 = time.perf_counter()
    raw = foam_io.read_mesh(os.path.join(ref, "mesh"), points=POINTS[round(md["zs"], 6)])
    mesh = Mesh(raw)
    print(f"mesh: {mesh.nc} cells, {mesh.nif} internal and {mesh.nbf} boundary faces, volume {float(mesh.V.sum()):.6f} m^3, "
          f"smallest cell {float(mesh.V.min()):.3e} m^3, closedness {mesh.closedness():.1e}, "
          f"patches {', '.join(f'{k} {v.stop - v.start}' for k, v in mesh.patch.items())} "
          f"({time.perf_counter() - t0:.1f} s)", flush=True)
    laminar = md.get("physics") == "laminar"
    if laminar:                                        # Navier-Stokes terms of rhoCentralFoam: ns_gpu.py, ns_kernels.py
        from backend import ns_solver_class
        NSSolver = ns_solver_class()
        sol = NSSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], limiter=md.get("limiter", "Minmod"),
                       limiter_zone=md.get("limiter_zone"), sweeps=md.get("sweeps", 4),
                       As=1.458e-6 * md.get("mu_scale", 1.0))
        print(f"laminar ({NSSolver.__name__}): Sutherland viscosity times {md.get('mu_scale', 1.0):g}, no-slip pod, tube wall moving at V", flush=True)
    else:
        Solver, extra = EulerSolver, {}
        if md.get("wall_friction"):                    # wall shear as a source, closure of the ROM: wall_friction.py
            from wall_friction import friction_class, friction_args
            Solver, extra = friction_class(EulerSolver), dict(friction=friction_args(md))
        sol = Solver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], limiter=md.get("limiter", "Minmod"),
                     limiter_zone=md.get("limiter_zone"), **extra)
        if extra:
            print(f"wall friction ({Solver.__name__}): closure of the ROM at {md['wall_friction'].get('p', md['p']):g} Pa, {sol.f_info}", flush=True)
    if sol.limiter != "Minmod":
        print(f"limiter {sol.limiter}, Minmod kept in {sol.limiter_zone}", flush=True)
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")                 # as written to setFieldsDict
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))

    # probes at the cells nearest to the OpenFOAM probe locations (from the probes file of the OpenFOAM
    # run, or from the controlDict of the case where OpenFOAM was not run)
    pf, cdict = os.path.join(ref, a.case, "probes_p"), os.path.join(ref, a.case, "controlDict")
    locs = None
    if os.path.exists(pf):
        locs = foam_io.read_probes(pf)[0]
    elif os.path.exists(cdict):
        txt = open(cdict).read()
        blk = txt[txt.index("probeLocations"):]
        blk = blk[:blk.index(");")]
        locs = np.array(re.findall(r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", blk), float)
    if locs is not None:
        from scipy.spatial import cKDTree
        sol.probe_cells = torch.as_tensor(cKDTree(mesh.C.cpu().numpy()).query(locs)[1], device=mesh.dev)

    def on_write(s):
        np.save(os.path.join(out, f"p_{s.wi * s.write_interval:.2f}.npy"), s.p.cpu().numpy())
    sol.on_write = on_write

    wall = sol.run(t_end, log=lambda s: print(s, flush=True))
    t, F = sol.forces()
    if laminar or md.get("wall_friction"):             # Fv: shear force on the half pod at the times of F
        np.savez(os.path.join(out, "forces.npz"), t=t, F=F, Fv=sol.viscous_forces())
    else:
        np.savez(os.path.join(out, "forces.npz"), t=t, F=F)
    if locs is not None:
        tp, P = sol.probes()
        np.savez(os.path.join(out, "probes.npz"), t=tp, p=P, locs=locs)
    info = dict(level=a.level, case=a.case, steps=sol.n, t_end=sol.t, wall_s=wall, cells=mesh.nc,
                cell_steps_per_s=sol.n * mesh.nc / wall, gpu=torch.cuda.get_device_name(0),
                peak_memory_GB=torch.cuda.max_memory_allocated() / 2 ** 30)
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
