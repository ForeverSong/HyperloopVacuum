"""Two-way coupled 3D run: the flow and the controlled vehicle are integrated together.

The pod is no longer moved by a prescribed motion: its heave z(t) follows the vehicle equation of the
manuscript (rigid guideway, PD-controlled magnet, as code/coupled_check.py for the ROM),
    M z'' = F_air - F_m,   F_m = kap*Kd*z + c1*q,   q' = -a*q + z,   c1 = kap*Kp - kD*a - kap*Kd*a,
with the air force taken from the 3D flow at every time step, and the mesh follows the pod.

  - F_air = S [Fz(t) - Fz_ref(t)]: vertical force on the pod minus that of the reference run with the
    pod at rest (the steady lift is carried by the magnet). The flow is computed at 100 Pa and the
    force is multiplied by S = p_target / 100 Pa: for the Euler equations of a perfect gas the flow at
    another pressure and the same temperature differs only by this factor in density and pressure, so
    the run is an inviscid run at p_target (1 atm, where the air acts most on the vehicle).
  - Staggered in time: the force at the start of a flow step moves the vehicle over that step (RK4 for
    the vehicle), the mesh moves to the new heave during the step. The step is about 5e-6 s against a
    period of 0.11 s.
  - The reference run (case cpl_ref) goes first; at the time of the kick it writes the flow state, from
    which the coupled runs start with the heave velocity v_kick, as in coupled_check.py.

Cases: cpl_ref, cpl_kp30, cpl_kp48, cpl_kp60 (Kp in kV/m). Results in results_raw/gpu/<level>/<case>/.

Run from the project root:  python code/gpu/run_coupled.py coarse cpl_ref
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
sys.path.insert(0, os.path.join(ROOT, "code"))
import foam_io                                   # noqa: E402
from euler_gpu import DT                         # noqa: E402
from backend import mesh_class, solver_class     # noqa: E402
from hyperloop_tube_ems.ems_coupling import M, kap, kD, a_c   # noqa: E402

EulerSolver, Mesh = solver_class(), mesh_class()
# t_end: the upstream shock (166 m/s, from x = -25 m) leaves through the inlet at x = -300 m at 1.65 s and
# the wave reflected there is back at the pod at 2.19 s (the drag of cpl_ref jumps by 2.6% there), so the
# run stops at 2.15 s. The coarse runs of 2026-12-22 went to 2.5 s; compare_coupled.py cuts them at 2.15 s.
CFG = dict(t_kick=0.5, v_kick=0.02, t_end=2.15, Kd=20e3, p_target=101325.0)
# for short tests: HL_CPL_TKICK, HL_CPL_TEND (s) and HL_CPL_TAG (suffix of the result folders)
CFG["t_kick"] = float(os.environ.get("HL_CPL_TKICK", CFG["t_kick"]))
CFG["t_end"] = float(os.environ.get("HL_CPL_TEND", CFG["t_end"]))
TAG = os.environ.get("HL_CPL_TAG", "")


class Vehicle:
    def __init__(self, Kp, Kd):
        self.Kp, self.Kd = Kp, Kd
        self.c1 = kap * Kp - kD * a_c - kap * Kd * a_c
        self.y = np.zeros(3)                     # z, z', q

    def rhs(self, y, Fa):
        z, zd, q = y
        return np.array([zd, (Fa - kap * self.Kd * z - self.c1 * q) / M, -a_c * q + z])

    def advance(self, dt, Fa):
        y = self.y
        k1 = self.rhs(y, Fa)
        k2 = self.rhs(y + 0.5 * dt * k1, Fa)
        k3 = self.rhs(y + 0.5 * dt * k2, Fa)
        k4 = self.rhs(y + dt * k3, Fa)
        self.y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def main():
    level, case = sys.argv[1], sys.argv[2]
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, "euler_ref", "case.json")))
    out = os.path.join(ROOT, "results_raw", "gpu", level, case + TAG)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.txt"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    mesh = Mesh(foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0"))
    dev = mesh.dev
    kick_state = os.path.join(ROOT, "results_raw", "gpu", level, "cpl_ref" + TAG, "state_kick.npz")
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")
    t0 = time.perf_counter()

    if case == "cpl_ref":
        sol = EulerSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", force_every=1)
        sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
        say(f"{case}: {mesh.nc} cells, pod at rest, t_end {CFG['t_end']} s, flow state written at t = {CFG['t_kick']} s")

        def on_write(s):
            if abs(s.t - CFG["t_kick"]) < 1e-9:
                keep, s.force_log = s.force_log, []
                s.save_state(kick_state)
                s.force_log = keep
                say(f"state at the kick written (t = {s.t:.9f} s, step {s.n})")
        sol.on_write = on_write
        wall = sol.run(CFG["t_end"], log=say, log_every=20000)
        t, F = sol.forces()
        np.savez(os.path.join(out, "forces.npz"), t=t, F=F)
    else:
        Kp = 1e3 * float(case.split("kp")[1])
        g = np.load(os.path.join(ROOT, "results_raw", "gpu", level, "cpl_ref" + TAG, "forces.npz"))
        t_ref, Fz_ref = g["t"], 2.0 * g["F"][:, 2]
        pp = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zp5")), dtype=DT, device=dev)
        pm = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zm5")), dtype=DT, device=dev)
        mesh.set_linear_motion((pp - pm) / 0.01)
        del pp, pm
        veh = Vehicle(Kp, CFG["Kd"])
        scale = CFG["p_target"] / md["p"]
        rec = []
        sp = mesh.patch["pod"]

        def heave(t_new):
            # force on the whole pod at the start of the step (boundary pressures of the current state)
            Fz = 2.0 * float(((sol.pb[sp] - sol.p1) * mesh.bSf[sp, 2]).sum())
            Fa = scale * (Fz - float(np.interp(sol.t, t_ref, Fz_ref)))
            rec.append((sol.t, veh.y[0], veh.y[1], veh.y[2], Fa, Fz))
            veh.advance(sol.dt, Fa)
            return veh.y[0]

        sol = EulerSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", heave=heave,
                          force_every=10 ** 9)
        sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
        sol.load_state(kick_state)
        sol.force_log = []
        veh.y[1] = CFG["v_kick"]
        say(f"{case}: {mesh.nc} cells, Kp = {Kp / 1e3:.0f} kV/m, Kd = {CFG['Kd'] / 1e3:.0f} kV s/m, air force scaled by {scale:.2f} "
            f"(p = {CFG['p_target']:.0f} Pa), start from the reference run at t = {sol.t:.6f} s (step {sol.n}), kick {CFG['v_kick']} m/s")

        def save():
            a = np.array(rec)
            np.savez(os.path.join(out, "coupled.npz"), t=a[:, 0], z=a[:, 1], zd=a[:, 2], q=a[:, 3], Fa=a[:, 4], Fz=a[:, 5],
                     Kp=Kp, Kd=CFG["Kd"], t_kick=CFG["t_kick"], v_kick=CFG["v_kick"], p_target=CFG["p_target"])
        n0 = sol.n
        w0 = time.perf_counter()
        while sol.t < CFG["t_end"] - 1e-12:
            sol.step()
            if not np.isfinite(sol.co):
                raise FloatingPointError(f"solution not finite at step {sol.n}")
            if sol.n % 20000 == 0:
                save()
                say(f"step {sol.n:7d}  t = {sol.t:.6f} s  z = {1e3 * veh.y[0]:+.5f} mm  F_air = {rec[-1][4]:+.2f} N  "
                    f"{(sol.n - n0) * mesh.nc / (time.perf_counter() - w0) / 1e6:.0f} M cell-steps/s")
        torch.cuda.synchronize()
        wall = time.perf_counter() - w0
        save()
    info = dict(level=level, case=case, steps=sol.n, t_last=sol.t, wall_s=wall, total_s=time.perf_counter() - t0,
                cells=mesh.nc, gpu=torch.cuda.get_device_name(0), config=CFG)
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
    say(json.dumps(info))


if __name__ == "__main__":
    main()
