"""Prescribed heave or pitch of the pod with the vertical force and the pitching moment recorded:
the runs behind the 2 x 2 air transfer matrix of the heave-pitch check (pitch_cases.py, pitch_levels.py).

A case (code/gpu/ref/<level>/<case>/case.json, written by pitch_cases.py) has the block
    "p2": {"dof": "none" | "heave" | "pitch", "q": "multisine" | "offset", "q0": ..., "centre": [x, y, z],
           "arm": 10.0}
  dof     the degree of freedom that moves: heave z [m] of the whole pod, or pitch theta [rad] about the y axis
          through `centre` (positive: nose up; the nose is at x = 0, the tail at x = 20 m);
  q       "multisine": the nine sines of the forced-heave runs (case.json "motion"); for heave they are the heave
          itself, for pitch they are the vertical displacement at the distance `arm` from the centre, so that
          theta = multisine / arm (0.5 mm per sine at the ends of the pod for arm = 10 m);
          "offset": a constant q0 reached with a cosine ramp from 0.02 to 0.12 s (static pair, +q0 and -q0).

Mesh motion: points = points0 + q(t) W, with one displacement field W per degree of freedom.
  heave   W_h = (points(+5 mm) - points(-5 mm)) / 10 mm of the level, as run_dynamic.py; it is (0, 0, w) with
          w = 1 on the pod and 0 on the tube wall;
  pitch   W_p = w (e_y x (r - centre)) = w (z - z_c, 0, -(x - x_c)): on the pod surface (w = 1) this is the rigid
          rotation to first order in theta, and it vanishes with w towards the tube wall. Inside the gas the mesh
          motion enters only through the mesh flux, so any smooth field with these boundary values does.
The pod wall is movingWallVelocity (pod_bc = "moving"), as in the forced-heave runs, also for the offsets, so
that the static values belong to the same wall condition as the dynamic ones.

Recorded every 5 steps, as the force in run_dynamic.py: force on the half pod F = sum (p - p1) S (forces.npz: t,
F) and the moment about the y axis through the centre, which moves with the pod in heave,
M = sum [(z - z_c) F_x - (x - x_c) F_z] with the current face centres (forces.npz: M). Whole pod: times 2.

Started by run_dynamic.py when case.json has the block "p2" (so the queue kind is "dynamic"):
    python code/gpu/run_dynamic.py coarse p2_pitch
An interrupted run continues from its last checkpoint (state.npz and moments.npy, every 0.05 s).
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
sys.path.insert(0, os.path.join(ROOT, "code"))   # hyperloop_tube_ems (vehicle constants of the coupled runs)
import foam_io                                   # noqa: E402
import compare_dynamic as cdyn                   # noqa: E402
from euler_gpu import DT                         # noqa: E402
from backend import mesh_class, solver_class    # noqa: E402

RAMP = (0.02, 0.12)                              # cosine ramp of a static offset [s]


def q_of_t(p2, mot):
    """The prescribed coordinate q(t): heave [m] or pitch [rad]."""
    if p2["dof"] == "none":
        return lambda t: 0.0
    if p2["q"] == "offset":
        t0, t1 = RAMP
        q0 = float(p2["q0"])
        return lambda t: q0 * (0.0 if t <= t0 else 1.0 if t >= t1 else 0.5 * (1.0 - np.cos(np.pi * (t - t0) / (t1 - t0))))
    scale = 1.0 if p2["dof"] == "heave" else 1.0 / float(p2["arm"])
    return lambda t: scale * float(cdyn.motion_z(mot, np.array([t]))[0])


def displacement_field(ref, p2, dev):
    """W of the moving degree of freedom on the mesh points, and the largest |W_x|, |W_y| and range of w of the
    heave field (checks)."""
    pp = foam_io.read_points(os.path.join(ref, "mesh", "points_zp5"))
    pm = foam_io.read_points(os.path.join(ref, "mesh", "points_zm5"))
    Wh = (pp - pm) / 0.01
    info = dict(Wxy_max=float(np.abs(Wh[:, :2]).max()), w_min=float(Wh[:, 2].min()), w_max=float(Wh[:, 2].max()))
    if p2["dof"] == "pitch":
        p0 = foam_io.read_points(os.path.join(ref, "mesh", "points_z0"))
        xc, _, zc = p2["centre"]
        w = Wh[:, 2]
        W = np.stack((w * (p0[:, 2] - zc), np.zeros_like(w), -w * (p0[:, 0] - xc)), 1)
    else:
        W = Wh
    return torch.as_tensor(W, dtype=DT, device=dev), info


def main(level, case, t_end=None, tag=""):
    EulerSolver, Mesh = solver_class(), mesh_class()
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, case, "case.json")))
    p2 = md["p2"]
    out = os.path.join(ROOT, "results_raw", "gpu", level, case + tag)
    os.makedirs(out, exist_ok=True)
    t_end = md["t_end"] if t_end is None else t_end
    log = open(os.path.join(out, "log.txt"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    class Solver(EulerSolver):
        """The solver of the level with the pitching moment logged next to the force."""
        moment_log = None

        def _after_step(self, flb, rho_b, T_out_old):
            super()._after_step(flb, rho_b, T_out_old)
            if self.n % self.force_every == 0:
                m = self.m
                sp = m.patch["pod"]
                f = (self.pb[sp] - self.p1)[:, None] * m.bSf[sp]
                r = m.Cf_b[sp]
                zc = centre[2] + (m.z if p2["dof"] == "heave" else 0.0)     # the centre heaves with the pod
                My = ((r[:, 2] - zc) * f[:, 0] - (r[:, 0] - centre[0]) * f[:, 2]).sum()
                self.moment_log.append(float(My))

    mesh = Mesh(foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0"))
    centre = [float(v) for v in p2["centre"]]
    q = q_of_t(p2, md["motion"])
    heave = None
    if p2["dof"] != "none":
        W, info = displacement_field(ref, p2, mesh.dev)
        mesh.set_linear_motion(W)
        heave = q
        say(f"{case}: heave field of the level: |W_x|, |W_y| <= {info['Wxy_max']:.1e}, w from {info['w_min']:.4f} to "
            f"{info['w_max']:.4f}; moving field: largest |W| {float(W.norm(dim=1).max()):.4f} per unit of q")
    say(f"{case}: {mesh.nc} cells, dof {p2['dof']}, q {p2.get('q', '-')}"
        + (f" q0 {p2['q0']:g}" if p2.get("q") == "offset" else "") + f", centre {centre}, t_end {t_end} s")
    sol = Solver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", heave=heave)
    sol.moment_log = []
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")                 # as written to setFieldsDict
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    ck, ckm = os.path.join(out, "state.npz"), os.path.join(out, "moments.npy")
    if os.path.exists(ck) and os.path.exists(ckm):
        sol.load_state(ck)
        mlog = list(np.load(ckm))                      # written just before the state, so it is at least as long
        if len(mlog) < len(sol.force_log):
            raise RuntimeError(f"checkpoint: {len(sol.force_log)} forces but only {len(mlog)} moments")
        sol.moment_log = mlog[:len(sol.force_log)]
        say(f"continuing from the checkpoint at t = {sol.t:.6f} s, step {sol.n}")
    n0, w0, wi = sol.n, time.perf_counter(), sol.wi
    while sol.t < t_end - 1e-12:
        sol.step()
        if not np.isfinite(sol.co):
            raise FloatingPointError(f"solution not finite at step {sol.n}, t = {sol.t}")
        if sol.wi != wi:                               # write time: checkpoint of the moments, then of the state
            wi = sol.wi
            np.save(ckm + ".tmp.npy", np.array(sol.moment_log))
            os.replace(ckm + ".tmp.npy", ckm)
            sol.save_state(ck)
        if sol.n % 5000 == 0:
            F = sol.force_log[-1].tolist()
            say(f"step {sol.n:7d}  t = {sol.t:.6f} s  dt = {sol.dt:.3e}  Co = {sol.co:.3f}  q = {q(sol.t):+.4e}  "
                f"Fz/p = {2 * F[3] / sol.p1:+.5f}  My/p = {2 * sol.moment_log[-1] / sol.p1:+.5f}  "
                f"{(sol.n - n0) * mesh.nc / (time.perf_counter() - w0) / 1e6:.0f} M cell-steps/s")
    torch.cuda.synchronize()
    wall = time.perf_counter() - w0
    t, F = sol.forces()
    M = np.array(sol.moment_log)
    np.savez(os.path.join(out, "forces.npz"), t=t, F=F, M=M, q=np.array([q(ti) for ti in t]))
    info = dict(level=level, case=case, steps=sol.n, t_end=sol.t, wall_s_this_session=wall, cells=mesh.nc,
                cell_steps_per_s=(sol.n - n0) * mesh.nc / max(wall, 1e-9), gpu=torch.cuda.get_device_name(0),
                peak_memory_GB=torch.cuda.max_memory_allocated() / 2 ** 30, p2=p2)
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
    say(json.dumps(info))


def coupled(level, case, t_end=None, tag=""):
    """Two-way coupled 3D run with heave and pitch (case.json block "p2c", written by pitch_cases.py coupled).

    The pod follows the vehicle with the two degrees of freedom of pitch_levels.py: mass M, pitch inertia
    J = J_ratio M L^2/12, magnets spread evenly over Lm = Lm_ratio L, each with the PD gap control of the
    manuscript (Z(s) as for the single magnet; q_z, q_th: the magnet-circuit states, as in run_coupled.py):
        M z''   = Fa - (kap Kd z  + c1 q_z),          q_z'  = -a q_z  + z
        J th''  = Ma - rm^2 (kap Kd th + c1 q_th),    q_th' = -a q_th + th,     rm^2 = Lm^2/12
    Fa, Ma: vertical force and moment about the centre of the 3D flow minus those of the pod at rest (p2_ref of
    the level), times p_target / p (Euler forces are proportional to the pressure). Staggered as run_coupled.py:
    the force at the start of a flow step moves the vehicle over the step (RK4), the mesh moves to the new
    position during the step, points = points0 + z W_h + th W_p. Start from the flow of the reference run at
    the kick (cpl_ref/state_kick.npz of the level, written by run_coupled.py; the same flow as p2_ref), with the
    velocities of "kick". With "dof": "heave" the pitch is held at zero: this must reproduce the run
    cpl_kp<Kp> of run_coupled.py. No checkpoint (a run is 0.4 to 1.5 h)."""
    from hyperloop_tube_ems.ems_coupling import M, kap, kD, a_c
    EulerSolver, Mesh = solver_class(), mesh_class()
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, case, "case.json")))
    c = md["p2c"]
    out = os.path.join(ROOT, "results_raw", "gpu", level, case + tag)
    os.makedirs(out, exist_ok=True)
    t_end = c["t_end"] if t_end is None else t_end
    log = open(os.path.join(out, "log.txt"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    L = md["mesh"]["geo"]["L"]
    Kp, Kd = float(c["Kp"]), float(c["Kd"])
    J, rm2 = c["J_ratio"] * M * L ** 2 / 12, (c["Lm_ratio"] * L) ** 2 / 12
    c1 = kap * Kp - kD * a_c - kap * Kd * a_c
    scale = c["p_target"] / md["p"]
    both = c.get("dof", "both") == "both"
    centre = [float(v) for v in c["centre"]]

    mesh = Mesh(foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0"))
    dev = mesh.dev
    kick_state = os.path.join(ROOT, "results_raw", "gpu", level, "cpl_ref", "state_kick.npz")
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")
    ref_file = os.path.join(ROOT, "results_raw", "gpu", level, "c2_ref" + tag, "ref.npz")   # trial runs: the trial reference

    def pod_load(sol_, z_):
        """Vertical force and moment about the centre (at the height centre_z + z_) on the whole pod."""
        s_ = mesh.patch["pod"]
        dp_ = sol_.pb[s_] - sol_.p1
        r_ = mesh.Cf_b[s_]
        return (2.0 * float((dp_ * mesh.bSf[s_, 2]).sum()),              # written as in run_coupled.py (same round-off)
                2.0 * float((dp_ * ((r_[:, 2] - (centre[2] + z_)) * mesh.bSf[s_, 0]
                                    - (r_[:, 0] - centre[0]) * mesh.bSf[s_, 2])).sum()))

    if c.get("dof") == "ref":
        # pod at rest from the kick state on: force and moment at the start of every step (the coupled runs
        # subtract them; the forces of p2_ref are the same flow but are kept only every 5 steps)
        sol = EulerSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", force_every=10 ** 9)
        sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
        sol.load_state(kick_state)
        sol.force_log = []
        say(f"{case}: {mesh.nc} cells, pod at rest from t = {sol.t:.6f} s to {t_end} s, force and moment at every step")
        rec, w0 = [], time.perf_counter()
        while True:
            rec.append((sol.t, *pod_load(sol, 0.0)))
            if sol.t >= t_end - 1e-12:
                break
            sol.step()
            if not np.isfinite(sol.co):
                raise FloatingPointError(f"solution not finite at step {sol.n}")
        torch.cuda.synchronize()
        a = np.array(rec)
        np.savez(os.path.join(out, "ref.npz"), t=a[:, 0], Fz=a[:, 1], My=a[:, 2])
        info = dict(level=level, case=case, steps=sol.n, t_last=sol.t, wall_s=time.perf_counter() - w0, cells=mesh.nc,
                    gpu=torch.cuda.get_device_name(0), p2c=c)
        json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
        say(json.dumps(info))
        return

    if both:
        g = np.load(ref_file)
        t_ref, Fz_ref, My_ref = g["t"], g["Fz"], g["My"]
    else:
        # pitch held: the reference of run_coupled.py itself (force log of cpl_ref), so that the run is the run
        # cpl_kp<Kp> bit for bit. (With the lift of c2_ref, which is the same number to 2e-14 N, the two runs
        # part within 100 steps: round-off is amplified by the small-scale noise of the flow solution up to
        # about 1e-3 N in the lift, 2.5e-5 of it, where it stays. That is the repeatability of any of these runs.)
        g = np.load(os.path.join(ROOT, "results_raw", "gpu", level, "cpl_ref", "forces.npz"))
        t_ref, Fz_ref = g["t"], 2.0 * g["F"][:, 2]
        My_ref = np.zeros_like(Fz_ref)
    # heave field computed on the device as in run_coupled.py (the division by 0.01 there differs in the last bit
    # from numpy's for some points), pitch field from it as in displacement_field()
    pp = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zp5")), dtype=DT, device=dev)
    pm = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zm5")), dtype=DT, device=dev)
    Wh = (pp - pm) / 0.01
    del pp, pm
    p_ref = mesh.points.clone()
    Wp = torch.stack((Wh[:, 2] * (p_ref[:, 2] - centre[2]), torch.zeros_like(Wh[:, 2]),
                      -Wh[:, 2] * (p_ref[:, 0] - centre[0])), 1)
    sp = mesh.patch["pod"]
    y = np.zeros(6)                                    # z, z', q_z, th, th', q_th
    rec = []

    def rhs(y_, Fa, Ma):
        z, zd, qz, th, thd, qth = y_
        return np.array([zd, (Fa - kap * Kd * z - c1 * qz) / M, -a_c * qz + z,
                         thd, (Ma - rm2 * (kap * Kd * th + c1 * qth)) / J if both else 0.0, -a_c * qth + th])

    def motion(t_new, n):
        nonlocal y
        # force and moment on the whole pod at the start of the step (boundary pressures of the current state)
        Fz, My = pod_load(sol, y[0])
        Fa = scale * (Fz - float(np.interp(sol.t, t_ref, Fz_ref)))
        Ma = scale * (My - float(np.interp(sol.t, t_ref, My_ref)))
        rec.append((sol.t, *y, Fa, Ma, Fz, My))
        dt = sol.dt
        k1 = rhs(y, Fa, Ma)
        k2 = rhs(y + 0.5 * dt * k1, Fa, Ma)
        k3 = rhs(y + 0.5 * dt * k2, Fa, Ma)
        k4 = rhs(y + dt * k3, Fa, Ma)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return p_ref + y[0] * Wh + y[3] * Wp if both else p_ref + y[0] * Wh

    sol = EulerSolver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", motion=motion,
                      force_every=10 ** 9)
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    sol.load_state(kick_state)
    sol.force_log = []
    if abs(sol.t - c["t_kick"]) > 1e-9:
        raise RuntimeError(f"kick state is at t = {sol.t}, the case wants {c['t_kick']}")
    y[1], y[4] = c["kick"]["zd"], (c["kick"]["thd"] if both else 0.0)
    say(f"{case}: {mesh.nc} cells, Kp = {Kp / 1e3:g} kV/m, Kd = {Kd / 1e3:g} kV s/m, J ratio {c['J_ratio']:g}, Lm/L {c['Lm_ratio']:g}, "
        f"dof {c.get('dof', 'both')}, air force scaled by {scale:.2f}, start at t = {sol.t:.6f} s (step {sol.n}), "
        f"kick z' = {y[1]} m/s, th' = {y[4]} rad/s, t_end {t_end} s")

    def save():
        a = np.array(rec)
        np.savez(os.path.join(out, "coupled.npz"), t=a[:, 0], z=a[:, 1], zd=a[:, 2], qz=a[:, 3], th=a[:, 4], thd=a[:, 5],
                 qth=a[:, 6], Fa=a[:, 7], Ma=a[:, 8], Fz=a[:, 9], My=a[:, 10], Kp=Kp, Kd=Kd, J_ratio=c["J_ratio"],
                 Lm_ratio=c["Lm_ratio"], t_kick=c["t_kick"], p_target=c["p_target"])
    n0, w0 = sol.n, time.perf_counter()
    while sol.t < t_end - 1e-12:
        sol.step()
        if not np.isfinite(sol.co):
            raise FloatingPointError(f"solution not finite at step {sol.n}")
        if sol.n % 20000 == 0:
            save()
            say(f"step {sol.n:7d}  t = {sol.t:.6f} s  z = {1e3 * y[0]:+.5f} mm  th L/2 = {1e3 * y[3] * 0.5 * L:+.5f} mm  "
                f"{(sol.n - n0) * mesh.nc / (time.perf_counter() - w0) / 1e6:.0f} M cell-steps/s")
    torch.cuda.synchronize()
    wall = time.perf_counter() - w0
    save()
    info = dict(level=level, case=case, steps=sol.n, t_last=sol.t, wall_s=wall, cells=mesh.nc,
                gpu=torch.cuda.get_device_name(0), p2c=c)
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
    say(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else None, sys.argv[4] if len(sys.argv) > 4 else "")
