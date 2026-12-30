"""Forced heave (or its reference run) with the vertical force recorded in strips along the pod and sectors
round it, on the pod and on the tube wall, and with the pressure across the gap on a few lines.

  python code/gpu/run_dynamic.py LEVEL CASE        (run_dynamic.py hands over when case.json has "sections")

The flow solver is unchanged: a subclass adds, after every step, the quantities below to running sums and
stores their averages over intervals of sections["t_sample"] (0.25 ms). The total of the strips equals the
force that every run logs, which is checked at the end.

  pod_cell   vertical force on the pod faces of a bin with the pressure that the solver puts on the wall (the
             value of the cell next to it, zero-gradient as in rhoCentralFoam)
  pod_ext    the same with the pressure extrapolated linearly from the cell centre to the face centre,
             p_c + grad p . (C_f - C_c), with the least-squares gradient of the cell from its neighbours across
             internal faces (weights fixed at the undisplaced mesh)
  tube       vertical force of the gas on the tube wall between the ends of the pod, same bins
  lines      p, u_z and rho in the cells of a column across the top gap and across the bottom gap at the
             stations sections["x_lines"], next to the symmetry plane

Bins: sections["x_edges"] along x, sections["n_sectors"] equal sectors of the angle psi about the pod axis
measured from the top (0 to 180 degrees in the half model). Forces are those of the half model in N;
sections_levels.py doubles them.

Writes results_raw/gpu/<level>/<case>/sections.npz next to the usual forces.npz, run.json and log.txt.
A run that was interrupted continues from its last checkpoint (state.npz with sections_ck.npz, every 0.05 s).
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
from euler_gpu import DT                         # noqa: E402
from backend import mesh_class, solver_class, ns_solver_class    # noqa: E402


def extrapolation_weights(m, faces):
    """For the boundary faces `faces` (indices into the boundary arrays): pairs (k, j, s) such that the pressure
    extrapolated to face k is p[c_k] + sum_j s_kj (p[j] - p[c_k]), with the least-squares gradient of the owner
    cell c_k from the neighbours j across its internal faces."""
    dev = m.dev
    c = m.bcell[faces]                                           # owner cell of every face
    is_wall = torch.zeros(m.nc, dtype=torch.bool, device=dev)
    is_wall[c] = True
    o, n = m.own, m.nei
    a = torch.cat((o[is_wall[o]], n[is_wall[n]]))               # wall cell
    b = torch.cat((n[is_wall[o]], o[is_wall[n]]))               # its neighbour
    d = m.C[b] - m.C[a]
    G = torch.zeros((m.nc, 3, 3), dtype=DT, device=dev)
    G.index_add_(0, a, d[:, :, None] * d[:, None, :])
    cells = torch.unique(c)
    Gi = torch.zeros((m.nc, 3, 3), dtype=DT, device=dev)
    Gi[cells] = torch.linalg.pinv(G[cells], rtol=1e-8, hermitian=True)
    om = torch.einsum("pij,pj->pi", Gi[a], d)                    # grad p = sum_pairs om (p_b - p_a)
    # pairs of every face: all pairs of its owner cell
    order = torch.argsort(a)
    a_s, b_s, om_s = a[order], b[order], om[order]
    cnt = torch.bincount(a_s, minlength=m.nc)
    start = torch.cumsum(cnt, 0) - cnt
    nk = cnt[c]
    k = torch.repeat_interleave(torch.arange(len(faces), device=dev), nk)
    off = torch.arange(int(nk.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(nk, 0) - nk, nk)
    pair = start[c][k] + off
    delta = m.Cf_b[faces] - m.C[c]
    s = (om_s[pair] * delta[k]).sum(1)
    return k, b_s[pair], c[k], s, int(nk.min()), int(nk.max())


def main(level, case, t_end=None, tag=""):
    Mesh = mesh_class()
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, case, "case.json")))
    sec, geo = md["sections"], md["mesh"]["geo"]
    laminar = md.get("physics") == "laminar"        # laminar terms (ns_kernels.py): the lines also record u_x
    EulerSolver = ns_solver_class() if laminar else solver_class()
    friction = (not laminar) and bool(md.get("wall_friction"))      # wall shear as a source: wall_friction.py
    if friction:
        from wall_friction import friction_class, friction_args
        EulerSolver = friction_class(EulerSolver)
    out = os.path.join(ROOT, "results_raw", "gpu", level, case + tag)
    os.makedirs(out, exist_ok=True)
    t_end = md["t_end"] if t_end is None else t_end
    log = open(os.path.join(out, "log.txt"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    from run_dynamic import read_table
    mesh = Mesh(foam_io.read_mesh(os.path.join(ref, "mesh"), points="points_z0"))
    dev = mesh.dev
    tt, zz = read_table(os.path.join(ref, case, "heaveMotion"))
    heave = None
    if np.abs(zz).max() > 0:
        pp = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zp5")), dtype=DT, device=dev)
        pm = torch.as_tensor(foam_io.read_points(os.path.join(ref, "mesh", "points_zm5")), dtype=DT, device=dev)
        mesh.set_linear_motion((pp - pm) / 0.01)
        del pp, pm
        heave = lambda t: float(np.interp(t, tt, zz))

    # ---------------------------------------------------------------- bins and lines, on the undisplaced mesh
    R, e0, L = geo["R"], geo["e0"], geo["L"]
    rp = R * np.sqrt(geo["beta"])
    xe = torch.as_tensor(sec["x_edges"], dtype=DT, device=dev)
    nx, ns = len(sec["x_edges"]) - 1, int(sec["n_sectors"])
    nb = nx * ns

    def bins_of(C):
        ix = torch.bucketize(C[:, 0].contiguous(), xe) - 1
        psi = torch.atan2(C[:, 1], C[:, 2] - e0).abs()
        isec = torch.clamp((psi / (np.pi / ns)).long(), max=ns - 1)
        ok = (ix >= 0) & (ix < nx)
        return ix * ns + isec, ok

    sp = mesh.patch["pod"]
    pod_all = torch.arange(sp.start, sp.stop, device=dev)
    bin_p, ok_p = bins_of(mesh.Cf_b[sp])
    if not bool(ok_p.all()):
        say(f"{int((~ok_p).sum())} pod faces outside the strips (they stay in the total only)")
    pod_f, pod_bin = pod_all[ok_p], bin_p[ok_p]
    wall_name = next(n for n in mesh.patch if n not in ("pod", "inlet", "outlet") and mesh.patch_type[n] == "wall")
    st = mesh.patch[wall_name]
    tube_all = torch.arange(st.start, st.stop, device=dev)
    bin_t, ok_t = bins_of(mesh.Cf_b[st])
    tube_f, tube_bin = tube_all[ok_t], bin_t[ok_t]
    kf, jn, jc, sw, nmin, nmax = extrapolation_weights(mesh, pod_f)
    pod_c = mesh.bcell[pod_f]
    hs = 0.5 * md["mesh"]["h0"]
    line_cells, line_id = [], []
    for i, x0 in enumerate(sec["x_lines"]):
        # one column of cells next to the symmetry plane: the column whose x is nearest to just behind x0
        col = ((mesh.C[:, 0] - x0).abs() < 0.8 * hs) & (mesh.C[:, 1] < 1.2 * hs)
        top = col & (mesh.C[:, 2] > e0 + rp - hs)
        bot = col & (mesh.C[:, 2] < e0 - rp + hs)
        for j, sel in enumerate((top, bot)):
            idx = torch.nonzero(sel)[:, 0]
            xs = mesh.C[idx, 0]
            x_near = xs[torch.argmin((xs - (x0 + 0.1 * hs)).abs())]
            idx = idx[(xs - x_near).abs() < 0.3 * hs]
            line_cells.append(idx)
            line_id.append(torch.full_like(idx, 2 * i + j))
    line_cells, line_id = torch.cat(line_cells), torch.cat(line_id)
    nl = len(line_cells)
    nlv = 4 if laminar else 3
    nv = 3 * nb + nlv * nl + 2
    say(f"{case}: {mesh.nc} cells, {len(pod_f)} pod faces and {len(tube_f)} faces of '{wall_name}' in {nx} x {ns} bins; "
        f"least-squares gradient from {nmin} to {nmax} neighbours; {nl} line cells; "
        f"{'with' if heave else 'without'} mesh motion, t_end {t_end} s")
    areas = torch.zeros((2, nb), dtype=DT, device=dev)
    areas[0].index_add_(0, pod_bin, mesh.bSf[pod_f, 2])
    areas[1].index_add_(0, tube_bin, mesh.bSf[tube_f, 2])
    dts = float(sec["t_sample"])

    class Solver(EulerSolver):
        acc = acc_dt = samples = sample_t = k_next = None

        def _after_step(self, flb, rho_b, T_out_old):
            super()._after_step(flb, rho_b, T_out_old)
            m, p1 = self.m, self.p1
            v = torch.zeros(nv, dtype=DT, device=self.dev)
            Sz = m.bSf[pod_f, 2]
            v[:nb].index_add_(0, pod_bin, (self.pb[pod_f] - p1) * Sz)
            pc = self.p[pod_c]
            pw = pc.clone().index_add_(0, kf, sw * (self.p[jn] - self.p[jc]))
            v[nb:2 * nb].index_add_(0, pod_bin, (pw - p1) * Sz)
            v[2 * nb:3 * nb].index_add_(0, tube_bin, (self.pb[tube_f] - p1) * m.bSf[tube_f, 2])
            v[3 * nb:3 * nb + nl] = self.p[line_cells]
            v[3 * nb + nl:3 * nb + 2 * nl] = self.U[line_cells, 2]
            v[3 * nb + 2 * nl:3 * nb + 3 * nl] = self.rho[line_cells]
            if laminar:
                v[3 * nb + 3 * nl:3 * nb + 4 * nl] = self.U[line_cells, 0]
            v[-2] =((self.pb[sp] - p1) * m.bSf[sp, 2]).sum()          # total, as the force log
            v[-1] = ((pw - p1) * Sz).sum()
            self.acc += self.dt * v
            self.acc_dt += self.dt
            if self.t >= self.k_next * dts - 1e-12:
                self.samples.append(self.acc / self.acc_dt)
                self.sample_t.append(self.t - 0.5 * self.acc_dt)
                self.acc = torch.zeros(nv, dtype=DT, device=self.dev)
                self.acc_dt = 0.0
                self.k_next = int(np.floor(self.t / dts + 1e-9)) + 1

    extra = dict(sweeps=md.get("sweeps", 4), As=1.458e-6 * md.get("mu_scale", 1.0)) if laminar else {}
    if friction:
        extra = dict(friction=friction_args(md))
    sol = Solver(mesh, md["p"], md["T"], md["V"], max_co=md["max_co"], pod_bc="moving", heave=heave,
                 limiter=md.get("limiter", "Minmod"), limiter_zone=md.get("limiter_zone"), **extra)
    if friction:
        say(f"wall friction ({EulerSolver.__name__}): closure of the ROM at {md['wall_friction'].get('p', md['p']):g} Pa, {sol.f_info}")
    if laminar:
        say(f"laminar ({EulerSolver.__name__}): Sutherland viscosity times {md.get('mu_scale', 1.0):g}, no-slip pod, tube wall moving at V")
    sol.acc, sol.acc_dt, sol.samples, sol.sample_t, sol.k_next = torch.zeros(nv, dtype=DT, device=dev), 0.0, [], [], 1
    s2 = md["state2"]
    r10 = lambda v: float(f"{v:.10g}")
    sol.set_leaky_piston(md["x_shock0"], r10(s2["p"]), r10(s2["T"]), r10(s2["U"]))
    ck, cks = os.path.join(out, "state.npz"), os.path.join(out, "sections_ck.npz")
    if os.path.exists(ck) and os.path.exists(cks):
        sol.load_state(ck)
        d = np.load(cks)
        if int(d["n"]) != sol.n:
            raise RuntimeError(f"checkpoints do not belong together: state at step {sol.n}, sections at step {int(d['n'])}; "
                               f"delete {out} and run again")
        sol.samples = [torch.as_tensor(r, dtype=DT, device=dev) for r in d["samples"]]
        sol.sample_t = list(d["sample_t"])
        sol.acc, sol.acc_dt, sol.k_next = torch.as_tensor(d["acc"], dtype=DT, device=dev), float(d["acc_dt"]), int(d["k_next"])
        say(f"continuing from the checkpoint at t = {sol.t:.6f} s, step {sol.n}")

    def checkpoint(s):
        # the state first, then the sections with the step number of that state; a crash between the two leaves
        # an older sections file, which the check above rejects
        s.save_state(ck)
        np.savez(cks + ".tmp.npz", n=s.n, samples=torch.stack(s.samples).cpu().numpy() if s.samples else np.zeros((0, nv)),
                 sample_t=np.array(s.sample_t), acc=s.acc.cpu().numpy(), acc_dt=s.acc_dt, k_next=s.k_next)
        os.replace(cks + ".tmp.npz", cks)

    sol.on_write = checkpoint
    n0 = sol.n
    wall = sol.run(t_end, log=say)
    t, F = sol.forces()
    np.savez(os.path.join(out, "forces.npz"), t=t, F=F)
    if (laminar or friction) and len(sol.visc_log) == len(t):      # shear force on the half pod (not kept over a restart)
        np.savez(os.path.join(out, "forces.npz"), t=t, F=F, Fv=sol.viscous_forces())
    S = torch.stack(sol.samples).cpu().numpy()
    ts = np.array(sol.sample_t)
    r3 = lambda a: a.reshape(len(ts), nx, ns)
    Cl = mesh.C[line_cells].cpu().numpy()
    more = dict(line_ux=S[:, 3 * nb + 3 * nl:3 * nb + 4 * nl]) if laminar else {}
    np.savez(os.path.join(out, "sections.npz"), t=ts, x_edges=np.array(sec["x_edges"]), n_sectors=ns, **more,
             pod_cell=r3(S[:, :nb]), pod_ext=r3(S[:, nb:2 * nb]), tube=r3(S[:, 2 * nb:3 * nb]),
             line_p=S[:, 3 * nb:3 * nb + nl], line_uz=S[:, 3 * nb + nl:3 * nb + 2 * nl], line_rho=S[:, 3 * nb + 2 * nl:3 * nb + 3 * nl],
             line_id=line_id.cpu().numpy(), line_xyz=Cl, x_lines=np.array(sec["x_lines"]),
             total_cell=S[:, -2], total_ext=S[:, -1], area_z=areas.cpu().numpy().reshape(2, nx, ns),
             p=md["p"], e0=e0, r_pod=rp, R=R, h_s=hs)
    # check: the interval averages of the total against the force log
    Fz = np.interp(ts, t, F[:, 2])
    err = float(np.abs(S[:, -2] - Fz).max() / np.abs(Fz).max())
    inb = float(np.abs(S[:, :nb].sum(1) - S[:, -2]).max() / np.abs(Fz).max())
    info = dict(level=level, case=case, steps=sol.n, t_end=sol.t, wall_s_this_session=wall, cells=mesh.nc,
                cell_steps_per_s=(sol.n - n0) * mesh.nc / max(wall, 1e-9), gpu=torch.cuda.get_device_name(0),
                peak_memory_GB=torch.cuda.max_memory_allocated() / 2 ** 30, samples=len(ts),
                total_vs_force_log=err, strips_vs_total=inb)
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
    say(json.dumps(info))


if __name__ == "__main__":
    main(*sys.argv[1:3])
