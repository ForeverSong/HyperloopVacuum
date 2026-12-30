"""Explicit finite-volume Euler solver on the GPU, with the algorithm of OpenFOAM's rhoCentralFoam
for inviscid flow, on the same polyhedral meshes (owner/neighbour addressing).

What is reproduced from rhoCentralFoam (ESI v2606) and its case set-up in code/cfd3d/make_case.py:
  - cell and face geometry as primitiveMesh computes it (triangle fan about the face average
    point; cell centres and volumes from pyramids), linear weights as surfaceInterpolation;
  - reconstruction of rho, rhoU, T-dependent fields (1/psi, e, c) to both sides of each face with
    the Minmod limiter (rho, T-fields) and MinmodV (rhoU), gradients by Gauss linear
    (limiter="vanLeer": vanLeer and vanLeerV instead, see EulerSolver);
  - Kurganov central-upwind fluxes, first-order explicit Euler step for rho, rhoU, rhoE;
  - Courant number and adjustable time step as centralCourantNo.H / setDeltaT.H, with the
    adjustment to hit the write times (Time::adjustDeltaT);
  - boundary conditions: fixed inlet, slip walls, symmetry plane, outlet with zero-gradient
    velocity, inletOutlet temperature and waveTransmissive pressure;
  - perfect gas with constant specific heats; a constant offset of the internal energy (Tref of
    hConst) has no effect on the solution and is left out.

1/psi and e are linear in T, and the limiter does not change under a linear map of the field,
so one reconstruction of T stands for both; the speed of sound c is reconstructed separately,
as in rhoCentralFoam.
"""
import math
import os
import time

import numpy as np
import torch

DT = torch.float64
SMALL = 1e-15
# Gas constants exactly as the OpenFOAM cases have them (code/cfd3d/make_case.py): molWeight and Cp are
# written with 8 significant digits, and OpenFOAM (ESI) takes the universal gas constant as NA*k with
# NA = 6.0221417930e23 and k = 1.38065e-23 (etc/controlDict), i.e. RR = 8314.4700665 J/(kmol K).  This
# gives R = 287.0502554 J/(kg K) and gamma = 1.4000005 instead of 287.05 and 1.4; the value of R was
# checked against p/(rho T) of OpenFOAM's own fields (287.050255380721).
R_FOAM = 1e3 * 6.0221417930e23 * 1.38065e-23 / float(f"{8314.462618 / 287.05:.8g}")
CP_FOAM = float(f"{1.4 * 287.05 / 0.4:.8g}")


class Mesh:
    """Topology on the device and the geometry computed from the current points.

    Faces are handled through their fan triangles (face index and two point indices per triangle),
    so that face centres, area vectors and swept volumes are a few array operations for all faces."""

    def __init__(self, raw, device="cuda"):
        self.dev = dev = torch.device(device)
        self.points = torch.as_tensor(raw["points"], dtype=DT, device=dev)
        offs, labs = raw["face_offsets"], raw["face_labels"]
        npf = np.diff(offs)
        self.nf = len(npf)
        self.groups = []                                   # faces grouped by their number of points
        tf, tb, tc = [], [], []
        for k in (() if getattr(self, "_no_fan_lists", False) else np.unique(npf)):
            idx = np.nonzero(npf == k)[0]
            pidx = labs[offs[idx][:, None] + np.arange(k)[None, :]]
            self.groups.append((torch.as_tensor(idx, device=dev), torch.as_tensor(pidx, device=dev)))
            for i in range(k):
                tf.append(idx)
                tb.append(pidx[:, i])
                tc.append(pidx[:, (i + 1) % k])
        if tf:
            tf, tb, tc = np.concatenate(tf), np.concatenate(tb), np.concatenate(tc)
            o = np.argsort(tf, kind="stable")
            self.tri_f = torch.as_tensor(tf[o], device=dev)
            self.tri_b = torch.as_tensor(tb[o], device=dev)
            self.tri_c = torch.as_tensor(tc[o], device=dev)
        self.kf = torch.as_tensor(npf, dtype=DT, device=dev)[:, None]
        owner, nei = raw["owner"], raw["neighbour"]
        self.nc, self.nif = int(max(owner.max(), nei.max())) + 1, len(nei)   # the last cell may own no face
        self.owner_all = torch.as_tensor(owner, device=dev)
        self.own = self.owner_all[:self.nif].contiguous()
        self.nei = torch.as_tensor(nei, device=dev)
        self.bcell = self.owner_all[self.nif:].contiguous()
        self.nbf = self.nf - self.nif
        self.patch = {b["name"]: slice(b["startFace"] - self.nif, b["startFace"] - self.nif + b["nFaces"])
                      for b in raw["boundary"]}
        self.patch_type = {b["name"]: b["type"] for b in raw["boundary"]}
        self.constraint = torch.zeros(self.nbf, dtype=torch.bool, device=dev)
        for b in raw["boundary"]:
            if b["type"] in ("symmetryPlane", "symmetry"):
                self.constraint[self.patch[b["name"]]] = True
        cnt = torch.zeros(self.nc, dtype=DT, device=dev)
        cnt.index_add_(0, self.owner_all, torch.ones(self.nf, dtype=DT, device=dev))
        cnt.index_add_(0, self.nei, torch.ones(self.nif, dtype=DT, device=dev))
        self.rcnt = (1.0 / cnt)[:, None]
        self.meshPhi = self.bmeshPhi = self.Cf_b_old = None       # set by move()
        self._swept_cache = None
        self.update_geometry()
        self.V0 = self.V

    # ------------------------------------------------------------------ geometry
    def face_geometry(self, p):
        """Face centres and area vectors as primitiveMesh::makeFaceCentresAndAreas: fan of triangles
        about the mean of the face points, centre weighted with the triangle areas. Also returns the
        two points of every fan triangle. (For triangular faces OpenFOAM uses the direct formulas,
        which give the same values up to round-off.)"""
        nf, tri_f = self.nf, self.tri_f
        Pb, Pc = p[self.tri_b], p[self.tri_c]
        z = lambda n: torch.zeros((nf, n), dtype=DT, device=self.dev)
        fc = (z(3).index_add_(0, tri_f, Pb) / self.kf)[tri_f]
        n = torch.linalg.cross(Pc - Pb, fc - Pb)
        a = n.norm(dim=1, keepdim=True)
        Sf = 0.5 * z(3).index_add_(0, tri_f, n)
        Cf = z(3).index_add_(0, tri_f, a * (Pb + Pc + fc)) / (3.0 * z(1).index_add_(0, tri_f, a))
        return Cf, Sf, Pb, Pc

    def update_geometry(self):
        dev, nc, nif = self.dev, self.nc, self.nif
        o, nb = self.owner_all, self.nei
        Cf, Sf, self.Pb, self.Pc = self.face_geometry(self.points)
        self.Cf = Cf
        z3 = lambda: torch.zeros((nc, 3), dtype=DT, device=dev)
        z1 = lambda: torch.zeros(nc, dtype=DT, device=dev)
        cE = z3().index_add_(0, o, Cf).index_add_(0, nb, Cf[:nif]) * self.rcnt
        pyrO = (Sf * (Cf - cE[o])).sum(1)
        pyrN = (Sf[:nif] * (cE[nb] - Cf[:nif])).sum(1)
        V3 = z1().index_add_(0, o, pyrO).index_add_(0, nb, pyrN)
        C = z3().index_add_(0, o, pyrO[:, None] * (0.75 * Cf + 0.25 * cE[o]))
        C.index_add_(0, nb, pyrN[:, None] * (0.75 * Cf[:nif] + 0.25 * cE[nb]))
        C /= V3[:, None]
        self.V, self.C = V3 / 3.0, C
        self.Sf, self.bSf = Sf[:nif].contiguous(), Sf[nif:].contiguous()
        self.magSf, self.bmagSf = self.Sf.norm(dim=1), self.bSf.norm(dim=1)
        self.bn = self.bSf / self.bmagSf[:, None]
        self.Cf_b = Cf[nif:]
        sO = (self.Sf * (Cf[:nif] - C[self.own])).sum(1).abs()
        sN = (self.Sf * (C[self.nei] - Cf[:nif])).sum(1).abs()
        self.w = sN / (sO + sN)
        self.d = C[self.nei] - C[self.own]
        self.bdelta = ((self.Cf_b - C[self.bcell]) * self.bn).sum(1)

    def closedness(self):
        """Largest |sum of face area vectors| of a cell, relative to its surface area."""
        s = torch.zeros((self.nc, 3), dtype=DT, device=self.dev)
        s.index_add_(0, self.own, self.Sf).index_add_(0, self.nei, self.Sf, alpha=-1).index_add_(0, self.bcell, self.bSf)
        a = torch.zeros(self.nc, dtype=DT, device=self.dev)
        a.index_add_(0, self.own, self.magSf).index_add_(0, self.nei, self.magSf).index_add_(0, self.bcell, self.bmagSf)
        return float((s.norm(dim=1) / a).max())

    # ------------------------------------------------------------------ moving mesh
    @staticmethod
    def _face_centre(P):
        """face::centre of OpenFOAM for faces given as (m, k, 3) arrays of their points."""
        if P.shape[1] == 3:
            return P.sum(1) / 3.0
        c = P.mean(1, keepdim=True)
        nxt = torch.roll(P, -1, 1)
        ta = torch.linalg.cross(P - c, nxt - c).norm(dim=2, keepdim=True)
        return (ta * (P + nxt + c)).sum(1) / (3.0 * ta.sum(1))

    def swept_volumes(self, old, new):
        """Volume swept by every face between two point fields, written out as face::sweptVol and
        triangle::sweptVol of OpenFOAM (reference for the faster form used in move())."""
        sv = torch.empty(self.nf, dtype=DT, device=self.dev)
        tp = lambda u, v, w: (u * torch.linalg.cross(v, w)).sum(2)
        for idx, pidx in self.groups:
            b, tb = old[pidx], new[pidx]
            a = self._face_centre(b)[:, None, :].expand_as(b)
            ta = self._face_centre(tb)[:, None, :].expand_as(tb)
            c, tc = torch.roll(b, -1, 1), torch.roll(tb, -1, 1)
            s = (2.0 * tp(ta - a, b - a, c - a) + tp(tb - b, c - b, ta - b) + tp(c - tc, tb - tc, ta - tc)
                 + tp(b - tb, ta - tb, tc - tb) + tp(c - tc, b - tc, ta - tc))
            sv[idx] = s.sum(1) / 12.0
        return sv

    def _fan(self):
        """Face centre and twice the area vector of every fan triangle about the face centre."""
        A = self.Cf[self.tri_f]
        return A, torch.linalg.cross(self.Pb - A, self.Pc - A)

    def move(self, new_points, dt):
        """New point positions for the step of length dt (fvMesh::movePoints): mesh flux from the swept
        volumes, old cell volumes kept, geometry recomputed from the new points.

        face::sweptVol splits a face into triangles about its centre; triangle::sweptVol averages the
        two ways of cutting the prism between the old and the new triangle, which is the volume
        between them when every vertex moves on a straight line:
        (mean vertex displacement) . [(N0 + N1)/4 - Q/12], with N0, N1 twice the area vectors of the two
        triangles and Q the cross product of the displacements of two edges. This form is used here;
        it agrees with swept_volumes() to round-off."""
        if self._swept_cache is None:
            self._swept_cache = self._fan()
        A0, N0 = self._swept_cache
        b0, c0 = self.Pb, self.Pc
        self.V0, self.Cf_b_old = self.V, self.Cf_b
        self.points = new_points
        self.update_geometry()
        A1, N1 = self._fan()
        da = A1 - A0
        db, dc = self.Pb - b0 - da, self.Pc - c0 - da                # edge displacements
        s = ((da + (db + dc) / 3.0) * (0.25 * (N0 + N1) - torch.linalg.cross(db, dc) / 12.0)).sum(1)
        sv = torch.zeros(self.nf, dtype=DT, device=self.dev).index_add_(0, self.tri_f, s) / dt
        self.meshPhi, self.bmeshPhi = sv[:self.nif].contiguous(), sv[self.nif:].contiguous()
        self._swept_cache = (A1, N1)

    def set_linear_motion(self, W):
        """Motion points = points0 + z W with one scalar z (heave) and a fixed displacement field W."""
        self.p_ref, self.W, self.z = self.points.clone(), W, 0.0

    def move_linear(self, z_new, dt):
        """Step to the heave z_new. While the mesh has not left its reference position nothing is
        recomputed (zero mesh flux and unchanged volumes, as OpenFOAM gets with zero displacement)."""
        z_new = float(z_new)
        if z_new == 0.0 and self.z == 0.0 and self.meshPhi is None:
            return
        self.move(self.p_ref + z_new * self.W, dt)
        self.z = z_new


def _limiter(gc, df, vl=None):
    """Minmod limiter max(min(r, 1), 0) with r as OpenFOAM's NVDTVD::r (sign(0) = +1).
    vl: None, or a mask of the faces that take the vanLeer limiter (r + |r|)/(1 + |r|) instead."""
    big = gc.abs() >= 1000.0 * df.abs()
    same = (gc >= 0) == (df >= 0)
    r = 2.0 * gc / torch.where(big, torch.ones_like(df), df) - 1.0
    mm = torch.where(big, same.to(DT), r.clamp(0.0, 1.0))
    if vl is None:
        return mm
    # NVDTVD::r returns 2*1000*sign(gradc)*sign(gradf) - 1 where the cell gradient is 1000 times the face gradient
    r = torch.where(big, torch.where(same, torch.full_like(df, 1999.0), torch.full_like(df, -2001.0)), r)
    return torch.where(vl, (r + r.abs()) / (1.0 + r.abs()), mm)


class EulerSolver:
    def __init__(self, mesh, p1, T1, V, R=R_FOAM, Cp=CP_FOAM, max_co=0.2, l_inf=10.0, gam_wave=1.4,
                 write_interval=0.05, dt0=1e-7, force_every=5, probe_every=20, pod_bc="slip", motion=None,
                 heave=None, limiter="Minmod", limiter_zone=None):
        """pod_bc: "slip" (static runs) or "moving" (movingWallVelocity of the forced-heave runs: the
        boundary velocity of the pod is the velocity of the wall, zero while the mesh is at rest).
        motion: None, or a function (time at the end of the step, step number) -> new mesh points.
        heave: None, or a function time -> heave z for a mesh with set_linear_motion().
        limiter: "Minmod" (the set-up of the paper) or "vanLeer" (vanLeer for rho and the T-fields,
        vanLeerV for rhoU, as OpenFOAM's schemes of these names).
        limiter_zone: None, or a list of boxes (xa, xb, ya, yb, za, zb); with limiter="vanLeer" the
        internal faces whose centre lies inside one of them keep Minmod."""
        if limiter not in ("Minmod", "vanLeer"):
            raise ValueError(f"limiter {limiter!r}: use Minmod or vanLeer")
        self.limiter, self.limiter_zone, self._vl = limiter, limiter_zone, None
        self.m, self.dev = mesh, mesh.dev
        self.pod_bc, self.motion, self.heave = pod_bc, motion, heave
        self.p1, self.T1, self.Vin = float(p1), float(T1), float(V)
        self.R, self.cv = R, Cp - R
        self.gam = Cp / self.cv
        self.gam_wave = gam_wave
        self.max_co, self.l_inf, self.write_interval = max_co, l_inf, write_interval
        self.dt, self.t, self.n, self.wi = dt0, 0.0, 0, 0
        self.co = 0.0
        self.force_every, self.probe_every = force_every, probe_every
        self.force_log, self.probe_log, self.probe_cells = [], [], None
        self.on_write = None
        self.keep, self.last = False, None

    # ------------------------------------------------------------------ checkpoint
    _STATE = ("rho", "rhoU", "rhoE", "U", "T", "p", "Ub", "Tb", "pb", "p_out", "rho_b_lag")

    def save_state(self, path):
        """Everything needed to continue the run (written with numpy; forces and probes included)."""
        d = {k: getattr(self, k).cpu().numpy() for k in self._STATE}
        d.update(scalars=np.array([self.dt, self.t, self.co, float(self.n), float(self.wi), float(getattr(self.m, "z", 0.0))]))
        if self.force_log:
            d["force_log"] = torch.stack(self.force_log).cpu().numpy()
        tmp = path + ".tmp.npz"
        np.savez(tmp, **d)
        os.replace(tmp, path)

    def load_state(self, path):
        d = np.load(path)
        for k in self._STATE:
            setattr(self, k, torch.as_tensor(d[k], dtype=DT, device=self.dev))
        self.dt, self.t, self.co, n, wi, z = (float(v) for v in d["scalars"])
        self.n, self.wi = int(n), int(wi)
        if "force_log" in d:
            self.force_log = list(torch.as_tensor(d["force_log"], dtype=DT, device=self.dev))
        m = self.m
        if getattr(m, "W", None) is not None and z != 0.0:        # mesh back at the saved heave
            m.points = m.p_ref + z * m.W
            m.update_geometry()
            m.z, m.V0, m.Cf_b_old = z, m.V, m.Cf_b
            m._swept_cache = m._fan()
            m.meshPhi = torch.zeros(m.nif, dtype=DT, device=self.dev)
            m.bmeshPhi = torch.zeros(m.nbf, dtype=DT, device=self.dev)

    # ------------------------------------------------------------------ initial state
    def set_leaky_piston(self, x_shock0, p2, T2, U2):
        """Undisturbed gas everywhere, shocked gas (state 2) for x_shock0 <= x <= 0 (setFields boxToCell)."""
        m = self.m
        x = m.C[:, 0]
        box = (x >= x_shock0) & (x <= 0.0)
        full = lambda v: torch.full((m.nc,), float(v), dtype=DT, device=self.dev)
        T, p, Ux = full(self.T1), full(self.p1), full(self.Vin)
        T[box], p[box], Ux[box] = float(T2), float(p2), float(U2)
        U = torch.zeros((m.nc, 3), dtype=DT, device=self.dev)
        U[:, 0] = Ux
        self.set_primitive(p, T, U)

    def set_primitive(self, p, T, U):
        self.p, self.T, self.U = p, T, U
        self.rho = p / (self.R * T)
        self.rhoU = self.rho[:, None] * U
        self.rhoE = self.rho * (self.cv * T + 0.5 * (U * U).sum(1))
        s = self.m.patch["outlet"]
        self.p_out = torch.full((s.stop - s.start,), self.p1, dtype=DT, device=self.dev)
        self._boundary()
        self.rho_b_lag = self.pb / (self.R * self.Tb)

    # ------------------------------------------------------------------ boundary values
    def _boundary(self, phi_out=None, un_out=None, T_out_old=None):
        m = self.m
        Uc = self.U[m.bcell]
        Tb = self.T[m.bcell].clone()
        pb = self.p[m.bcell].clone()
        Ub = Uc - m.bn * (Uc * m.bn).sum(1, keepdim=True)            # slip walls and symmetry plane
        if self.pod_bc == "moving":
            s = m.patch["pod"]
            if m.bmeshPhi is None:
                Ub[s] = 0.0
            else:                                                    # movingWallVelocity
                Up = (m.Cf_b[s] - m.Cf_b_old[s]) / self.dt
                n = m.bn[s]
                Un = m.bmeshPhi[s] / (m.bmagSf[s] + 1e-300)
                Ub[s] = Up + n * (Un - (n * Up).sum(1))[:, None]
        s = m.patch["inlet"]
        Ub[s] = 0.0
        Ub[s, 0] = self.Vin
        Tb[s] = self.T1
        pb[s] = self.p1
        s = m.patch["outlet"]
        Ub[s] = Uc[s]
        if phi_out is not None:
            # inletOutlet temperature: a mixed condition "fixes the value" for the thermo package, so the
            # boundary temperature is the one evaluated before the cell temperatures were renewed
            Tb[s] = torch.where(phi_out < 0, torch.full_like(phi_out, self.T1), T_out_old)
            # waveTransmissive (advective, Euler): relaxation to p1 over the length l_inf
            wsp = (un_out + torch.sqrt(self.gam_wave * self.R * Tb[s])).clamp(min=0.0)
            alpha = wsp * self.dt / m.bdelta[s]
            k = wsp * self.dt / self.l_inf
            ref = (self.p_out + k * self.p1) / (1.0 + k)
            f = (1.0 + k) / (1.0 + alpha + k)
            self.p_out = f * ref + (1.0 - f) * pb[s]
        pb[s] = self.p_out
        self.Ub, self.Tb, self.pb = Ub, Tb, pb

    # ------------------------------------------------------------------ limiter
    def vl_mask(self):
        """Internal faces reconstructed with vanLeer, as a mask (None: Minmod on every face). The mask
        is made once, from the face centres at the time of the first step."""
        if self.limiter == "Minmod":
            return None
        if self._vl is None:
            m = self.m
            c = m.Cf[:m.nif]
            vl = torch.ones(m.nif, dtype=torch.bool, device=self.dev)
            for xa, xb, ya, yb, za, zb in (self.limiter_zone or ()):
                vl &= ~((c[:, 0] > xa) & (c[:, 0] < xb) & (c[:, 1] > ya) & (c[:, 1] < yb) & (c[:, 2] > za) & (c[:, 2] < zb))
            self._vl = vl
        return self._vl

    # ------------------------------------------------------------------ Kurganov flux
    def _kt(self, Qp, Qn, Sf, magSf, mphi=None):
        R, cv = self.R, self.cv
        rp, Tp, cp, rUp = Qp[:, 0], Qp[:, 1], Qp[:, 2], Qp[:, 3:6]
        rn, Tn, cn, rUn = Qn[:, 0], Qn[:, 1], Qn[:, 2], Qn[:, 3:6]
        Up, Un = rUp / rp[:, None], rUn / rn[:, None]
        pp, pn = rp * R * Tp, rn * R * Tn
        fp, fn = (Up * Sf).sum(1), (Un * Sf).sum(1)
        if mphi is not None:                                # fluxes relative to the moving mesh
            fp, fn = fp - mphi, fn - mphi
        cSp, cSn = cp * magSf, cn * magSf
        zero = torch.zeros_like(fp)
        ap = torch.maximum(torch.maximum(fp + cSp, fn + cSn), zero)
        am = torch.minimum(torch.minimum(fp - cSp, fn - cSn), zero)
        a_pos = ap / (ap - am)
        aSf = am * a_pos
        a_neg = 1.0 - a_pos
        afp, afn = fp * a_pos - aSf, fn * a_neg + aSf
        amax = torch.maximum(afp.abs(), afn.abs())
        phi = afp * rp + afn * rn
        phiU = afp[:, None] * rUp + afn[:, None] * rUn + (a_pos * pp + a_neg * pn)[:, None] * Sf
        Ep = rp * (cv * Tp + 0.5 * (Up * Up).sum(1)) + pp
        En = rn * (cv * Tn + 0.5 * (Un * Un).sum(1)) + pn
        phiE = afp * Ep + afn * En + aSf * (pp - pn)
        if mphi is not None:                                # pressure work with the absolute flux
            phiE = phiE + mphi * (a_pos * pp + a_neg * pn)
        return torch.cat((phi[:, None], phiU, phiE[:, None]), 1), amax

    # ------------------------------------------------------------------ parts of a time step
    def _set_dt_and_move(self):
        """Time step (setDeltaT.H, Time::adjustDeltaT) and mesh motion. rhoCentralFoam sets the time
        step at the top of the loop from the Courant number of the step before (zero before the first
        step), then moves the mesh (mesh.update() after ++runTime); the fluxes use the new geometry."""
        m = self.m
        f = self.max_co / (self.co + SMALL)
        self.dt = min(min(f, 1.0 + 0.1 * f), 1.2) * self.dt
        if self.write_interval:
            ttw = max(0.0, (self.wi + 1) * self.write_interval - self.t)
            nst = max(1, math.floor(ttw / self.dt + 0.5))        # max(1, round(nSteps)), as ESI v2006 and later
            new = ttw / nst
            self.dt = min(new, 2.0 * self.dt) if new >= self.dt else max(new, 0.2 * self.dt)
        if self.motion is not None:
            m.move(self.motion(self.t + self.dt, self.n + 1), self.dt)
        elif self.heave is not None:
            m.move_linear(self.heave(self.t + self.dt), self.dt)

    def _after_step(self, flb, rho_b, T_out_old):
        """Boundary values of the new state, force on the pod, probes, write times."""
        m = self.m
        so = m.patch["outlet"]
        self.t += self.dt
        self.n += 1
        self._boundary(phi_out=flb[so, 0], un_out=flb[so, 0] / (rho_b[so] * m.bmagSf[so]), T_out_old=T_out_old)
        if self.n % self.force_every == 0:
            sp = m.patch["pod"]
            F = ((self.pb[sp] - self.p1)[:, None] * m.bSf[sp]).sum(0)
            self.force_log.append(torch.cat((torch.tensor([self.t], dtype=DT, device=self.dev), F)))
        if self.probe_cells is not None and self.n % self.probe_every == 0:
            self.probe_log.append((self.t, self.p[self.probe_cells]))
        if self.write_interval and int((self.t + 0.5 * self.dt) / self.write_interval) > self.wi:
            self.wi = int((self.t + 0.5 * self.dt) / self.write_interval)
            if self.on_write:
                self.on_write(self)

    # ------------------------------------------------------------------ one time step
    def step(self):
        m, dev = self.m, self.dev
        R, gam, cv = self.R, self.gam, self.cv
        own, nei = m.own, m.nei
        w = m.w[:, None]
        self._set_dt_and_move()
        w = m.w[:, None]
        Ub, Tb, pb = self.Ub, self.Tb, self.pb
        rho_b = pb / (R * Tb)
        Q = torch.cat((torch.stack((self.rho, self.T, torch.sqrt(gam * R * self.T)), 1), self.rhoU), 1)
        # rhoCentralFoam sets the boundary value of rhoU after the momentum step, with the boundary
        # density of the step before; the boundary density itself is renewed at the end of the step.
        # On constraint patches (symmetry plane) the boundary density follows the cells at once.
        rl = torch.where(m.constraint, rho_b, self.rho_b_lag)
        Qb = torch.cat((torch.stack((rho_b, Tb, torch.sqrt(gam * R * Tb)), 1), rl[:, None] * Ub), 1)
        self.rho_b_lag = rho_b
        QP, QN = Q[own], Q[nei]
        dQ = QN - QP
        # Gauss linear gradients, G[cell, field, direction]
        G = torch.zeros((m.nc, 6, 3), dtype=DT, device=dev)
        tf = (QP + (1.0 - w) * dQ)[:, :, None] * m.Sf[:, None, :]
        G.index_add_(0, own, tf).index_add_(0, nei, tf, alpha=-1)
        G.index_add_(0, m.bcell, Qb[:, :, None] * m.bSf[:, None, :])
        G /= m.V[:, None, None]
        gP = (G[own] * m.d[:, None, :]).sum(2)
        gN = (G[nei] * m.d[:, None, :]).sum(2)
        del G, tf
        lP, lN = torch.empty_like(dQ), torch.empty_like(dQ)
        vl = self.vl_mask()
        vl3 = None if vl is None else vl[:, None]
        lP[:, :3], lN[:, :3] = _limiter(gP[:, :3], dQ[:, :3], vl3), _limiter(gN[:, :3], dQ[:, :3], vl3)
        dU = dQ[:, 3:]
        g2 = (dU * dU).sum(1)
        lP[:, 3:] = _limiter((dU * gP[:, 3:]).sum(1), g2, vl)[:, None]
        lN[:, 3:] = _limiter((dU * gN[:, 3:]).sum(1), g2, vl)[:, None]
        Qp = QP + lP * (1.0 - w) * dQ                       # owner side ("pos")
        Qn = QN - lN * w * dQ                               # neighbour side ("neg")
        fl, amax = self._kt(Qp, Qn, m.Sf, m.magSf, m.meshPhi)
        flb, amaxb = self._kt(Qb, Qb, m.bSf, m.bmagSf, m.bmeshPhi)
        if self.keep:                                       # for comparisons with OpenFOAM
            self.last = dict(fl=fl, flb=flb, Qp=Qp, Qn=Qn, Qb=Qb, lP=lP, lN=lN)
        # Courant number of this step, with the new time step (centralCourantNo.H)
        s = torch.zeros(m.nc, dtype=DT, device=dev)
        s.index_add_(0, own, amax).index_add_(0, nei, amax).index_add_(0, m.bcell, amaxb)
        self.co = 0.5 * float((s / m.V).max()) * self.dt
        # explicit Euler update of rho, rhoU, rhoE
        div = torch.zeros((m.nc, 5), dtype=DT, device=dev)
        div.index_add_(0, own, fl).index_add_(0, nei, fl, alpha=-1).index_add_(0, m.bcell, flb)
        if m.meshPhi is None:
            fac = self.dt / m.V
            self.rho = self.rho - fac * div[:, 0]
            self.rhoU = self.rhoU - fac[:, None] * div[:, 1:4]
            self.rhoE = self.rhoE - fac * div[:, 4]
        else:                                               # Euler ddt on a moving mesh: (q V - q0 V0)/dt
            rV = 1.0 / m.V
            self.rho = (self.rho * m.V0 - self.dt * div[:, 0]) * rV
            self.rhoU = (self.rhoU * m.V0[:, None] - self.dt * div[:, 1:4]) * rV[:, None]
            self.rhoE = (self.rhoE * m.V0 - self.dt * div[:, 4]) * rV
        so = m.patch["outlet"]
        T_out_old = self.T[m.bcell[so]]
        self.U = self.rhoU / self.rho[:, None]
        self.T = (self.rhoE / self.rho - 0.5 * (self.U * self.U).sum(1)) / cv
        self.p = self.rho * R * self.T
        self._after_step(flb, rho_b, T_out_old)

    # ------------------------------------------------------------------ driver
    def run(self, t_end, log_every=5000, log=print):
        t0 = time.perf_counter()
        n0 = self.n
        while self.t < t_end - 1e-12:
            self.step()
            if not math.isfinite(self.co):
                raise FloatingPointError(f"solution not finite at step {self.n}, t = {self.t}")
            if self.n % log_every == 0:
                el = time.perf_counter() - t0
                F = self.force_log[-1].tolist()
                log(f"step {self.n:7d}  t = {self.t:.6f} s  dt = {self.dt:.3e}  Co = {self.co:.3f}  "
                    f"Fz/p = {2 * F[3] / self.p1:+.5f}  Fx/p = {2 * F[1] / self.p1:+.5f}  "
                    f"{(self.n - n0) * self.m.nc / el / 1e6:.0f} M cell-steps/s")
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def forces(self):
        """Time and force on the half pod [N] (pressure minus the tube pressure), as numpy arrays."""
        a = torch.stack(self.force_log).cpu().numpy()
        return a[:, 0], a[:, 1:4]

    def probes(self):
        t = np.array([q[0] for q in self.probe_log])
        return t, torch.stack([q[1] for q in self.probe_log]).cpu().numpy()
