"""Wall friction for the Euler solver, with the friction closure of the reduced-order model.

The 3D simulations of the paper are inviscid (slip walls). This module adds the shear stress of the walls as a
source of the Euler equations in the cells next to the pod and next to the tube wall along the pod, with the
law that the reduced-order model uses (code/hyperloop_tube_ems/aero_rom.py, AeroROM.cf and rhs):

  tau = 1/2 rho c_f |u_t| u_t          u_t: velocity of the gas relative to the wall, tangential part
  c_f = max(0.664 Re_x^-1/2, 24 / Re_D)     for Re_x < Re_tr = 5e5     (developing or developed laminar layer)
        max(0.0592 Re_x^-1/5, 24 / Re_D)    otherwise                  (turbulent layer)
        at most 0.05;  Re_x = rho |u_t| x / mu + 1 with x from the nose tip,  Re_D = rho |u_t| D_h / mu + 1
        with D_h = 2 H, H the local gap between pod and tube (4 A / perimeter of an annular sector)
  pod wall at rest, tube wall moving at V (frame of the pod); the tube wall does the work tau . V on the gas;
  no friction ahead of the nose and behind the tail (0 <= x <= L), as in the reduced-order model.

The Euler equations with this source keep their similarity in the tube pressure as long as c_f is that of the
pressure meant: the runs are made at the tube pressure of the Euler runs (100 Pa) and the Reynolds numbers are
evaluated with the density multiplied by p_friction / p_run. friction["p"] = 101325 thus gives the flow at
1 atm (turbulent layer), friction["p"] = 100 the laminar closure at 100 Pa.

Use: a mixin in front of the solver class,

    Solver = friction_class(EulerSolverK)          # or EulerSolver (PyTorch version of the same update)
    sol = Solver(mesh, p, T, V, ..., friction=friction_args(case_json))

case.json: "wall_friction": {"p": 101325.0}  (optional: "Re_tr", "cf_const", "scale", "tube": false).
The friction force on the half pod is logged at the times of the pressure force (viscous_forces(), written as
Fv in forces.npz like the shear force of the laminar runs).

The source is applied after the inviscid update of each step (first-order splitting, as the explicit Euler step
itself): momentum and total energy of the wall cells change, density does not. Kinetic energy taken out at the
pod wall stays in the gas as heat, because the total energy of the cell is not changed there.
"""
import numpy as np
import torch

import cuda_rt
from euler_gpu import DT

SRC = r'''
__device__ __forceinline__ double mu_suth(double T) { return 1.458e-6*sqrt(T)/(1.0 + 110.4/T); }

__device__ __forceinline__ double cf_rom(double rho, double U, double mu, double x, double Dh, double Retr, double cfc)
{
    if (cfc >= 0.0) return cfc;
    double Rex = rho*U*x/mu + 1.0;
    double ReD = rho*U*Dh/mu + 1.0;
    double c = (Rex < Retr) ? fmax(0.664/sqrt(Rex), 24.0/ReD) : fmax(0.0592*pow(Rex, -0.2), 24.0/ReD);
    return fmin(c, 0.05);
}

// one thread per cell that has friction faces: sum of the wall shear of its faces, update of the cell
extern "C" __global__ void wall_friction(int ncf, const int* fcell, const int* fptr, const int* fb, const int* fkind,
                                         const double* bSf, const double* bmagSf, const double* Cfb, const double* V,
                                         double Rt, double ec, double L, double Ln, double Lt, double rp,
                                         double Vwall, double pscale, double Retr, double cfc, double scale,
                                         double dt, double R, double cv, double gam,
                                         double* cons, double* Q, double* p, double* U, double* shear)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ncf) return;
    int c = fcell[i];
    double rho = cons[5*c], mx = cons[5*c + 1], my = cons[5*c + 2], mz = cons[5*c + 3], rE = cons[5*c + 4];
    double ux = mx/rho, uy = my/rho, uz = mz/rho;
    double mu = mu_suth(Q[6*c + 1]);
    double dmx = 0.0, dmy = 0.0, dmz = 0.0, dE = 0.0;
    for (int j = fptr[i]; j < fptr[i + 1]; ++j)
    {
        int b = fb[j];
        double A = bmagSf[b];
        double nx = bSf[3*b]/A, ny = bSf[3*b + 1]/A, nz = bSf[3*b + 2]/A;
        double x = Cfb[3*b], y = Cfb[3*b + 1], z = Cfb[3*b + 2] - ec;
        double rr = sqrt(y*y + z*z);
        double H, wx = 0.0;
        if (fkind[j] == 0)
        {   // pod: gap along the ray from the pod axis to the tube wall
            double cps = (rr > 1e-12) ? z/rr : 1.0;
            H = -ec*cps + sqrt(Rt*Rt - ec*ec*(1.0 - cps*cps)) - rr;
        }
        else
        {   // tube wall: distance to the pod surface along the ray from the pod axis
            double a = (Ln - x)/Ln, t = (x - (L - Lt))/Lt;
            double r_pod = (x < Ln) ? rp*sqrt(fmax(1.0 - a*a, 0.0)) : ((x > L - Lt) ? rp*sqrt(fmax(1.0 - t*t, 0.0)) : rp);
            H = rr - r_pod;
            wx = Vwall;
        }
        double rx = ux - wx, ry = uy, rz = uz;
        double un = rx*nx + ry*ny + rz*nz;
        rx -= un*nx; ry -= un*ny; rz -= un*nz;
        double Ut = sqrt(rx*rx + ry*ry + rz*rz) + 1e-9;
        double cf = scale*cf_rom(pscale*rho, Ut, mu, fmax(x, 0.0), 2.0*fmax(H, 1e-6), Retr, cfc);
        double k = 0.5*rho*cf*Ut*A;                      // force of the wall on the gas: -k u_t
        double fx = -k*rx, fy = -k*ry, fz = -k*rz;
        dmx += fx; dmy += fy; dmz += fz;
        dE += fx*wx;                                     // work of the moving wall
        shear[3*j] = -fx; shear[3*j + 1] = -fy; shear[3*j + 2] = -fz;      // force of the gas on the wall
    }
    double f = dt/V[c];
    mx += f*dmx; my += f*dmy; mz += f*dmz; rE += f*dE;
    cons[5*c + 1] = mx; cons[5*c + 2] = my; cons[5*c + 3] = mz; cons[5*c + 4] = rE;
    ux = mx/rho; uy = my/rho; uz = mz/rho;
    double Tn = (rE/rho - 0.5*(ux*ux + uy*uy + uz*uz))/cv;
    Q[6*c + 1] = Tn; Q[6*c + 2] = sqrt(gam*R*Tn); Q[6*c + 3] = mx; Q[6*c + 4] = my; Q[6*c + 5] = mz;
    p[c] = rho*R*Tn;
    U[3*c] = ux; U[3*c + 1] = uy; U[3*c + 2] = uz;
}
'''

_MODULE = None


def module():
    global _MODULE
    if _MODULE is None:
        _MODULE = cuda_rt.Module(SRC)
    return _MODULE


def friction_args(md):
    """The friction block of a case.json with what the solver needs from the rest of it."""
    return dict(md["wall_friction"], geo=md["mesh"]["geo"], V=md["V"], p_run=md["p"], zs=md.get("zs", 0.0))


class WallFriction:
    """Mixin in front of EulerSolver or EulerSolverK: wall shear of pod and tube as a source after every step."""

    def __init__(self, mesh, *args, friction=None, **kw):
        super().__init__(mesh, *args, **kw)
        fr = dict(friction or {})
        geo = fr["geo"]
        self.f_geo = (float(geo["R"]), float(geo["e0"]) + float(fr.get("zs", 0.0)), float(geo["L"]), float(geo["Ln"]), float(geo["Lt"]),
                      float(geo["R"]) * float(np.sqrt(geo["beta"])))
        self.f_V = float(fr["V"])
        self.f_pscale = float(fr.get("p", fr["p_run"])) / float(fr["p_run"])
        self.f_Retr = float(fr.get("Re_tr", 5e5))
        self.f_cfc = float(fr["cf_const"]) if fr.get("cf_const") is not None else -1.0
        self.f_scale = float(fr.get("scale", 1.0))
        m, dev = mesh, mesh.dev
        L = self.f_geo[2]
        sp = m.patch["pod"]
        x = m.Cf_b[:, 0]
        pod = torch.arange(sp.start, sp.stop, device=dev)
        pod = pod[(x[pod] >= 0.0) & (x[pod] <= L)]
        faces, kinds = [pod], [torch.zeros_like(pod)]
        if fr.get("tube", True):
            name = next(n for n in m.patch if n not in ("pod", "inlet", "outlet") and m.patch_type[n] == "wall")
            st = m.patch[name]
            tube = torch.arange(st.start, st.stop, device=dev)
            tube = tube[(x[tube] >= 0.0) & (x[tube] <= L)]
            faces.append(tube)
            kinds.append(torch.ones_like(tube))
        fb, kind = torch.cat(faces), torch.cat(kinds)
        cell = m.bcell[fb]
        order = torch.argsort(cell, stable=True)
        fb, kind, cell = fb[order], kind[order], cell[order]
        ucell, cnt = torch.unique_consecutive(cell, return_counts=True)
        ptr = torch.zeros(len(ucell) + 1, dtype=torch.int64, device=dev)
        ptr[1:] = torch.cumsum(cnt, 0)
        i32 = lambda a: a.to(torch.int32).contiguous()
        self.f_cell, self.f_ptr, self.f_b, self.f_kind = i32(ucell), i32(ptr), i32(fb), i32(kind)
        self.f_bl, self.f_cl, self.f_slot = fb, cell, torch.repeat_interleave(torch.arange(len(ucell), device=dev), cnt)
        self.f_pod = torch.nonzero(kind == 0)[:, 0]
        self.f_shear = torch.zeros((len(fb), 3), dtype=DT, device=dev)
        self.visc_log = []
        self.f_info = dict(faces_pod=int((kind == 0).sum()), faces_tube=int((kind == 1).sum()), cells=int(len(ucell)))

    # ------------------------------------------------------------------ the source
    def _ec(self):
        """Height of the pod axis now: e0 (+ static offset) + heave of the moving mesh."""
        return self.f_geo[1] + float(getattr(self.m, "z", 0.0) or 0.0)

    def _friction_faces(self):
        """Force of the wall on the gas at every friction face and the work of the moving wall (PyTorch form of
        the kernel; used by the PyTorch solver and by the test)."""
        m = self.m
        Rt, _, L, Ln, Lt, rp = self.f_geo
        ec = self._ec()
        b, c = self.f_bl, self.f_cl
        A = m.bmagSf[b]
        n = m.bSf[b] / A[:, None]
        x, y, z = m.Cf_b[b, 0], m.Cf_b[b, 1], m.Cf_b[b, 2] - ec
        rr = torch.sqrt(y * y + z * z)
        cps = torch.where(rr > 1e-12, z / rr.clamp_min(1e-300), torch.ones_like(rr))
        Hp = -ec * cps + torch.sqrt(Rt * Rt - ec * ec * (1.0 - cps * cps)) - rr
        a, t = (Ln - x) / Ln, (x - (L - Lt)) / Lt
        r_pod = torch.where(x < Ln, rp * torch.sqrt((1.0 - a * a).clamp_min(0.0)),
                            torch.where(x > L - Lt, rp * torch.sqrt((1.0 - t * t).clamp_min(0.0)), torch.full_like(x, rp)))
        tube = self.f_kind == 1
        H = torch.where(tube, rr - r_pod, Hp)
        wx = torch.where(tube, torch.full_like(x, self.f_V), torch.zeros_like(x))
        rho = self.rho[c]
        u = self.rhoU[c] / rho[:, None]
        r = u.clone()
        r[:, 0] -= wx
        r = r - (r * n).sum(1, keepdim=True) * n
        Ut = torch.sqrt((r * r).sum(1)) + 1e-9
        T = self.T[c]
        mu = 1.458e-6 * torch.sqrt(T) / (1.0 + 110.4 / T)
        if self.f_cfc >= 0.0:
            cf = torch.full_like(Ut, self.f_cfc)
        else:
            Rex = self.f_pscale * rho * Ut * x.clamp_min(0.0) / mu + 1.0
            ReD = self.f_pscale * rho * Ut * 2.0 * H.clamp_min(1e-6) / mu + 1.0
            cf = torch.where(Rex < self.f_Retr, torch.maximum(0.664 / torch.sqrt(Rex), 24.0 / ReD),
                             torch.maximum(0.0592 * Rex ** -0.2, 24.0 / ReD)).clamp_max(0.05)
        k = 0.5 * rho * self.f_scale * cf * Ut * A
        F = -k[:, None] * r
        return F, F[:, 0] * wx, cf

    def _apply_friction(self):
        m = self.m
        if hasattr(self, "cons"):                           # kernel solver: state in cons, Q, p, U
            Rt, _, L, Ln, Lt, rp = self.f_geo
            module().launch("wall_friction", len(self.f_cell), len(self.f_cell), self.f_cell, self.f_ptr, self.f_b, self.f_kind,
                            m.bSf, m.bmagSf, m.Cf_b, m.V, Rt, self._ec(), L, Ln, Lt, rp, self.f_V, self.f_pscale, self.f_Retr,
                            self.f_cfc, self.f_scale, self.dt, self.R, self.cv, self.gam, self.cons, self.Q, self.p, self.U,
                            self.f_shear)
            return
        F, W, _ = self._friction_faces()
        nc = len(self.f_cell)
        dM = torch.zeros((nc, 3), dtype=DT, device=self.dev).index_add_(0, self.f_slot, F)
        dE = torch.zeros(nc, dtype=DT, device=self.dev).index_add_(0, self.f_slot, W)
        cells = self.f_cell.long()
        f = self.dt / m.V[cells]
        self.rhoU = self.rhoU.index_add(0, cells, f[:, None] * dM)
        self.rhoE = self.rhoE.index_add(0, cells, f * dE)
        self.U = self.rhoU / self.rho[:, None]
        self.T = (self.rhoE / self.rho - 0.5 * (self.U * self.U).sum(1)) / self.cv
        self.p = self.rho * self.R * self.T
        self.f_shear = -F

    def _after_step(self, flb, rho_b, T_out_old):
        self._apply_friction()
        super()._after_step(flb, rho_b, T_out_old)
        if self.n % self.force_every == 0:
            self.visc_log.append(self.f_shear[self.f_pod].sum(0))

    def viscous_forces(self):
        """Friction force of the gas on the half pod [N] at the times of forces()."""
        return torch.stack(self.visc_log).cpu().numpy() if self.visc_log else None


def friction_class(base):
    """The solver class `base` with the wall friction in front of it."""
    return type("Friction" + base.__name__, (WallFriction, base), {})
