"""Laminar Navier-Stokes terms of rhoCentralFoam on top of the Euler solver (PyTorch version, euler_gpu.py).

The time step follows rhoCentralFoam.C of OpenFOAM v2606 line by line:

  muEff = mu(T) of the state at the start of the step (Sutherland), tauMC = muEff dev2(T(grad U))
  inviscid update of rho and rhoU (Kurganov-Tadmor fluxes, as the Euler solver);  U* = rhoU / rho
  rho (U - U*) / dt = laplacian(muEff, U) + div(tauMC)                 implicit in U
  sigmaDotU = (muEff_f |S_f| snGrad(U) + S_f . tauMC_f) . (a_pos U_pos + a_neg U_neg)
  inviscid update of rhoE with + div(sigmaDotU);  e* = rhoE / rho - |U|^2 / 2;  T* = e* / cv
  rho (e - e*) / dt = laplacian(alphaEff, e),  alphaEff = kappa(T*) / cv   implicit in e
  p = rho R T

with the schemes of the laminar cases of code/cfd3d/make_case.py: gradients Gauss linear; surface-normal
gradients "limited corrected 0.5" (orthogonal part with 1 / max(n.d, 0.05 |d|), explicit non-orthogonal
correction (n - d coefficient) . grad, limited to the size of the orthogonal part); linear interpolation of
muEff, alphaEff and tauMC; Sutherland viscosity mu = As sqrt(T) / (1 + Ts / T) and the modified Eucken
conductivity kappa = mu cv (1.32 + 1.77 R / cv) of OpenFOAM's sutherlandTransport.

The two implicit equations are solved by Jacobi sweeps. At 100 Pa the diffusion number mu dt / (rho h^2) of the
meshes used here is of the order 1e-4, so each sweep gains about four digits; OpenFOAM stops its Gauss-Seidel
smoother at a relative residual of 0.01, i.e. after one or two sweeps, at residuals of 1e-13 and below.

Boundary conditions as the laminar OpenFOAM cases: pod no-slip (movingWallVelocity when the mesh moves), tube wall
moving at the speed V of the inflow, adiabatic walls (zero-gradient T), symmetry plane, fixed inlet, outlet
zero-gradient in U and e.

Compared with OpenFOAM step by step on the static and on the moving mesh (compare_steps_ns.py,
compare_steps_dyn.py) and over the whole static pair (compare_laminar.py); see README ("Laminar terms").
"""
import math

import torch

from euler_gpu import DT, SMALL, EulerSolver, _limiter


class NSSolver(EulerSolver):
    def __init__(self, mesh, p1, T1, V, As=1.458e-6, Ts=110.4, sweeps=4, limit_coeff=0.5, tube_moving=True, **kw):
        kw.setdefault("pod_bc", "moving")                     # zero velocity on the pod while the mesh is at rest
        super().__init__(mesh, p1, T1, V, **kw)
        self.As, self.Ts, self.sweeps, self.limit_coeff, self.tube_moving = As, Ts, int(sweeps), limit_coeff, tube_moving
        m = mesh
        self.tube = next(n for n in m.patch if n not in ("pod", "inlet", "outlet") and m.patch_type[n] == "wall")
        fixed = torch.zeros(m.nbf, dtype=torch.bool, device=m.dev)   # faces with a prescribed velocity
        for name in ("pod", "inlet") + ((self.tube,) if tube_moving else ()):
            fixed[m.patch[name]] = True
        self.fixedU = fixed
        self.sym = torch.nonzero(m.constraint)[:, 0]
        self.visc_log = []

    # ------------------------------------------------------------------ properties
    def mu(self, T):
        return self.As * torch.sqrt(T) / (1.0 + self.Ts / T)

    def kappa(self, T):
        return self.mu(T) * self.cv * (1.32 + 1.77 * self.R / self.cv)

    # ------------------------------------------------------------------ boundary values
    def _bU(self, U):
        """Boundary velocity for the cell velocity U with the mesh motion of the current step."""
        m = self.m
        Uc = U[m.bcell]
        Ub = Uc - m.bn * (Uc * m.bn).sum(1, keepdim=True)
        s = m.patch["pod"]
        if m.bmeshPhi is None:
            Ub[s] = 0.0
        else:
            Up = (m.Cf_b[s] - m.Cf_b_old[s]) / self.dt
            n = m.bn[s]
            Un = m.bmeshPhi[s] / (m.bmagSf[s] + 1e-300)
            Ub[s] = Up + n * (Un - (n * Up).sum(1))[:, None]
        s = m.patch["inlet"]
        Ub[s] = 0.0
        Ub[s, 0] = self.Vin
        Ub[m.patch["outlet"]] = Uc[m.patch["outlet"]]
        if self.tube_moving:
            s = m.patch[self.tube]
            Ub[s] = 0.0
            Ub[s, 0] = self.Vin
        return Ub

    def _boundary(self, phi_out=None, un_out=None, T_out_old=None):
        super()._boundary(phi_out, un_out, T_out_old)
        if self.tube_moving:
            s = self.m.patch[self.tube]
            self.Ub[s] = 0.0
            self.Ub[s, 0] = self.Vin

    # ------------------------------------------------------------------ operators
    def _grad(self, q, qb):
        """Gauss linear gradient of a cell field with boundary values; q [nc, k] -> [nc, 3, k] (d_i q_k)."""
        m = self.m
        w = m.w[:, None]
        qf = w * q[m.own] + (1.0 - w) * q[m.nei]
        G = torch.zeros((m.nc, 3, q.shape[1]), dtype=DT, device=self.dev)
        tf = m.Sf[:, :, None] * qf[:, None, :]
        G.index_add_(0, m.own, tf).index_add_(0, m.nei, tf, alpha=-1)
        G.index_add_(0, m.bcell, m.bSf[:, :, None] * qb[:, None, :])
        return G / m.V[:, None, None]

    def _face(self, q):
        m = self.m
        w = m.w.reshape((-1,) + (1,) * (q.dim() - 1))
        return w * q[m.own] + (1.0 - w) * q[m.nei]

    def _div(self, f, fb, k):
        m = self.m
        out = torch.zeros((m.nc, k), dtype=DT, device=self.dev)
        return out.index_add_(0, m.own, f).index_add_(0, m.nei, f, alpha=-1).index_add_(0, m.bcell, fb)

    def _sngrad_corr(self, q, G, dc, corr):
        """Limited non-orthogonal correction of the surface-normal gradient on the internal faces, and the
        uncorrected gradient; q [nc, k], G its gradient."""
        m = self.m
        sn = (q[m.nei] - q[m.own]) * dc[:, None]
        c = (corr[:, :, None] * self._face(G)).sum(1)
        lc = self.limit_coeff
        lim = torch.clamp(lc * sn.norm(dim=1) / ((1.0 - lc) * c.norm(dim=1) + SMALL), max=1.0)
        return sn, lim[:, None] * c

    def _ukt(self, Qp, Qn, Sf, magSf, mphi):
        """a_pos U_pos + a_neg U_neg of the Kurganov-Tadmor flux."""
        rp, cp, rUp = Qp[:, 0], Qp[:, 2], Qp[:, 3:6]
        rn, cn, rUn = Qn[:, 0], Qn[:, 2], Qn[:, 3:6]
        Up, Un = rUp / rp[:, None], rUn / rn[:, None]
        fp, fn = (Up * Sf).sum(1), (Un * Sf).sum(1)
        if mphi is not None:
            fp, fn = fp - mphi, fn - mphi
        cSp, cSn = cp * magSf, cn * magSf
        zero = torch.zeros_like(fp)
        ap = torch.maximum(torch.maximum(fp + cSp, fn + cSn), zero)
        am = torch.minimum(torch.minimum(fp - cSp, fn - cSn), zero)
        a_pos = (ap / (ap - am))[:, None]
        return a_pos * Up + (1.0 - a_pos) * Un

    # ------------------------------------------------------------------ one time step
    def step(self):
        m, dev = self.m, self.dev
        R, gam, cv = self.R, self.gam, self.cv
        own, nei, bcell = m.own, m.nei, m.bcell
        self._set_dt_and_move()
        dt = self.dt
        w = m.w[:, None]
        Ub, Tb, pb = self.Ub, self.Tb, self.pb
        rho_b = pb / (R * Tb)
        Q = torch.cat((torch.stack((self.rho, self.T, torch.sqrt(gam * R * self.T)), 1), self.rhoU), 1)
        rl = torch.where(m.constraint, rho_b, self.rho_b_lag)
        Qb = torch.cat((torch.stack((rho_b, Tb, torch.sqrt(gam * R * Tb)), 1), rl[:, None] * Ub), 1)
        self.rho_b_lag = rho_b
        QP, QN = Q[own], Q[nei]
        dQ = QN - QP
        G = torch.zeros((m.nc, 6, 3), dtype=DT, device=dev)
        tf = (QP + (1.0 - w) * dQ)[:, :, None] * m.Sf[:, None, :]
        G.index_add_(0, own, tf).index_add_(0, nei, tf, alpha=-1)
        G.index_add_(0, bcell, Qb[:, :, None] * m.bSf[:, None, :])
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
        Qp = QP + lP * (1.0 - w) * dQ
        Qn = QN - lN * w * dQ
        fl, amax = self._kt(Qp, Qn, m.Sf, m.magSf, m.meshPhi)
        flb, amaxb = self._kt(Qb, Qb, m.bSf, m.bmagSf, m.bmeshPhi)
        if self.keep:                                       # for comparisons with OpenFOAM
            self.last = dict(fl=fl, flb=flb)
        ukt = self._ukt(Qp, Qn, m.Sf, m.magSf, m.meshPhi)
        uktb = Qb[:, 3:6] / Qb[:, 0:1]
        del Qp, Qn, lP, lN, gP, gN, QP, QN, dQ
        s = torch.zeros(m.nc, dtype=DT, device=dev)
        s.index_add_(0, own, amax).index_add_(0, nei, amax).index_add_(0, bcell, amaxb)
        self.co = 0.5 * float((s / m.V).max()) * dt

        # geometry of the surface-normal gradients (follows the mesh)
        nf = m.Sf / m.magSf[:, None]
        dn = (nf * m.d).sum(1)
        dc = 1.0 / torch.maximum(dn, 0.05 * m.d.norm(dim=1))
        corr = nf - m.d * dc[:, None]
        bdc = 1.0 / m.bdelta

        # viscous stress of the old state
        mu, mub = self.mu(self.T), self.mu(Tb)
        muf = self._face(mu)
        # The fluxes above take the boundary momentum that was stored in the step before (rhoU of the boundary),
        # but grad(U) reads the boundary velocity itself, which on the moving pod already is the wall velocity
        # of this step (found by comparison with OpenFOAM on the moving mesh, compare_steps_dyn.py).
        if not getattr(self, "tau_wall_old", False):
            Ub = self._bU(self.U)
        G0 = self._grad(self.U, Ub)                                   # [c, i, j] = d_i U_j
        eye = torch.eye(3, dtype=DT, device=dev)
        dev2T = lambda g: g.transpose(1, 2) - (2.0 / 3.0) * (g[:, 0, 0] + g[:, 1, 1] + g[:, 2, 2])[:, None, None] * eye
        tau = mu[:, None, None] * dev2T(G0)
        G0b = G0[bcell]
        # On the symmetry plane the gradient field carries OpenFOAM's symmetryPlane patch field: its boundary
        # value is the cell value made symmetric, (A + R A R) / 2 with the reflection R = I - 2 n n, before
        # the normal gradient is put in (gaussGrad::correctBoundaryConditions).
        sy = self.sym
        if len(sy):
            a, n = G0b[sy], m.bn[sy]
            na = (n[:, :, None] * a).sum(1)                           # n_k A_kj
            an = (a * n[:, None, :]).sum(2)                           # A_ik n_k
            nan = (na * n).sum(1)
            G0b[sy] = (a - n[:, :, None] * na[:, None, :] - an[:, :, None] * n[:, None, :]
                       + 2.0 * nan[:, None, None] * n[:, :, None] * n[:, None, :])
        snb0 = (Ub - self.U[bcell]) * bdc[:, None]
        G0b = G0b + m.bn[:, :, None] * (snb0 - (m.bn[:, :, None] * G0b).sum(1))[:, None, :]
        taub = mub[:, None, None] * dev2T(G0b)
        tfl = (m.Sf[:, :, None] * self._face(tau)).sum(1)             # S_f . tauMC_f
        tflb = (m.bSf[:, :, None] * taub).sum(1)
        divtau = self._div(tfl, tflb, 3)
        del G0, G0b, tau, taub

        # inviscid update of rho and rhoU
        div = self._div(fl, flb, 5)
        if m.meshPhi is None:
            rV, V0 = 1.0 / m.V, m.V
        else:
            rV, V0 = 1.0 / m.V, m.V0
        rho = (self.rho * V0 - dt * div[:, 0]) * rV
        rhoU = (self.rhoU * V0[:, None] - dt * div[:, 1:4]) * rV[:, None]
        Us = rhoU / rho[:, None]

        # momentum: rho (U - U*) / dt = laplacian(muEff, U) + div(tauMC)
        Ub1 = self._bU(Us)
        A = rho * m.V / dt
        g = muf * m.magSf * dc
        gb = mub * m.bmagSf * bdc
        _, fc = self._sngrad_corr(Us, self._grad(Us, Ub1), dc, corr)
        fc = (muf * m.magSf)[:, None] * fc
        src = self._div(fc, torch.zeros((m.nbf, 3), dtype=DT, device=dev), 3) + divtau
        gfix = torch.where(self.fixedU, gb, torch.zeros_like(gb))
        diag = A.clone().index_add_(0, own, g).index_add_(0, nei, g).index_add_(0, bcell, gfix)
        rhs0 = A[:, None] * Us + src
        rhs0.index_add_(0, bcell, gfix[:, None] * Ub1)
        sy = self.sym
        U = Us
        for _ in range(self.sweeps):
            nb = torch.zeros((m.nc, 3), dtype=DT, device=dev)
            nb.index_add_(0, own, g[:, None] * U[nei]).index_add_(0, nei, g[:, None] * U[own])
            n = m.bn[sy]
            nb.index_add_(0, bcell[sy], -gb[sy, None] * n * (n * U[bcell[sy]]).sum(1, keepdim=True))
            U = (rhs0 + nb) / diag[:, None]
        rhoU = rho[:, None] * U

        # energy: viscous work with the new velocity, then heat conduction
        Ub2 = self._bU(U)
        sn, fc = self._sngrad_corr(U, self._grad(U, Ub2), dc, corr)
        sig = (((muf * m.magSf)[:, None] * (sn + fc) + tfl) * ukt).sum(1)
        sigb = (((mub * m.bmagSf * bdc)[:, None] * (Ub2 - U[bcell]) + tflb) * uktb).sum(1)
        dsig = self._div(sig[:, None], sigb[:, None], 1)[:, 0]
        rhoE = (self.rhoE * V0 - dt * div[:, 4] + dt * dsig) * rV
        es = rhoE / rho - 0.5 * (U * U).sum(1)
        Ts_ = es / cv
        so, si = m.patch["outlet"], m.patch["inlet"]
        T_out_old = self.T[bcell[so]]
        Tb1 = Ts_[bcell].clone()
        Tb1[si] = self.T1
        inflow = flb[so, 0] < 0
        Tb1[so] = torch.where(inflow, torch.full_like(Tb1[so], self.T1), Tb1[so])
        al, alb = self.kappa(Ts_) / cv, self.kappa(Tb1) / cv
        alf = self._face(al)
        eb = cv * Tb1
        ge = alf * m.magSf * dc
        fixe = torch.zeros(m.nbf, dtype=torch.bool, device=dev)
        fixe[si] = True
        fixe[so] = inflow
        geb = torch.where(fixe, alb * m.bmagSf * bdc, torch.zeros_like(alb))
        _, fce = self._sngrad_corr(es[:, None], self._grad(es[:, None], eb[:, None]), dc, corr)
        srce = self._div((alf * m.magSf)[:, None] * fce, torch.zeros((m.nbf, 1), dtype=DT, device=dev), 1)[:, 0]
        diage = A.clone().index_add_(0, own, ge).index_add_(0, nei, ge).index_add_(0, bcell, geb)
        rhse = (A * es + srce).index_add_(0, bcell, geb * eb)
        e = es
        for _ in range(self.sweeps):
            nb = torch.zeros(m.nc, dtype=DT, device=dev)
            nb.index_add_(0, own, ge * e[nei]).index_add_(0, nei, ge * e[own])
            e = (rhse + nb) / diage

        self.rho, self.rhoU, self.U = rho, rhoU, U
        self.T = e / cv
        self.rhoE = rho * (e + 0.5 * (U * U).sum(1))
        self.p = rho * R * self.T
        self._after_step(flb, rho_b, T_out_old)

    def _after_step(self, flb, rho_b, T_out_old):
        super()._after_step(flb, rho_b, T_out_old)
        if self.n % self.force_every == 0:
            # viscous force on the pod (half model) [N] as OpenFOAM's forces function object:
            # S_b . devRhoReff with devRhoReff = -mu dev(twoSymm(grad U)) at the boundary
            m = self.m
            sp = m.patch["pod"]
            c = m.bcell[sp]
            n = m.bn[sp]
            g = self._grad(self.U, self.Ub)[c]
            sn = (self.Ub[sp] - self.U[c]) / m.bdelta[sp][:, None]
            g = g + n[:, :, None] * (sn - (n[:, :, None] * g).sum(1))[:, None, :]
            tr = g[:, 0, 0] + g[:, 1, 1] + g[:, 2, 2]
            eye = torch.eye(3, dtype=DT, device=self.dev)
            tw = g + g.transpose(1, 2) - (2.0 / 3.0) * tr[:, None, None] * eye
            Fv = -self.mu(self.Tb[sp])[:, None] * (m.bSf[sp][:, :, None] * tw).sum(1)
            self.visc_log.append(Fv.sum(0))

    def viscous_forces(self):
        return torch.stack(self.visc_log).cpu().numpy() if self.visc_log else None
