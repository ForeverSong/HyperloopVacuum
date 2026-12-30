"""The time step of euler_gpu.EulerSolver as four CUDA kernels (compiled at run time, cuda_rt.py).

Same algorithm and the same order of operations as the PyTorch version, but each stage is one pass:
  grad_cells    Gauss linear gradients of rho, T, c, rhoU, cell by cell over the faces of the cell
  flux_int      Minmod / MinmodV (or, face by face, vanLeer / vanLeerV) reconstruction and Kurganov
                flux on every internal face
  flux_bnd      Kurganov flux on every boundary face from the boundary values
  update_cells  divergence, explicit Euler step, primitive variables and the Courant sum of each cell
Cells gather from their faces (no atomic additions), in the face order of OpenFOAM, so the sums are
formed in the order of a serial OpenFOAM run. Boundary values and the time-step control stay in
PyTorch (euler_gpu.py). Floating-point contraction is off (--fmad=false).
"""
import numpy as np
import torch

import cuda_rt
from euler_gpu import DT, EulerSolver, Mesh

SRC = r'''
__device__ __forceinline__ double lim(double gc, double df, int vl)
{
    // Minmod limiter max(min(r, 1), 0) with r of OpenFOAM's NVDTVD::r, sign(0) = +1;
    // with vl != 0 the vanLeer limiter (r + |r|)/(1 + |r|) of the same r
    if (fabs(gc) >= 1000.0*fabs(df))
    {
        // NVDTVD::r returns 2*1000*sign(gc)*sign(df) - 1 here, that is 1999 or -2001
        int same = (gc >= 0.0) == (df >= 0.0);
        if (!vl) return same ? 1.0 : 0.0;
        return same ? (1999.0 + 1999.0)/(1.0 + 1999.0) : 0.0;
    }
    double r = 2.0*(gc/df) - 1.0;
    if (!vl) return fmax(fmin(r, 1.0), 0.0);
    double a = fabs(r);
    return (r + a)/(1.0 + a);
}

__device__ __forceinline__ void kt(const double* Qp, const double* Qn, const double* S, double magS,
                                   double mphi, int moving, double R, double cv, double* fl, double* amax)
{
    double rp = Qp[0], Tp = Qp[1], cp = Qp[2];
    double rn = Qn[0], Tn = Qn[1], cn = Qn[2];
    double upx = Qp[3]/rp, upy = Qp[4]/rp, upz = Qp[5]/rp;
    double unx = Qn[3]/rn, uny = Qn[4]/rn, unz = Qn[5]/rn;
    double pp = rp*R*Tp, pn = rn*R*Tn;
    double fp = upx*S[0] + upy*S[1] + upz*S[2];
    double fn = unx*S[0] + uny*S[1] + unz*S[2];
    if (moving) { fp -= mphi; fn -= mphi; }
    double cSp = cp*magS, cSn = cn*magS;
    double ap = fmax(fmax(fp + cSp, fn + cSn), 0.0);
    double am = fmin(fmin(fp - cSp, fn - cSn), 0.0);
    double a_pos = ap/(ap - am);
    double aSf = am*a_pos;
    double a_neg = 1.0 - a_pos;
    double afp = fp*a_pos - aSf, afn = fn*a_neg + aSf;
    *amax = fmax(fabs(afp), fabs(afn));
    double pf = a_pos*pp + a_neg*pn;
    fl[0] = afp*rp + afn*rn;
    fl[1] = afp*Qp[3] + afn*Qn[3] + pf*S[0];
    fl[2] = afp*Qp[4] + afn*Qn[4] + pf*S[1];
    fl[3] = afp*Qp[5] + afn*Qn[5] + pf*S[2];
    double Ep = rp*(cv*Tp + 0.5*(upx*upx + upy*upy + upz*upz)) + pp;
    double En = rn*(cv*Tn + 0.5*(unx*unx + uny*uny + unz*unz)) + pn;
    double fe = afp*Ep + afn*En + aSf*(pp - pn);
    if (moving) fe = fe + mphi*pf;
    fl[4] = fe;
}

extern "C" __global__ void grad_cells(int nc, const int* cptr, const int* cface, const int* own, const int* nei,
                                      int nif, const double* Q, const double* Qb, const double* Sf,
                                      const double* bSf, const double* w, const double* V, double* G)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double s[18];
    for (int m = 0; m < 18; ++m) s[m] = 0.0;
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif)
        {
            int P = own[f], N = nei[f];
            double wf = w[f];
            const double* S = Sf + 3*f;
            const double* QP = Q + 6*P;
            const double* QN = Q + 6*N;
            if (P == c)
            {
                for (int k = 0; k < 6; ++k)
                {
                    double qf = wf*(QP[k] - QN[k]) + QN[k];
                    s[3*k] += S[0]*qf; s[3*k + 1] += S[1]*qf; s[3*k + 2] += S[2]*qf;
                }
            }
            else
            {
                for (int k = 0; k < 6; ++k)
                {
                    double qf = wf*(QP[k] - QN[k]) + QN[k];
                    s[3*k] -= S[0]*qf; s[3*k + 1] -= S[1]*qf; s[3*k + 2] -= S[2]*qf;
                }
            }
        }
        else
        {
            int b = f - nif;
            const double* S = bSf + 3*b;
            const double* q = Qb + 6*b;
            for (int k = 0; k < 6; ++k)
            {
                s[3*k] += S[0]*q[k]; s[3*k + 1] += S[1]*q[k]; s[3*k + 2] += S[2]*q[k];
            }
        }
    }
    double v = V[c];
    for (int m = 0; m < 18; ++m) G[18*c + m] = s[m]/v;
}

extern "C" __global__ void flux_int(int nif, const int* own, const int* nei, const double* Q, const double* G,
                                    const double* Sf, const double* magSf, const double* w, const double* d,
                                    const double* mphi, int moving, double R, double cv,
                                    int limiter, const int* vlm, double* fl, double* amax)
{
    // limiter == 0: Minmod on every face; otherwise vanLeer on the faces with vlm[f] != 0
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nif) return;
    int vl = limiter ? vlm[f] : 0;
    int P = own[f], N = nei[f];
    const double* QP = Q + 6*P;
    const double* QN = Q + 6*N;
    const double* GP = G + 18*P;
    const double* GN = G + 18*N;
    double dx = d[3*f], dy = d[3*f + 1], dz = d[3*f + 2];
    double wf = w[f];
    double dQ[6], gP[6], gN[6], Qp[6], Qn[6];
    for (int k = 0; k < 6; ++k)
    {
        dQ[k] = QN[k] - QP[k];
        gP[k] = GP[3*k]*dx + GP[3*k + 1]*dy + GP[3*k + 2]*dz;
        gN[k] = GN[3*k]*dx + GN[3*k + 1]*dy + GN[3*k + 2]*dz;
    }
    for (int k = 0; k < 3; ++k)
    {
        Qp[k] = QP[k] + lim(gP[k], dQ[k], vl)*(1.0 - wf)*dQ[k];
        Qn[k] = QN[k] - lim(gN[k], dQ[k], vl)*wf*dQ[k];
    }
    double g2 = dQ[3]*dQ[3] + dQ[4]*dQ[4] + dQ[5]*dQ[5];
    double lp = lim(dQ[3]*gP[3] + dQ[4]*gP[4] + dQ[5]*gP[5], g2, vl);
    double ln = lim(dQ[3]*gN[3] + dQ[4]*gN[4] + dQ[5]*gN[5], g2, vl);
    for (int k = 3; k < 6; ++k)
    {
        Qp[k] = QP[k] + lp*(1.0 - wf)*dQ[k];
        Qn[k] = QN[k] - ln*wf*dQ[k];
    }
    kt(Qp, Qn, Sf + 3*f, magSf[f], moving ? mphi[f] : 0.0, moving, R, cv, fl + 5*f, amax + f);
}

extern "C" __global__ void flux_bnd(int nbf, const double* Qb, const double* bSf, const double* bmagSf,
                                    const double* bmphi, int moving, double R, double cv, double* flb, double* amaxb)
{
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nbf) return;
    kt(Qb + 6*b, Qb + 6*b, bSf + 3*b, bmagSf[b], moving ? bmphi[b] : 0.0, moving, R, cv, flb + 5*b, amaxb + b);
}

extern "C" __global__ void update_cells(int nc, const int* cptr, const int* cface, const int* own, int nif,
                                        const double* fl, const double* flb, const double* amax, const double* amaxb,
                                        const double* V, const double* V0, double dt, double R, double cv, double gam,
                                        double* cons, double* Q, double* p, double* U, double* cosum)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double div[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double s = 0.0;
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif)
        {
            const double* x = fl + 5*f;
            if (own[f] == c) { for (int k = 0; k < 5; ++k) div[k] += x[k]; }
            else             { for (int k = 0; k < 5; ++k) div[k] -= x[k]; }
            s += amax[f];
        }
        else
        {
            const double* x = flb + 5*(f - nif);
            for (int k = 0; k < 5; ++k) div[k] += x[k];
            s += amaxb[f - nif];
        }
    }
    double v = V[c], v0 = V0[c];
    cosum[c] = s/v;
    // Euler ddt as the fvMatrix of OpenFOAM: diagonal V/dt, source q0 V0/dt - V (div/V)
    double rdt = 1.0/dt;
    double* q = cons + 5*c;
    for (int k = 0; k < 5; ++k) q[k] = (rdt*q[k]*v0 - v*(div[k]/v))/(rdt*v);
    double rho = q[0];
    double ux = q[1]/rho, uy = q[2]/rho, uz = q[3]/rho;
    double T = (q[4]/rho - 0.5*(ux*ux + uy*uy + uz*uz))/cv;
    double* y = Q + 6*c;
    y[0] = rho; y[1] = T; y[2] = sqrt(gam*R*T); y[3] = q[1]; y[4] = q[2]; y[5] = q[3];
    p[c] = rho*R*T;
    U[3*c] = ux; U[3*c + 1] = uy; U[3*c + 2] = uz;
}

// ---------------------------------------------------------------------------------------- geometry
extern "C" __global__ void face_geom(int nf, const int* fptr, const int* fpts, const double* P, const double* Pold,
                                     const double* Cf_old, int moving, double dt,
                                     double* Sf, double* magSf, double* Cf, double* mphi)
{
    // Face centre and area vector as primitiveMesh::makeFaceCentresAndAreas; with moving != 0 also the
    // mesh flux (swept volume / dt) as face::sweptVol: fan about the face centre, each prism between the
    // old and the new fan triangle as (mean vertex displacement) . [(N0 + N1)/4 - Q/12].
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nf) return;
    int j0 = fptr[f], j1 = fptr[f + 1];
    int k = j1 - j0;
    double cx, cy, cz, sx, sy, sz;
    if (k == 3)
    {
        const double* a = P + 3*fpts[j0];
        const double* b = P + 3*fpts[j0 + 1];
        const double* c = P + 3*fpts[j0 + 2];
        cx = (1.0/3.0)*(a[0] + b[0] + c[0]); cy = (1.0/3.0)*(a[1] + b[1] + c[1]); cz = (1.0/3.0)*(a[2] + b[2] + c[2]);
        double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        sx = 0.5*(uy*vz - uz*vy); sy = 0.5*(uz*vx - ux*vz); sz = 0.5*(ux*vy - uy*vx);
    }
    else
    {
        const double* q = P + 3*fpts[j0];
        double mx = q[0], my = q[1], mz = q[2];
        for (int j = j0 + 1; j < j1; ++j) { q = P + 3*fpts[j]; mx += q[0]; my += q[1]; mz += q[2]; }
        mx /= k; my /= k; mz /= k;
        double nx = 0.0, ny = 0.0, nz = 0.0, sA = 0.0, ax = 0.0, ay = 0.0, az = 0.0;
        for (int j = j0; j < j1; ++j)
        {
            const double* a = P + 3*fpts[j];
            const double* b = P + 3*fpts[(j + 1 < j1) ? j + 1 : j0];
            double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
            double vx = mx - a[0], vy = my - a[1], vz = mz - a[2];
            double tx = uy*vz - uz*vy, ty = uz*vx - ux*vz, tz = ux*vy - uy*vx;
            double an = sqrt(tx*tx + ty*ty + tz*tz);
            nx += tx; ny += ty; nz += tz; sA += an;
            ax += an*(a[0] + b[0] + mx); ay += an*(a[1] + b[1] + my); az += an*(a[2] + b[2] + mz);
        }
        cx = (1.0/3.0)*ax/sA; cy = (1.0/3.0)*ay/sA; cz = (1.0/3.0)*az/sA;
        sx = 0.5*nx; sy = 0.5*ny; sz = 0.5*nz;
    }
    if (moving)
    {
        const double* A0 = Cf_old + 3*f;
        double dax = cx - A0[0], day = cy - A0[1], daz = cz - A0[2];
        double sv = 0.0;
        for (int j = j0; j < j1; ++j)
        {
            int ib = fpts[j], ic = fpts[(j + 1 < j1) ? j + 1 : j0];
            const double* b0 = Pold + 3*ib; const double* c0 = Pold + 3*ic;
            const double* b1 = P + 3*ib;    const double* c1 = P + 3*ic;
            double ux = b0[0] - A0[0], uy = b0[1] - A0[1], uz = b0[2] - A0[2];
            double vx = c0[0] - A0[0], vy = c0[1] - A0[1], vz = c0[2] - A0[2];
            double n0x = uy*vz - uz*vy, n0y = uz*vx - ux*vz, n0z = ux*vy - uy*vx;
            ux = b1[0] - cx; uy = b1[1] - cy; uz = b1[2] - cz;
            vx = c1[0] - cx; vy = c1[1] - cy; vz = c1[2] - cz;
            double n1x = uy*vz - uz*vy, n1y = uz*vx - ux*vz, n1z = ux*vy - uy*vx;
            double dbx = b1[0] - b0[0] - dax, dby = b1[1] - b0[1] - day, dbz = b1[2] - b0[2] - daz;
            double dcx = c1[0] - c0[0] - dax, dcy = c1[1] - c0[1] - day, dcz = c1[2] - c0[2] - daz;
            double qx = dby*dcz - dbz*dcy, qy = dbz*dcx - dbx*dcz, qz = dbx*dcy - dby*dcx;
            double wx = dax + (dbx + dcx)/3.0, wy = day + (dby + dcy)/3.0, wz = daz + (dbz + dcz)/3.0;
            sv += wx*(0.25*(n0x + n1x) - qx/12.0) + wy*(0.25*(n0y + n1y) - qy/12.0) + wz*(0.25*(n0z + n1z) - qz/12.0);
        }
        mphi[f] = sv/dt;
    }
    Sf[3*f] = sx; Sf[3*f + 1] = sy; Sf[3*f + 2] = sz;
    magSf[f] = sqrt(sx*sx + sy*sy + sz*sz);
    Cf[3*f] = cx; Cf[3*f + 1] = cy; Cf[3*f + 2] = cz;
}

extern "C" __global__ void cell_geom(int nc, const int* cptr, const int* cface, const int* own, int nif,
                                     const double* Sf, const double* Cf, double* V, double* C)
{
    // primitiveMesh::makeCellCentresAndVols: pyramids to the mean of the face centres; faces the cell
    // owns first, then the faces of which it is the neighbour, as OpenFOAM adds them
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    int j0 = cptr[c], j1 = cptr[c + 1];
    double ex = 0.0, ey = 0.0, ez = 0.0;
    for (int pass = 0; pass < 2; ++pass)
        for (int j = j0; j < j1; ++j)
        {
            int f = cface[j];
            int isOwn = (f >= nif) || (own[f] == c);
            if (isOwn == (pass == 0)) { ex += Cf[3*f]; ey += Cf[3*f + 1]; ez += Cf[3*f + 2]; }
        }
    int n = j1 - j0;
    ex /= n; ey /= n; ez /= n;
    double v3 = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
    for (int pass = 0; pass < 2; ++pass)
        for (int j = j0; j < j1; ++j)
        {
            int f = cface[j];
            int isOwn = (f >= nif) || (own[f] == c);
            if (isOwn != (pass == 0)) continue;
            const double* S = Sf + 3*f;
            const double* cf = Cf + 3*f;
            double pyr = isOwn ? S[0]*(cf[0] - ex) + S[1]*(cf[1] - ey) + S[2]*(cf[2] - ez)
                               : S[0]*(ex - cf[0]) + S[1]*(ey - cf[1]) + S[2]*(ez - cf[2]);
            sx += pyr*((3.0/4.0)*cf[0] + (1.0/4.0)*ex);
            sy += pyr*((3.0/4.0)*cf[1] + (1.0/4.0)*ey);
            sz += pyr*((3.0/4.0)*cf[2] + (1.0/4.0)*ez);
            v3 += pyr;
        }
    C[3*c] = sx/v3; C[3*c + 1] = sy/v3; C[3*c + 2] = sz/v3;
    V[c] = v3*(1.0/3.0);
}

extern "C" __global__ void face_weights(int nif, const int* own, const int* nei, const double* Sf, const double* Cf,
                                        const double* C, double* w, double* d)
{
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nif) return;
    const double* S = Sf + 3*f;
    const double* cf = Cf + 3*f;
    const double* cP = C + 3*own[f];
    const double* cN = C + 3*nei[f];
    double sO = fabs(S[0]*(cf[0] - cP[0]) + S[1]*(cf[1] - cP[1]) + S[2]*(cf[2] - cP[2]));
    double sN = fabs(S[0]*(cN[0] - cf[0]) + S[1]*(cN[1] - cf[1]) + S[2]*(cN[2] - cf[2]));
    w[f] = sN/(sO + sN);
    d[3*f] = cN[0] - cP[0]; d[3*f + 1] = cN[1] - cP[1]; d[3*f + 2] = cN[2] - cP[2];
}
'''

_MODULE = None


def module():
    global _MODULE
    if _MODULE is None:
        _MODULE = cuda_rt.Module(SRC)
    return _MODULE


def cell_faces(mesh):
    """Faces of every cell in ascending face order (internal faces, then boundary faces numbered
    after them), as offsets (nc + 1) and face numbers, 32-bit."""
    own, nei, bc = (x.cpu().numpy() for x in (mesh.own, mesh.nei, mesh.bcell))
    cells = np.concatenate((own, nei, bc))
    faces = np.concatenate((np.arange(mesh.nif), np.arange(mesh.nif), mesh.nif + np.arange(mesh.nbf)))
    o = np.lexsort((faces, cells))
    ptr = np.zeros(mesh.nc + 1, np.int64)
    np.cumsum(np.bincount(cells, minlength=mesh.nc), out=ptr[1:])
    i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.int32), device=mesh.dev)
    return i32(ptr), i32(faces[o])


class MeshK(Mesh):
    """Mesh with the geometry and the swept volumes computed by CUDA kernels, in fixed arrays."""

    def __init__(self, raw, device="cuda"):
        dev = torch.device(device)
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.int32), device=dev)
        self.fptr, self.fpts = i32(raw["face_offsets"]), i32(raw["face_labels"])
        self._ready = False
        self._no_fan_lists = True                          # the kernels walk the faces themselves
        super().__init__(raw, device)

    def _prepare(self):
        dev, nf, nc, nif = self.dev, self.nf, self.nc, self.nif
        self.K = module()
        self.cptr, self.cface = cell_faces(self)
        self.own32, self.nei32 = self.own.to(torch.int32), self.nei.to(torch.int32)
        z = lambda *shape: torch.zeros(shape, dtype=DT, device=dev)
        self.Sf_all, self.magSf_all, self.Cf, self.Cf_old, self.mphi_all = z(nf, 3), z(nf), z(nf, 3), z(nf, 3), z(nf)
        self.V, self.C, self.w, self.d = z(nc), z(nc, 3), z(nif), z(nif, 3)
        self.Sf, self.bSf = self.Sf_all[:nif], self.Sf_all[nif:]
        self.magSf, self.bmagSf = self.magSf_all[:nif], self.magSf_all[nif:]
        self.Cf_b = self.Cf[nif:]
        self._ready = True

    def _geometry(self, p_old, moving, dt):
        K, nf, nc, nif = self.K, self.nf, self.nc, self.nif
        K.launch("face_geom", nf, nf, self.fptr, self.fpts, self.points, p_old, self.Cf_old, moving, dt,
                 self.Sf_all, self.magSf_all, self.Cf, self.mphi_all)
        K.launch("cell_geom", nc, nc, self.cptr, self.cface, self.own32, nif, self.Sf_all, self.Cf, self.V, self.C)
        K.launch("face_weights", nif, nif, self.own32, self.nei32, self.Sf_all, self.Cf, self.C, self.w, self.d)
        self.bn = self.bSf / self.bmagSf[:, None]
        self.bdelta = ((self.Cf_b - self.C[self.bcell]) * self.bn).sum(1)

    def update_geometry(self):
        if not self._ready:
            self._prepare()
        self._geometry(self.points, False, 1.0)

    def _fan(self):
        return None

    def move(self, new_points, dt):
        if self.V0 is self.V:
            self.V0 = self.V.clone()
        else:
            self.V0.copy_(self.V)
        self.Cf_old.copy_(self.Cf)
        self.Cf_b_old = self.Cf_old[self.nif:]
        p_old, self.points = self.points, new_points
        self._geometry(p_old, True, dt)
        self.meshPhi, self.bmeshPhi = self.mphi_all[:self.nif], self.mphi_all[self.nif:]


class EulerSolverK(EulerSolver):
    """EulerSolver with the time step done by the CUDA kernels above."""

    def __init__(self, mesh, *args, **kw):
        super().__init__(mesh, *args, **kw)
        m, dev = mesh, mesh.dev
        self.K = module()
        if isinstance(m, MeshK):
            self.cptr, self.cface, self.own32, self.nei32 = m.cptr, m.cface, m.own32, m.nei32
        else:
            self.cptr, self.cface = cell_faces(m)
            self.own32, self.nei32 = m.own.to(torch.int32), m.nei.to(torch.int32)
        z = lambda *shape: torch.zeros(shape, dtype=DT, device=dev)
        self.G, self.fl, self.amax = z(m.nc, 18), z(m.nif, 5), z(m.nif)
        self.flb, self.amaxb, self.Qb = z(m.nbf, 5), z(m.nbf), z(m.nbf, 6)
        self.cosum = z(m.nc)
        self.vlm = None                                    # faces with the vanLeer limiter, made at the first step

    def _pack(self):
        """Conserved and reconstruction variables as contiguous arrays; rho, T, rhoU, rhoE become views."""
        gam, R = self.gam, self.R
        self.cons = torch.cat((self.rho[:, None], self.rhoU, self.rhoE[:, None]), 1).contiguous()
        self.Q = torch.cat((torch.stack((self.rho, self.T, torch.sqrt(gam * R * self.T)), 1), self.rhoU), 1).contiguous()
        self.U, self.p = self.U.contiguous(), self.p.contiguous()
        self.rho, self.T, self.rhoU, self.rhoE = self.Q[:, 0], self.Q[:, 1], self.Q[:, 3:6], self.cons[:, 4]

    def set_primitive(self, p, T, U):
        super().set_primitive(p, T, U)
        self._pack()

    def load_state(self, path):
        super().load_state(path)
        self._pack()

    def step(self):
        m, K = self.m, self.K
        R, gam, cv = self.R, self.gam, self.cv
        self._set_dt_and_move()
        Ub, Tb, pb = self.Ub, self.Tb, self.pb
        rho_b = pb / (R * Tb)
        rl = torch.where(m.constraint, rho_b, self.rho_b_lag)
        Qb = self.Qb
        Qb[:, 0], Qb[:, 1], Qb[:, 2] = rho_b, Tb, torch.sqrt(gam * R * Tb)
        Qb[:, 3:6] = rl[:, None] * Ub
        self.rho_b_lag = rho_b
        moving = m.meshPhi is not None
        mphi, bmphi = (m.meshPhi, m.bmeshPhi) if moving else (m.magSf, m.bmagSf)
        K.launch("grad_cells", m.nc, m.nc, self.cptr, self.cface, self.own32, self.nei32, m.nif, self.Q, Qb,
                 m.Sf, m.bSf, m.w, m.V, self.G)
        if self.vlm is None:
            vl = self.vl_mask()
            self.vlm = self.own32 if vl is None else vl.to(torch.int32).contiguous()
        K.launch("flux_int", m.nif, m.nif, self.own32, self.nei32, self.Q, self.G, m.Sf, m.magSf, m.w, m.d,
                 mphi, moving, R, cv, self.limiter != "Minmod", self.vlm, self.fl, self.amax)
        K.launch("flux_bnd", m.nbf, m.nbf, Qb, m.bSf, m.bmagSf, bmphi, moving, R, cv, self.flb, self.amaxb)
        if self.keep:
            self.last = dict(fl=self.fl.clone(), flb=self.flb.clone())
        so = m.patch["outlet"]
        T_out_old = self.Q[m.bcell[so], 1]
        K.launch("update_cells", m.nc, m.nc, self.cptr, self.cface, self.own32, m.nif, self.fl, self.flb,
                 self.amax, self.amaxb, m.V, m.V0, self.dt, R, cv, gam, self.cons, self.Q, self.p, self.U, self.cosum)
        self.co = 0.5 * float(self.cosum.max()) * self.dt
        self._after_step(self.flb, rho_b, T_out_old)
