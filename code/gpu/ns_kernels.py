"""The time step of ns_gpu.NSSolver (laminar terms of rhoCentralFoam) as CUDA kernels.

Same algorithm as the PyTorch version, stage by stage (see ns_gpu.py for the equations and README, "Laminar
terms", for the comparison with OpenFOAM). The inviscid part uses the kernels of euler_kernels.py; the
kernels added here are

  flux_int_ns     flux_int that also returns a_pos U_pos + a_neg U_neg of every internal face
  bnd_u           boundary velocity from a cell velocity (slip, no-slip / moving wall, inlet, outlet, tube wall)
  grad_n          Gauss linear gradient of one to three cell fields
  tau_faces/_bnd  S_f . tauMC_f of the old state, mu_f |S_f| and its product with the delta coefficient
  ns_predict      inviscid update of rho and rhoU, U* = rhoU / rho, divergence of the energy flux and of tauMC
  mom_faces       limited non-orthogonal correction of laplacian(mu, U)
  mom_setup       diagonal and right-hand side of rho (U - U*) / dt = laplacian(mu, U) + div(tauMC)
  jacobi_u        one Jacobi sweep of it
  sig_faces/_bnd  sigmaDotU
  energy_predict  inviscid update of rhoE with div(sigmaDotU), e* = rhoE / rho - |U|^2 / 2
  bnd_e, e_faces, e_setup, jacobi_e    the same for rho (e - e*) / dt = laplacian(kappa / cv, e)
  ns_final        conserved and primitive variables of the new state

Cells gather from their faces in the face order of OpenFOAM, as in euler_kernels.py. Face interpolation is
lambda (P - N) + N, as OpenFOAM writes it. Boundary values of the new state and the time-step control stay
in PyTorch (euler_gpu.py, ns_gpu.py).
"""
import torch

import cuda_rt
import euler_kernels
from euler_gpu import DT, SMALL
from euler_kernels import EulerSolverK
from ns_gpu import NSSolver

NS_SRC = r'''
#define SMALL_NS 1e-15

__device__ __forceinline__ double mu_s(double T, double As, double Ts) { return As*sqrt(T)/(1.0 + Ts/T); }

__device__ __forceinline__ void sn_geom(const double* S, double magS, const double* d, double* dc, double* corr)
{
    // non-orthogonal delta coefficient 1 / max(n.d, 0.05 |d|) and correction vector n - d dc
    double nx = S[0]/magS, ny = S[1]/magS, nz = S[2]/magS;
    double dn = nx*d[0] + ny*d[1] + nz*d[2];
    double md = sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
    double c = 1.0/fmax(dn, 0.05*md);
    *dc = c;
    corr[0] = nx - d[0]*c; corr[1] = ny - d[1]*c; corr[2] = nz - d[2]*c;
}

extern "C" __global__ void flux_int_ns(int nif, const int* own, const int* nei, const double* Q, const double* G,
                                       const double* Sf, const double* magSf, const double* w, const double* d,
                                       const double* mphi, int moving, double R, double cv,
                                       int limiter, const int* vlm, double* fl, double* amax, double* ukt)
{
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
    const double* S = Sf + 3*f;
    double magS = magSf[f];
    double mp = moving ? mphi[f] : 0.0;
    kt(Qp, Qn, S, magS, mp, moving, R, cv, fl + 5*f, amax + f);
    // a_pos U_pos + a_neg U_neg, with a_pos as in kt
    double rp = Qp[0], rn = Qn[0];
    double upx = Qp[3]/rp, upy = Qp[4]/rp, upz = Qp[5]/rp;
    double unx = Qn[3]/rn, uny = Qn[4]/rn, unz = Qn[5]/rn;
    double fp = upx*S[0] + upy*S[1] + upz*S[2];
    double fn = unx*S[0] + uny*S[1] + unz*S[2];
    if (moving) { fp -= mp; fn -= mp; }
    double cSp = Qp[2]*magS, cSn = Qn[2]*magS;
    double ap = fmax(fmax(fp + cSp, fn + cSn), 0.0);
    double am = fmin(fmin(fp - cSp, fn - cSn), 0.0);
    double a_pos = ap/(ap - am);
    double a_neg = 1.0 - a_pos;
    ukt[3*f] = a_pos*upx + a_neg*unx; ukt[3*f + 1] = a_pos*upy + a_neg*uny; ukt[3*f + 2] = a_pos*upz + a_neg*unz;
}

extern "C" __global__ void bnd_u(int nbf, const int* code, const int* bcell, const double* U, const double* bSf,
                                 const double* bmagSf, const double* Cfb, const double* Cfb_old, const double* bmphi,
                                 int moving, double dt, double Vin, double* Ub)
{
    // code 0: slip wall or symmetry plane; 1: pod (no-slip, movingWallVelocity on a moving mesh);
    // 2: inlet; 3: outlet (zero gradient); 4: tube wall moving at Vin
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nbf) return;
    const double* u = U + 3*bcell[b];
    const double* S = bSf + 3*b;
    double ms = bmagSf[b];
    double nx = S[0]/ms, ny = S[1]/ms, nz = S[2]/ms;
    double x, y, z;
    int k = code[b];
    if (k == 0)
    {
        double un = u[0]*nx + u[1]*ny + u[2]*nz;
        x = u[0] - nx*un; y = u[1] - ny*un; z = u[2] - nz*un;
    }
    else if (k == 1)
    {
        if (!moving) { x = 0.0; y = 0.0; z = 0.0; }
        else
        {
            double px = (Cfb[3*b] - Cfb_old[3*b])/dt, py = (Cfb[3*b + 1] - Cfb_old[3*b + 1])/dt,
                   pz = (Cfb[3*b + 2] - Cfb_old[3*b + 2])/dt;
            double t = bmphi[b]/(ms + 1e-300) - (nx*px + ny*py + nz*pz);
            x = px + nx*t; y = py + ny*t; z = pz + nz*t;
        }
    }
    else if (k == 3) { x = u[0]; y = u[1]; z = u[2]; }
    else { x = Vin; y = 0.0; z = 0.0; }
    Ub[3*b] = x; Ub[3*b + 1] = y; Ub[3*b + 2] = z;
}

extern "C" __global__ void grad_n(int nc, const int* cptr, const int* cface, const int* own, const int* nei,
                                  int nif, int k, const double* q, const double* qb, const double* Sf,
                                  const double* bSf, const double* w, const double* V, double* G)
{
    // G[3 k c + 3 m + i] = d_i q_m, m < k <= 3
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double s[9];
    for (int m = 0; m < 9; ++m) s[m] = 0.0;
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif)
        {
            int P = own[f], N = nei[f];
            double wf = w[f];
            const double* S = Sf + 3*f;
            double sg = (P == c) ? 1.0 : -1.0;
            for (int m = 0; m < k; ++m)
            {
                double qf = wf*(q[k*P + m] - q[k*N + m]) + q[k*N + m];
                s[3*m] += sg*S[0]*qf; s[3*m + 1] += sg*S[1]*qf; s[3*m + 2] += sg*S[2]*qf;
            }
        }
        else
        {
            int b = f - nif;
            const double* S = bSf + 3*b;
            for (int m = 0; m < k; ++m)
            {
                double x = qb[k*b + m];
                s[3*m] += S[0]*x; s[3*m + 1] += S[1]*x; s[3*m + 2] += S[2]*x;
            }
        }
    }
    double v = V[c];
    for (int m = 0; m < 3*k; ++m) G[3*k*c + m] = s[m]/v;
}

__device__ __forceinline__ void tau_mc(const double* g, double mu, double* t)
{
    // tauMC = mu dev2(T(grad U)): t[3 i + j] = mu (d_j U_i - (2/3) div U delta_ij); g[3 m + i] = d_i U_m
    double tr23 = (2.0/3.0)*(g[0] + g[4] + g[8]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            t[3*i + j] = mu*(g[3*i + j] - (i == j ? tr23 : 0.0));
}

extern "C" __global__ void tau_faces(int nif, const int* own, const int* nei, const double* Q, const double* GU,
                                     const double* Sf, const double* magSf, const double* w, const double* d,
                                     double As, double Ts, double* tfl, double* mus, double* gU)
{
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nif) return;
    int P = own[f], N = nei[f];
    double wf = w[f];
    double muP = mu_s(Q[6*P + 1], As, Ts), muN = mu_s(Q[6*N + 1], As, Ts);
    double tP[9], tN[9];
    tau_mc(GU + 9*P, muP, tP);
    tau_mc(GU + 9*N, muN, tN);
    const double* S = Sf + 3*f;
    for (int j = 0; j < 3; ++j)
    {
        double a = 0.0;
        for (int i = 0; i < 3; ++i) a += S[i]*(wf*(tP[3*i + j] - tN[3*i + j]) + tN[3*i + j]);
        tfl[3*f + j] = a;
    }
    double dc, corr[3];
    sn_geom(S, magSf[f], d + 3*f, &dc, corr);
    double ms = (wf*(muP - muN) + muN)*magSf[f];
    mus[f] = ms;
    gU[f] = ms*dc;
}

extern "C" __global__ void tau_bnd(int nbf, const int* bcell, const int* sym, const double* GU, const double* U,
                                   const double* Ub, const double* Tb, const double* bSf, const double* bmagSf,
                                   const double* bdelta, double As, double Ts, double* tflb, double* gb)
{
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nbf) return;
    int c = bcell[b];
    const double* S = bSf + 3*b;
    double ms = bmagSf[b];
    double n[3] = {S[0]/ms, S[1]/ms, S[2]/ms};
    double A[3][3];                                    // A[i][j] = d_i U_j of the cell
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A[i][j] = GU[9*c + 3*j + i];
    if (sym[b])
    {
        // symmetryPlane patch field of the gradient: (A + R A R) / 2 with R = I - 2 n n
        double na[3], an[3];
        for (int j = 0; j < 3; ++j) na[j] = n[0]*A[0][j] + n[1]*A[1][j] + n[2]*A[2][j];
        for (int i = 0; i < 3; ++i) an[i] = A[i][0]*n[0] + A[i][1]*n[1] + A[i][2]*n[2];
        double nan = na[0]*n[0] + na[1]*n[1] + na[2]*n[2];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) A[i][j] = A[i][j] - n[i]*na[j] - an[i]*n[j] + 2.0*nan*n[i]*n[j];
    }
    double bdc = 1.0/bdelta[b];
    double r[3];
    for (int j = 0; j < 3; ++j)
        r[j] = (Ub[3*b + j] - U[3*c + j])*bdc - (n[0]*A[0][j] + n[1]*A[1][j] + n[2]*A[2][j]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A[i][j] += n[i]*r[j];
    double mub = mu_s(Tb[b], As, Ts);
    double tr23 = (2.0/3.0)*(A[0][0] + A[1][1] + A[2][2]);
    for (int j = 0; j < 3; ++j)
    {
        double a = 0.0;
        for (int i = 0; i < 3; ++i) a += S[i]*(mub*(A[j][i] - (i == j ? tr23 : 0.0)));
        tflb[3*b + j] = a;
    }
    gb[b] = mub*ms*bdc;
}

extern "C" __global__ void ns_predict(int nc, const int* cptr, const int* cface, const int* own, int nif,
                                      const double* fl, const double* flb, const double* amax, const double* amaxb,
                                      const double* tfl, const double* tflb, const double* V, const double* V0,
                                      double dt, double* cons, double* Us, double* divE, double* divtau, double* cosum)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double div[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double dt3[3] = {0.0, 0.0, 0.0};
    double s = 0.0;
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif)
        {
            const double* x = fl + 5*f;
            const double* y = tfl + 3*f;
            if (own[f] == c) { for (int k = 0; k < 5; ++k) div[k] += x[k]; for (int k = 0; k < 3; ++k) dt3[k] += y[k]; }
            else             { for (int k = 0; k < 5; ++k) div[k] -= x[k]; for (int k = 0; k < 3; ++k) dt3[k] -= y[k]; }
            s += amax[f];
        }
        else
        {
            const double* x = flb + 5*(f - nif);
            const double* y = tflb + 3*(f - nif);
            for (int k = 0; k < 5; ++k) div[k] += x[k];
            for (int k = 0; k < 3; ++k) dt3[k] += y[k];
            s += amaxb[f - nif];
        }
    }
    double v = V[c], v0 = V0[c];
    cosum[c] = s/v;
    double rdt = 1.0/dt;
    double* q = cons + 5*c;
    for (int k = 0; k < 4; ++k) q[k] = (rdt*q[k]*v0 - v*(div[k]/v))/(rdt*v);
    divE[c] = div[4];
    Us[3*c] = q[1]/q[0]; Us[3*c + 1] = q[2]/q[0]; Us[3*c + 2] = q[3]/q[0];
    divtau[3*c] = dt3[0]; divtau[3*c + 1] = dt3[1]; divtau[3*c + 2] = dt3[2];
}

__device__ __forceinline__ void sn_u(int P, int N, double wf, const double* U, const double* GU, double dc,
                                     const double* corr, double lc, double* sn, double* fc)
{
    // uncorrected surface-normal gradient of U and its limited non-orthogonal correction
    double c[3];
    for (int j = 0; j < 3; ++j)
    {
        sn[j] = (U[3*N + j] - U[3*P + j])*dc;
        double a = 0.0;
        for (int i = 0; i < 3; ++i) a += corr[i]*(wf*(GU[9*P + 3*j + i] - GU[9*N + 3*j + i]) + GU[9*N + 3*j + i]);
        c[j] = a;
    }
    double l = fmin(lc*sqrt(sn[0]*sn[0] + sn[1]*sn[1] + sn[2]*sn[2])
                    /((1.0 - lc)*sqrt(c[0]*c[0] + c[1]*c[1] + c[2]*c[2]) + SMALL_NS), 1.0);
    fc[0] = l*c[0]; fc[1] = l*c[1]; fc[2] = l*c[2];
}

extern "C" __global__ void mom_faces(int nif, const int* own, const int* nei, const double* Us, const double* GU,
                                     const double* Sf, const double* magSf, const double* w, const double* d,
                                     const double* mus, double lc, double* fc)
{
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nif) return;
    double dc, corr[3], sn[3], c[3];
    sn_geom(Sf + 3*f, magSf[f], d + 3*f, &dc, corr);
    sn_u(own[f], nei[f], w[f], Us, GU, dc, corr, lc, sn, c);
    fc[3*f] = mus[f]*c[0]; fc[3*f + 1] = mus[f]*c[1]; fc[3*f + 2] = mus[f]*c[2];
}

extern "C" __global__ void mom_setup(int nc, const int* cptr, const int* cface, const int* own, int nif,
                                     const double* fc, const double* gU, const double* gb, const int* fixU,
                                     const double* Ub, const double* cons, const double* Us, const double* divtau,
                                     const double* V, double dt, double* diag, double* rhs)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double A = cons[5*c]*V[c]/dt;
    double dg = A;
    double src[3] = {0.0, 0.0, 0.0}, bs[3] = {0.0, 0.0, 0.0};
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif)
        {
            const double* x = fc + 3*f;
            if (own[f] == c) { src[0] += x[0]; src[1] += x[1]; src[2] += x[2]; }
            else             { src[0] -= x[0]; src[1] -= x[1]; src[2] -= x[2]; }
            dg += gU[f];
        }
        else
        {
            int b = f - nif;
            if (fixU[b])
            {
                dg += gb[b];
                bs[0] += gb[b]*Ub[3*b]; bs[1] += gb[b]*Ub[3*b + 1]; bs[2] += gb[b]*Ub[3*b + 2];
            }
        }
    }
    diag[c] = dg;
    for (int k = 0; k < 3; ++k) rhs[3*c + k] = (A*Us[3*c + k] + (src[k] + divtau[3*c + k])) + bs[k];
}

extern "C" __global__ void jacobi_u(int nc, const int* cptr, const int* cface, const int* own, const int* nei,
                                    int nif, const double* gU, const double* gb, const int* sym, const double* bSf,
                                    const double* bmagSf, const double* diag, const double* rhs,
                                    const double* Uin, double* Uout)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double nb[3] = {0.0, 0.0, 0.0};
    const double* uc = Uin + 3*c;
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif)
        {
            const double* u = Uin + 3*((own[f] == c) ? nei[f] : own[f]);
            double g = gU[f];
            nb[0] += g*u[0]; nb[1] += g*u[1]; nb[2] += g*u[2];
        }
        else
        {
            int b = f - nif;
            if (sym[b])
            {
                // symmetry plane: the boundary value is the cell value without its normal component
                const double* S = bSf + 3*b;
                double ms = bmagSf[b];
                double nx = S[0]/ms, ny = S[1]/ms, nz = S[2]/ms;
                double un = nx*uc[0] + ny*uc[1] + nz*uc[2];
                nb[0] += -gb[b]*nx*un; nb[1] += -gb[b]*ny*un; nb[2] += -gb[b]*nz*un;
            }
        }
    }
    double dg = diag[c];
    Uout[3*c] = (rhs[3*c] + nb[0])/dg; Uout[3*c + 1] = (rhs[3*c + 1] + nb[1])/dg; Uout[3*c + 2] = (rhs[3*c + 2] + nb[2])/dg;
}

extern "C" __global__ void sig_faces(int nif, const int* own, const int* nei, const double* U, const double* GU,
                                     const double* Sf, const double* magSf, const double* w, const double* d,
                                     const double* mus, const double* tfl, const double* ukt, double lc, double* sig)
{
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nif) return;
    double dc, corr[3], sn[3], c[3];
    sn_geom(Sf + 3*f, magSf[f], d + 3*f, &dc, corr);
    sn_u(own[f], nei[f], w[f], U, GU, dc, corr, lc, sn, c);
    double a = 0.0;
    for (int j = 0; j < 3; ++j) a += (mus[f]*(sn[j] + c[j]) + tfl[3*f + j])*ukt[3*f + j];
    sig[f] = a;
}

extern "C" __global__ void sig_bnd(int nbf, const int* bcell, const double* U, const double* Ub, const double* gb,
                                   const double* tflb, const double* Qb, double* sigb)
{
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nbf) return;
    int c = bcell[b];
    double a = 0.0;
    for (int j = 0; j < 3; ++j) a += (gb[b]*(Ub[3*b + j] - U[3*c + j]) + tflb[3*b + j])*(Qb[6*b + 3 + j]/Qb[6*b]);
    sigb[b] = a;
}

extern "C" __global__ void energy_predict(int nc, const int* cptr, const int* cface, const int* own, int nif,
                                          const double* sig, const double* sigb, const double* divE, const double* V,
                                          const double* V0, double dt, const double* cons, const double* U, double* es)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double ds = 0.0;
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif) { if (own[f] == c) ds += sig[f]; else ds -= sig[f]; }
        else ds += sigb[f - nif];
    }
    double v = V[c], v0 = V0[c], rdt = 1.0/dt;
    double rhoE = ((rdt*cons[5*c + 4]*v0 - v*(divE[c]/v)) + v*(ds/v))/(rdt*v);
    const double* u = U + 3*c;
    es[c] = rhoE/cons[5*c] - 0.5*(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
}

extern "C" __global__ void bnd_e(int nbf, const int* code, const int* bcell, const double* es, const double* flb,
                                 const double* bmagSf, const double* bdelta, double T1, double cv, double As,
                                 double Ts, double ke, double* eb, double* geb)
{
    // fixed temperature at the inlet and where gas enters through the outlet, zero gradient elsewhere
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nbf) return;
    double Tb = es[bcell[b]]/cv;
    int fix = (code[b] == 2) || (code[b] == 3 && flb[5*b] < 0.0);
    if (fix) Tb = T1;
    eb[b] = cv*Tb;
    geb[b] = fix ? (mu_s(Tb, As, Ts)*cv*ke/cv)*bmagSf[b]*(1.0/bdelta[b]) : 0.0;
}

extern "C" __global__ void e_faces(int nif, const int* own, const int* nei, const double* es, const double* Ge,
                                   const double* Sf, const double* magSf, const double* w, const double* d,
                                   double cv, double As, double Ts, double ke, double lc, double* ge, double* fe)
{
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nif) return;
    int P = own[f], N = nei[f];
    double wf = w[f];
    double alP = mu_s(es[P]/cv, As, Ts)*cv*ke/cv, alN = mu_s(es[N]/cv, As, Ts)*cv*ke/cv;
    double dc, corr[3];
    sn_geom(Sf + 3*f, magSf[f], d + 3*f, &dc, corr);
    double sn = (es[N] - es[P])*dc;
    double c = 0.0;
    for (int i = 0; i < 3; ++i) c += corr[i]*(wf*(Ge[3*P + i] - Ge[3*N + i]) + Ge[3*N + i]);
    double l = fmin(lc*fabs(sn)/((1.0 - lc)*fabs(c) + SMALL_NS), 1.0);
    double as = (wf*(alP - alN) + alN)*magSf[f];
    ge[f] = as*dc;
    fe[f] = as*(l*c);
}

extern "C" __global__ void e_setup(int nc, const int* cptr, const int* cface, const int* own, int nif,
                                   const double* fe, const double* ge, const double* geb, const double* eb,
                                   const double* cons, const double* es, const double* V, double dt,
                                   double* diag, double* rhs)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double A = cons[5*c]*V[c]/dt;
    double dg = A, src = 0.0, bs = 0.0;
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif)
        {
            if (own[f] == c) src += fe[f]; else src -= fe[f];
            dg += ge[f];
        }
        else
        {
            int b = f - nif;
            dg += geb[b];
            bs += geb[b]*eb[b];
        }
    }
    diag[c] = dg;
    rhs[c] = (A*es[c] + src) + bs;
}

extern "C" __global__ void jacobi_e(int nc, const int* cptr, const int* cface, const int* own, const int* nei,
                                    int nif, const double* ge, const double* diag, const double* rhs,
                                    const double* ein, double* eout)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double nb = 0.0;
    for (int j = cptr[c]; j < cptr[c + 1]; ++j)
    {
        int f = cface[j];
        if (f < nif) nb += ge[f]*ein[(own[f] == c) ? nei[f] : own[f]];
    }
    eout[c] = (rhs[c] + nb)/diag[c];
}

extern "C" __global__ void ns_final(int nc, const double* e, const double* Un, double R, double cv, double gam,
                                    double* cons, double* Q, double* p, double* U)
{
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double rho = cons[5*c];
    double ux = Un[3*c], uy = Un[3*c + 1], uz = Un[3*c + 2];
    double T = e[c]/cv;
    double* q = cons + 5*c;
    q[1] = rho*ux; q[2] = rho*uy; q[3] = rho*uz;
    q[4] = rho*(e[c] + 0.5*(ux*ux + uy*uy + uz*uz));
    double* y = Q + 6*c;
    y[0] = rho; y[1] = T; y[2] = sqrt(gam*R*T); y[3] = q[1]; y[4] = q[2]; y[5] = q[3];
    p[c] = rho*R*T;
    U[3*c] = ux; U[3*c + 1] = uy; U[3*c + 2] = uz;
}
'''

_MODULE = None


def module():
    global _MODULE
    if _MODULE is None:
        _MODULE = cuda_rt.Module(euler_kernels.SRC + NS_SRC)
    return _MODULE


class NSSolverK(NSSolver, EulerSolverK):
    """NSSolver with the time step done by CUDA kernels."""

    def __init__(self, mesh, *args, **kw):
        super().__init__(mesh, *args, **kw)
        assert SMALL == 1e-15
        m, dev = mesh, mesh.dev
        self.K = module()
        i32 = lambda x: x.to(torch.int32).contiguous()
        code = torch.zeros(m.nbf, dtype=torch.int32, device=dev)
        code[m.patch["pod"]] = 1
        code[m.patch["inlet"]] = 2
        code[m.patch["outlet"]] = 3
        if self.tube_moving:
            code[m.patch[self.tube]] = 4
        self.bcode, self.bcell32 = code, i32(m.bcell)
        self.sym32, self.fix32 = i32(m.constraint), i32(self.fixedU)
        z = lambda *shape: torch.zeros(shape, dtype=DT, device=dev)
        nc, nif, nbf = m.nc, m.nif, m.nbf
        self.ukt, self.tfl, self.mus, self.gU, self.fc = z(nif, 3), z(nif, 3), z(nif), z(nif), z(nif, 3)
        self.sig, self.ge, self.fe = z(nif), z(nif), z(nif)
        self.Ubw, self.tflb, self.gb, self.sigb, self.eb, self.geb = z(nbf, 3), z(nbf, 3), z(nbf), z(nbf), z(nbf), z(nbf)
        self.GU, self.Us, self.divE, self.divtau = z(nc, 9), z(nc, 3), z(nc), z(nc, 3)
        self.diag, self.rhs, self.Uw = z(nc), z(nc, 3), (z(nc, 3), z(nc, 3))
        self.es, self.Ge, self.rhse, self.ew = z(nc), z(nc, 3), z(nc), (z(nc), z(nc))
        self.ke = 1.32 + 1.77 * self.R / self.cv

    def _grad(self, q, qb):
        """Gradient of a velocity field by the kernel; [nc, 3, 3] with [c, i, j] = d_i q_j (a view of a work array)."""
        m = self.m
        if q.shape[1] != 3:
            return super()._grad(q, qb)
        self.K.launch("grad_n", m.nc, m.nc, self.cptr, self.cface, self.own32, self.nei32, m.nif, 3,
                      q.contiguous(), qb.contiguous(), m.Sf, m.bSf, m.w, m.V, self.GU)
        return self.GU.view(m.nc, 3, 3).transpose(1, 2)

    def step(self):
        m, K = self.m, self.K
        R, gam, cv = self.R, self.gam, self.cv
        As, Ts, ke, lc = self.As, self.Ts, self.ke, self.limit_coeff
        nc, nif, nbf = m.nc, m.nif, m.nbf
        self._set_dt_and_move()
        dt = self.dt
        Ub, Tb, pb = self.Ub, self.Tb, self.pb
        rho_b = pb / (R * Tb)
        rl = torch.where(m.constraint, rho_b, self.rho_b_lag)
        Qb = self.Qb
        Qb[:, 0], Qb[:, 1], Qb[:, 2] = rho_b, Tb, torch.sqrt(gam * R * Tb)
        Qb[:, 3:6] = rl[:, None] * Ub
        self.rho_b_lag = rho_b
        moving = m.meshPhi is not None
        mphi, bmphi = (m.meshPhi, m.bmeshPhi) if moving else (m.magSf, m.bmagSf)
        cfb, cfbo = (m.Cf_b.contiguous(), m.Cf_b_old.contiguous()) if moving else (m.bSf, m.bSf)
        cells = (self.cptr, self.cface, self.own32)
        faces = (self.own32, self.nei32)
        geo = (m.Sf, m.magSf, m.w, m.d)
        Tb = Tb.contiguous()

        def bnd_u(U):
            K.launch("bnd_u", nbf, nbf, self.bcode, self.bcell32, U, m.bSf, m.bmagSf, cfb, cfbo, bmphi, moving, dt,
                     self.Vin, self.Ubw)

        def grad_u(U):
            K.launch("grad_n", nc, nc, *cells, self.nei32, nif, 3, U, self.Ubw, m.Sf, m.bSf, m.w, m.V, self.GU)

        # inviscid fluxes
        K.launch("grad_cells", nc, nc, *cells, self.nei32, nif, self.Q, Qb, m.Sf, m.bSf, m.w, m.V, self.G)
        if self.vlm is None:
            vl = self.vl_mask()
            self.vlm = self.own32 if vl is None else vl.to(torch.int32).contiguous()
        K.launch("flux_int_ns", nif, nif, *faces, self.Q, self.G, *geo, mphi, moving, R, cv,
                 self.limiter != "Minmod", self.vlm, self.fl, self.amax, self.ukt)
        K.launch("flux_bnd", nbf, nbf, Qb, m.bSf, m.bmagSf, bmphi, moving, R, cv, self.flb, self.amaxb)
        if self.keep:
            self.last = dict(fl=self.fl.clone(), flb=self.flb.clone())
        # viscous stress of the old state (boundary velocity of this step, see ns_gpu.py)
        bnd_u(self.U)
        grad_u(self.U)
        K.launch("tau_faces", nif, nif, *faces, self.Q, self.GU, *geo, As, Ts, self.tfl, self.mus, self.gU)
        K.launch("tau_bnd", nbf, nbf, self.bcell32, self.sym32, self.GU, self.U, self.Ubw, Tb, m.bSf, m.bmagSf,
                 m.bdelta, As, Ts, self.tflb, self.gb)
        # inviscid update of rho and rhoU
        K.launch("ns_predict", nc, nc, *cells, nif, self.fl, self.flb, self.amax, self.amaxb, self.tfl, self.tflb,
                 m.V, m.V0, dt, self.cons, self.Us, self.divE, self.divtau, self.cosum)
        self.co = 0.5 * float(self.cosum.max()) * dt
        # momentum
        bnd_u(self.Us)
        grad_u(self.Us)
        K.launch("mom_faces", nif, nif, *faces, self.Us, self.GU, *geo, self.mus, lc, self.fc)
        K.launch("mom_setup", nc, nc, *cells, nif, self.fc, self.gU, self.gb, self.fix32, self.Ubw, self.cons,
                 self.Us, self.divtau, m.V, dt, self.diag, self.rhs)
        U = self.Us
        for i in range(self.sweeps):
            out = self.Uw[i % 2]
            K.launch("jacobi_u", nc, nc, *cells, self.nei32, nif, self.gU, self.gb, self.sym32, m.bSf, m.bmagSf,
                     self.diag, self.rhs, U, out)
            U = out
        # energy: viscous work with the new velocity, then heat conduction
        bnd_u(U)
        grad_u(U)
        K.launch("sig_faces", nif, nif, *faces, U, self.GU, *geo, self.mus, self.tfl, self.ukt, lc, self.sig)
        K.launch("sig_bnd", nbf, nbf, self.bcell32, U, self.Ubw, self.gb, self.tflb, Qb, self.sigb)
        K.launch("energy_predict", nc, nc, *cells, nif, self.sig, self.sigb, self.divE, m.V, m.V0, dt, self.cons,
                 U, self.es)
        K.launch("bnd_e", nbf, nbf, self.bcode, self.bcell32, self.es, self.flb, m.bmagSf, m.bdelta, self.T1, cv,
                 As, Ts, ke, self.eb, self.geb)
        K.launch("grad_n", nc, nc, *cells, self.nei32, nif, 1, self.es, self.eb, m.Sf, m.bSf, m.w, m.V, self.Ge)
        K.launch("e_faces", nif, nif, *faces, self.es, self.Ge, *geo, cv, As, Ts, ke, lc, self.ge, self.fe)
        K.launch("e_setup", nc, nc, *cells, nif, self.fe, self.ge, self.geb, self.eb, self.cons, self.es, m.V, dt,
                 self.diag, self.rhse)
        e = self.es
        for i in range(self.sweeps):
            out = self.ew[i % 2]
            K.launch("jacobi_e", nc, nc, *cells, self.nei32, nif, self.ge, self.diag, self.rhse, e, out)
            e = out
        so = m.patch["outlet"]
        T_out_old = self.Q[m.bcell[so], 1]
        K.launch("ns_final", nc, nc, e, U, R, cv, gam, self.cons, self.Q, self.p, self.U)
        self._after_step(self.flb, rho_b, T_out_old)
