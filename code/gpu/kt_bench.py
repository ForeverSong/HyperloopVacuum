"""Throughput test: face-based Kurganov-Tadmor Euler update (minmod reconstruction, explicit Euler step),
the operations of rhoCentralFoam for inviscid flow, on a hex grid with unstructured (owner/neighbour)
addressing.  Not a flow solution of the pod; it only measures cell-steps per second on this GPU.

Run:  python kt_bench.py [n] [float64|float32] [steps]
"""
import sys
import time
import torch

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
dtype = getattr(torch, sys.argv[2]) if len(sys.argv) > 2 else torch.float64
nsteps = int(sys.argv[3]) if len(sys.argv) > 3 else 100
dev = torch.device("cuda")
R, gam = 287.05, 1.4
cv = R / (gam - 1)
h = 0.07

idx = torch.arange(n ** 3, device=dev).reshape(n, n, n)
own = torch.cat([idx[:, :, :-1].reshape(-1), idx[:, :-1, :].reshape(-1), idx[:-1, :, :].reshape(-1)])
nei = torch.cat([idx[:, :, 1:].reshape(-1), idx[:, 1:, :].reshape(-1), idx[1:, :, :].reshape(-1)])
nf, nc = own.numel(), n ** 3
nx = (n - 1) * n * n
Sf = torch.zeros((nf, 3), device=dev, dtype=dtype)
Sf[:nx, 0] = h * h
Sf[nx:2 * nx, 1] = h * h
Sf[2 * nx:, 2] = h * h
magSf = Sf.norm(dim=1)
d = Sf / magSf[:, None] * h                       # centre-to-centre vector
V = torch.full((nc,), h ** 3, device=dev, dtype=dtype)
eps = torch.finfo(dtype).tiny

g = torch.Generator(device=dev).manual_seed(1)
T = 293.15 * (1 + 0.01 * torch.rand(nc, device=dev, dtype=dtype, generator=g))
rho = 100.0 / (R * T)
U = torch.zeros((nc, 3), device=dev, dtype=dtype)
U[:, 0] = 300.0
rhoU = rho[:, None] * U
rhoE = rho * (cv * T + 0.5 * (U * U).sum(1))


def grad(phi):
    pf = 0.5 * (phi[own] + phi[nei])
    fl = pf[:, None] * Sf if phi.ndim == 1 else pf[:, :, None] * Sf[:, None, :]
    out = torch.zeros((nc,) + fl.shape[1:], device=dev, dtype=dtype)
    out.index_add_(0, own, fl)
    out.index_add_(0, nei, -fl)
    return out / (V[:, None] if phi.ndim == 1 else V[:, None, None])


def recon(phi, gph):
    """Minmod-limited owner-side (pos) and neighbour-side (neg) face values."""
    po, pn = phi[own], phi[nei]
    dphi = pn - po
    if phi.ndim == 1:
        go, gn = (gph[own] * d).sum(1), (gph[nei] * d).sum(1)
    else:
        go, gn = (gph[own] * d[:, None, :]).sum(2), (gph[nei] * d[:, None, :]).sum(2)
    den = torch.where(dphi.abs() > eps, dphi, torch.full_like(dphi, eps))
    lo = (2 * go / den - 1).clamp(0, 1)
    ln = (2 * gn / den - 1).clamp(0, 1)
    return po + 0.5 * lo * dphi, pn - 0.5 * ln * dphi


def step(rho, rhoU, rhoE, dt):
    U = rhoU / rho[:, None]
    T = (rhoE / rho - 0.5 * (U * U).sum(1)) / cv
    rp, rn = recon(rho, grad(rho))
    Up, Un = recon(U, grad(U))
    Tp, Tn = recon(T, grad(T))
    pp, pn = rp * R * Tp, rn * R * Tn
    fp, fn = (Up * Sf).sum(1), (Un * Sf).sum(1)
    cp, cn = torch.sqrt(gam * R * Tp) * magSf, torch.sqrt(gam * R * Tn) * magSf
    ap = torch.maximum(torch.maximum(fp + cp, fn + cn), torch.zeros_like(fp))
    am = torch.minimum(torch.minimum(fp - cp, fn - cn), torch.zeros_like(fp))
    a_pos = ap / (ap - am)
    aSf = am * a_pos
    a_neg = 1 - a_pos
    fp, fn = fp * a_pos - aSf, fn * a_neg + aSf
    phi = fp * rp + fn * rn
    phiU = (fp * rp)[:, None] * Up + (fn * rn)[:, None] * Un + (a_pos * pp + a_neg * pn)[:, None] * Sf
    Ep = rp * (cv * Tp + 0.5 * (Up * Up).sum(1)) + pp
    En = rn * (cv * Tn + 0.5 * (Un * Un).sum(1)) + pn
    phiE = fp * Ep + fn * En + aSf * (pp - pn)
    for q, fl in ((rho, phi), (rhoU, phiU), (rhoE, phiE)):
        dq = torch.zeros_like(q)
        dq.index_add_(0, own, -fl)
        dq.index_add_(0, nei, fl)
        q += dt * dq / (V if q.ndim == 1 else V[:, None])
    return rho, rhoU, rhoE


dt = 0.2 * h / 700.0
for _ in range(5):
    rho, rhoU, rhoE = step(rho, rhoU, rhoE, dt)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
for _ in range(nsteps):
    rho, rhoU, rhoE = step(rho, rhoU, rhoE, dt)
torch.cuda.synchronize()
el = time.perf_counter() - t0
ok = bool(torch.isfinite(rho).all())
print(f"{nc / 1e6:.2f} M cells, {nf / 1e6:.2f} M faces, {str(dtype).split('.')[-1]}: {1e3 * el / nsteps:.2f} ms per step, "
      f"{nc * nsteps / el / 1e6:.0f} M cell-steps/s, peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, "
      f"finite {ok}")
