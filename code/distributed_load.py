"""Guideway receptance and levitation stability when the magnets are spread along the vehicle.

The manuscript loads the tube by a force that is a point in the axial direction (0.3 m wide round the
circumference). Here the load is spread over the magnet length L_m, in two ways:

  mean   one controller acts on the mean gap and the force is spread evenly: the receptance of the point
         load, (1/2 pi) int R(k, s) dk, gets the weight sinc^2(k L_m / 2);
  local  every element of the magnet controls its own gap (the assumption of Section 5.6 of the manuscript):
         N stations of length dx = L_m / N with the cell-averaged kernel g((i - j) dx, s), and the
         characteristic function is the determinant of the (N + 1) x (N + 1) system
             m u - sum_j F_j = 0,     (s + a) F_i + (N_c / N) (u + sum_j g_ij F_j) = 0,
         with m = M s^2 - H and N_c = kappa (Kp + Kd s) - k_Delta a. For N = 1 it is chi of the manuscript.

All kernels follow from the poles of R (roots of the determinant of the shell operator in k), as in
hyperloop_tube_ems/shell.py, with the weights closed in the half plane in which they decay. The GPU is used
for the direct quadrature over real k that checks the residues, and for the batched determinants of the
argument principle (float64 / complex128 throughout).

  python code/distributed_load.py check          kernels against Gdata.npz, the mean identity, GPU quadrature
  python code/distributed_load.py receptance     static and dynamic receptance, point against spread load
  python code/distributed_load.py stability      stable Kp range at Kd = 20 kV s/m and smallest stable Kd
"""
import csv
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from hyperloop_tube_ems import shell as sh          # noqa: E402

OUT = os.path.join(ROOT, "results_raw", "distload")
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# parameters of the manuscript (code/hyperloop_shell_air_stability.py)
EI_B, RHOA_B = 25e9, 1400.0
KF, CF = 28e6, 20e3
E_S, NU, RHO_S = 210e9, 0.3, 7850.0
R_T = np.sqrt((EI_B / (E_S * np.pi)) / (RHOA_B / (2 * np.pi * RHO_S)))
H_T = (RHOA_B / (2 * np.pi * RHO_S)) / R_T
PATM = 101325.0
PVAC = PATM - 100.0
ZETA, B_RAIL, NN = 1e-4, 0.30, 30
MV, CEM, DSS, RC, GRAV = 7650.0, 0.05, 0.015, 9.71, 9.81


def vehicle(M=MV):
    """kappa, k_Delta, a of the magnet that carries the mass M at the gap of 15 mm."""
    return np.sqrt(M * GRAV / CEM), 2 * M * GRAV / DSS, RC * DSS / (2 * CEM)


def contour():
    d = np.load(os.path.join(ROOT, "results_raw", "Gdata.npz"))
    return d["Om"], d["s_arc"], d


# ---------------------------------------------------------------------------------------------------------
# poles and residues
# ---------------------------------------------------------------------------------------------------------
def shell_poles(tube, nn, s_arr, V, p, zeta=ZETA):
    """Roots lam = k R of the determinant of order nn, residues of R = cof / det there, and R(0).
    Same polynomials as Tube.H33_int."""
    s_arr = np.asarray(s_arr, complex)
    N, R = len(s_arr), tube.R
    Kc, Kp, Kf = tube._lam_coeffs(nn, p)
    D1 = np.stack([np.full(N, 1j * V / R), s_arr], axis=1)
    damp = np.stack([np.full(N, 1j * zeta * V / R), 1 + zeta * s_arr], axis=1)
    D2 = sh._mul(D1, D1)
    idx = [0, 2] if nn == 0 else [0, 1, 2]
    A = {}
    for i in idx:
        for j in idx:
            e = sh._add(sh._mul(Kc[i][j][None, :], damp), Kp[i][j][None, :], Kf[i][j][None, :])
            if nn == 1 and tube.cfound and (i, j) in [(1, 1), (2, 2), (1, 2), (2, 1)]:
                e = sh._add(e, (tube.cfound / (4 * np.pi * R) * (1 if i == j else -1)) * D1)
            if i == j:
                e = sh._add(e, tube.mass * D2)
            A[(i, j)] = e
    if nn == 0:
        det = sh._add(sh._mul(A[(0, 0)], A[(2, 2)]), -sh._mul(A[(0, 2)], A[(2, 0)]))
        cof = A[(0, 0)]
    else:
        m11 = sh._add(sh._mul(A[(1, 1)], A[(2, 2)]), -sh._mul(A[(1, 2)], A[(2, 1)]))
        m12 = sh._add(sh._mul(A[(1, 0)], A[(2, 2)]), -sh._mul(A[(1, 2)], A[(2, 0)]))
        m13 = sh._add(sh._mul(A[(1, 0)], A[(2, 1)]), -sh._mul(A[(1, 1)], A[(2, 0)]))
        det = sh._add(sh._mul(A[(0, 0)], m11), -sh._mul(A[(0, 1)], m12), sh._mul(A[(0, 2)], m13))
        cof = sh._add(sh._mul(A[(0, 0)], A[(1, 1)]), -sh._mul(A[(0, 1)], A[(1, 0)]))
    rts, det = sh._roots(det)
    ddet = det[:, :-1] * np.arange(det.shape[1] - 1, 0, -1)[None, :]
    res = sh._polyval(cof, rts) / sh._polyval(ddet, rts)
    R0 = (cof[:, -1] / det[:, -1]) * np.ones(N)
    return rts, res, R0, cof, det


def beam_poles(s_arr, V):
    """Beam on its smeared supports: R(k) = 1 / (EI k^4 + rho A (s + i k V)^2 + c (s + i k V) + k_f)."""
    s_arr = np.asarray(s_arr, complex)
    N = len(s_arr)
    c = np.zeros((N, 5), complex)
    c[:, 0] = EI_B
    c[:, 2] = -RHOA_B * V ** 2
    c[:, 3] = 2j * RHOA_B * V * s_arr + 1j * CF * V
    c[:, 4] = RHOA_B * s_arr ** 2 + CF * s_arr + KF
    rts, c = sh._roots(c)
    dc = c[:, :-1] * np.arange(c.shape[1] - 1, 0, -1)[None, :]
    res = 1.0 / sh._polyval(dc, rts)
    return rts, res, 1.0 / c[:, -1]


# ---------------------------------------------------------------------------------------------------------
# weights: (1 / 2 pi) int R(lam) W(lam) dlam for W = 1, sinc^2 (mean over a length), shifted sinc^2
# ---------------------------------------------------------------------------------------------------------
def _safe(sel, z):
    return np.where(sel, z, 1.0)


def w_point(rts, res):
    return 1j * np.where(rts.imag > 0, res, 0.0).sum(axis=1)


def w_mean(rts, res, R0, Lp):
    """Mean over a length Lp (in the units of 1 / lam) of the response to a load spread over the same length."""
    up = rts.imag > 0
    zu, zl = _safe(up, rts * Lp), _safe(~up, rts * Lp)
    a = np.where(up, res * (-np.expm1(1j * zu) / zu ** 2), 0.0).sum(axis=1)
    b = np.where(~up, res * (-np.expm1(-1j * zl) / zl ** 2), 0.0).sum(axis=1)
    return 1j * a - 1j * b + R0 / Lp


def w_offset(rts, res, m, dp):
    """Cell-averaged kernel at the offset m dp between two cells of length dp (m != 0)."""
    if m >= 1:
        sel = rts.imag < 0
        lam = np.where(sel, rts, -1j)
        W = -np.exp(-1j * lam * (m - 1) * dp) * (np.expm1(-1j * lam * dp) / (lam * dp)) ** 2
        return -1j * np.where(sel, res * W, 0.0).sum(axis=1)
    sel = rts.imag > 0
    lam = np.where(sel, rts, 1j)
    W = -np.exp(-1j * lam * (m + 1) * dp) * (np.expm1(1j * lam * dp) / (lam * dp)) ** 2
    return 1j * np.where(sel, res * W, 0.0).sum(axis=1)


def circ_weight(nn, R=R_T, b=B_RAIL):
    th0 = b / (2 * R)
    return (1.0 if nn == 0 else 2.0) * (1.0 if nn == 0 else np.sin(nn * th0) / (nn * th0)) / (2 * np.pi * R)


def shell_kernels(s_arr, V, p=PVAC, lengths=(), cells=None, orders=range(NN + 1)):
    """Point receptance, mean receptances for the lengths given, and (cells = (N, dx)) the cell-averaged
    kernel at the offsets -(N - 1) .. (N - 1), all for the crown of the tube of the manuscript."""
    tube = sh.Tube(R_T, H_T, kfound=KF, cfound=CF)
    n_s = len(s_arr)
    out = dict(point=np.zeros(n_s, complex), mean={L: np.zeros(n_s, complex) for L in lengths})
    if cells:
        N, dx = cells
        out["offsets"] = np.arange(-(N - 1), N)
        out["cell"] = np.zeros((n_s, 2 * N - 1), complex)
    for nn in orders:
        rts, res, R0, _, _ = shell_poles(tube, nn, s_arr, V, p)
        cw = circ_weight(nn) / R_T
        out["point"] += cw * w_point(rts, res)
        for L in lengths:
            out["mean"][L] += cw * w_mean(rts, res, R0, L / R_T)
        if cells:
            for q, m in enumerate(out["offsets"]):
                out["cell"][:, q] += cw * (w_mean(rts, res, R0, dx / R_T) if m == 0
                                           else w_offset(rts, res, int(m), dx / R_T))
    return out


def beam_kernels(s_arr, V, lengths=(), cells=None):
    rts, res, R0 = beam_poles(s_arr, V)
    out = dict(point=w_point(rts, res), mean={L: w_mean(rts, res, R0, L) for L in lengths})
    if cells:
        N, dx = cells
        out["offsets"] = np.arange(-(N - 1), N)
        out["cell"] = np.stack([w_mean(rts, res, R0, dx) if m == 0 else w_offset(rts, res, int(m), dx)
                                for m in out["offsets"]], axis=1)
    return out


# ---------------------------------------------------------------------------------------------------------
# GPU: direct quadrature over real k (check of the residues)
# ---------------------------------------------------------------------------------------------------------
def quad_gpu(cof, det, weight, lam_max=600.0, n=40_000_001, chunk=2_000_001):
    """(1 / 2 pi) int_{-lam_max}^{lam_max} cof / det * weight(lam) dlam by Simpson's rule on the GPU.
    cof, det: polynomial coefficients (highest first) for one value of s."""
    c = torch.as_tensor(np.asarray(cof).ravel(), dtype=torch.complex128, device=DEV)
    d = torch.as_tensor(np.asarray(det).ravel(), dtype=torch.complex128, device=DEV)
    h = 2 * lam_max / (n - 1)
    tot = torch.zeros((), dtype=torch.complex128, device=DEV)
    i0 = 0
    while i0 < n - 1:
        i1 = min(i0 + chunk - 1, n - 1)
        if (i1 - i0) % 2:
            i1 -= 1
        lam = -lam_max + h * torch.arange(i0, i1 + 1, dtype=torch.float64, device=DEV)
        lc = lam.to(torch.complex128)
        num = torch.zeros_like(lc)
        for a in c:
            num = num * lc + a
        den = torch.zeros_like(lc)
        for a in d:
            den = den * lc + a
        f = num / den * weight(lam)
        w = torch.full((i1 - i0 + 1,), 2.0, dtype=torch.float64, device=DEV)
        w[1::2] = 4.0
        w[0] = w[-1] = 1.0
        tot = tot + (f * w).sum() * (h / 3)
        i0 = i1
    return complex(tot.item()) / (2 * np.pi)


# ---------------------------------------------------------------------------------------------------------
# GPU: argument principle
# ---------------------------------------------------------------------------------------------------------
def _phase_sum(sign):
    """Total change of the argument along the last axis from the unit complex numbers sign."""
    return torch.angle(sign[..., 1:] * torch.conj(sign[..., :-1])).sum(dim=-1)


def count_scalar(KP, KD, Om, s_arc, Gi, Ga, Hi=None, Ha=None, M=MV, mode="base", chunk=4000):
    """Unstable roots of chi = A0 + B N_c for every (Kp, Kd), on the GPU.
    mode 'base'      air force H u, guideway loaded by the magnet (the manuscript)
         'relative'  air force H (u - w), guideway loaded by the magnet only
         'reaction'  air force H (u - w), and its reaction carried by the crown as well"""
    kap, kD, a = vehicle(M)
    n_i = len(Om)
    s = torch.as_tensor(np.r_[1j * Om, s_arc], dtype=torch.complex128, device=DEV)
    G = torch.as_tensor(np.r_[Gi, Ga], dtype=torch.complex128, device=DEV)
    H = torch.zeros_like(s) if Hi is None else torch.as_tensor(np.r_[Hi, Ha], dtype=torch.complex128, device=DEV)
    if mode == "base":
        A0, B = (s + a) * (M * s ** 2 - H), 1 + G * (M * s ** 2 - H)
    elif mode == "relative":
        A0, B = (s + a) * (M * s ** 2 - H), 1 + G * M * s ** 2
    else:
        B = 1 + G * M * s ** 2
        A0 = (s + a) * (M * s ** 2 - H * B)
    kp = torch.as_tensor(np.asarray(KP, float).ravel(), dtype=torch.float64, device=DEV)
    kd = torch.as_tensor(np.asarray(KD, float).ravel(), dtype=torch.float64, device=DEV)
    out = torch.empty(kp.numel(), dtype=torch.float64, device=DEV)
    for i0 in range(0, kp.numel(), chunk):
        Nc = kap * (kp[i0:i0 + chunk, None] + kd[i0:i0 + chunk, None] * s[None, :]) - kD * a
        chi = A0[None, :] + B[None, :] * Nc
        sg = chi / chi.abs()
        out[i0:i0 + chunk] = (_phase_sum(sg[:, n_i:]) - 2 * _phase_sum(sg[:, :n_i])) / (2 * np.pi)
    return torch.round(out).cpu().numpy().reshape(np.shape(KP))


def count_local(KP, KD, Om, s_arc, cell, Hi=None, Ha=None, M=MV, budget=3.0e9):
    """Unstable roots of the system with N stations that control their own gaps, on the GPU.
    cell: (n_s, 2 N - 1) cell-averaged kernel on the contour (imaginary axis, then the arc)."""
    kap, kD, a = vehicle(M)
    n_i, n_s = len(Om), len(Om) + len(s_arc)
    N = (cell.shape[1] + 1) // 2
    s = torch.as_tensor(np.r_[1j * Om, s_arc], dtype=torch.complex128, device=DEV)
    H = torch.zeros_like(s) if Hi is None else torch.as_tensor(np.r_[Hi, Ha], dtype=torch.complex128, device=DEV)
    g = torch.as_tensor(cell, dtype=torch.complex128, device=DEV)
    ii = torch.arange(N, device=DEV)
    Gm = g[:, (ii[:, None] - ii[None, :]) + N - 1]                      # (n_s, N, N)
    M0 = torch.zeros((n_s, N + 1, N + 1), dtype=torch.complex128, device=DEV)
    M0[:, 0, 0] = M * s ** 2 - H
    M0[:, 0, 1:] = -1.0
    M0[:, ii + 1, ii + 1] = (s + a)[:, None]
    M1 = torch.zeros_like(M0)
    M1[:, 1:, 0] = 1.0 / N
    M1[:, 1:, 1:] = Gm / N
    kp = torch.as_tensor(np.asarray(KP, float).ravel(), dtype=torch.float64, device=DEV)
    kd = torch.as_tensor(np.asarray(KD, float).ravel(), dtype=torch.float64, device=DEV)
    out = torch.empty(kp.numel(), dtype=torch.float64, device=DEV)
    per = n_s * (N + 1) ** 2 * 16
    step = max(1, int(budget // per))
    for i0 in range(0, kp.numel(), step):
        Nc = kap * (kp[i0:i0 + step, None] + kd[i0:i0 + step, None] * s[None, :]) - kD * a
        A = M0[None] + Nc[:, :, None, None] * M1[None]
        sg = torch.linalg.slogdet(A).sign
        out[i0:i0 + step] = (_phase_sum(sg[:, n_i:]) - 2 * _phase_sum(sg[:, :n_i])) / (2 * np.pi)
        del A, sg
    return torch.round(out).cpu().numpy().reshape(np.shape(KP))


def stable_interval(n, x):
    st = x[np.asarray(n) == 0]
    return (float(st.min()), float(st.max())) if st.size else (np.nan, np.nan)


# ---------------------------------------------------------------------------------------------------------
def cmd_check():
    Om, s_arc, d = contour()
    print(f"device {DEV}; tube R = {R_T:.4f} m, h = {H_T * 1e3:.2f} mm")
    t0 = time.time()
    k = shell_kernels(np.r_[1j * Om, s_arc], 300.0, lengths=(1e-3, 20.0), cells=(40, 0.5))
    print(f"kernels on the contour ({len(Om) + len(s_arc)} points, 31 orders, 79 offsets): {time.time() - t0:.1f} s")
    ref = np.r_[d["shell_V300_Gi"], d["shell_V300_Ga"]]
    print(f"point receptance against Gdata.npz (shell, 300 m/s, vacuum): largest relative difference "
          f"{np.max(np.abs(k['point'] - ref) / np.abs(ref)):.2e}")
    print(f"mean over 1 mm against the point value: {np.max(np.abs(k['mean'][1e-3] - k['point']) / np.abs(k['point'])):.2e}")
    N = 40
    wsum = (k["cell"] * (N - np.abs(k["offsets"]))[None, :]).sum(axis=1) / N ** 2
    print(f"mean of the 40 x 40 cell kernel against the mean over 20 m: "
          f"{np.max(np.abs(wsum - k['mean'][20.0]) / np.abs(k['mean'][20.0])):.2e}")
    kb = beam_kernels(np.r_[1j * Om, s_arc], 300.0, lengths=(1e-3, 20.0), cells=(40, 0.5))
    refb = np.r_[d["beam_V300_Gi"], d["beam_V300_Ga"]]
    print(f"beam point receptance against Gdata.npz: {np.max(np.abs(kb['point'] - refb) / np.abs(refb)):.2e}")
    wsum = (kb["cell"] * (N - np.abs(kb["offsets"]))[None, :]).sum(axis=1) / N ** 2
    print(f"beam: mean of the cell kernel against the mean over 20 m: "
          f"{np.max(np.abs(wsum - kb['mean'][20.0]) / np.abs(kb['mean'][20.0])):.2e}")
    # direct quadrature on the GPU for a few values of s and orders
    tube = sh.Tube(R_T, H_T, kfound=KF, cfound=CF)
    Lp, dp = 20.0 / R_T, 0.5 / R_T
    print("direct quadrature over real k on the GPU (4e7 points, |k R| < 600) against the residues;"
          " differences in units of the point value of the order")
    print("   s (1/s)            order   point       mean 20 m    offset +3 cells   offset -7 cells   time")
    for s in (2.0 + 10j, 1.0 + 56j, 0.5 + 250j, 30.0 + 0j):
        for nn in (0, 1, 2, 3, 8, 20):
            rts, res, R0, cof, det = shell_poles(tube, nn, np.array([s]), 300.0, PVAC)
            t0 = time.time()
            ex = [w_point(rts, res)[0], w_mean(rts, res, R0, Lp)[0], w_offset(rts, res, 3, dp)[0],
                  w_offset(rts, res, -7, dp)[0]]
            wts = [lambda x: torch.ones_like(x, dtype=torch.complex128),
                   lambda x: (torch.sinc(x * Lp / (2 * np.pi)) ** 2).to(torch.complex128),
                   lambda x: (torch.sinc(x * dp / (2 * np.pi)) ** 2) * torch.exp(-1j * x * 3 * dp),
                   lambda x: (torch.sinc(x * dp / (2 * np.pi)) ** 2) * torch.exp(1j * x * 7 * dp)]
            num = [quad_gpu(cof[0], det[0], w) for w in wts]
            err = [abs(a - b) / abs(ex[0]) for a, b in zip(num, ex)]      # relative to the point value
            print(f"   {s.real:5.1f} + {s.imag:5.1f}i   {nn:5d}   " + "   ".join(f"{e:9.2e}" for e in err)
                  + f"      {time.time() - t0:5.1f} s")


def cmd_receptance():
    lengths = (2.0, 5.0, 10.0, 20.0)
    rows = []
    print("static receptance of the crown in the frame of the load (s -> 0), 1e-9 m/N")
    print("   V (m/s)   guideway   point    " + "   ".join(f"mean {L:g} m" for L in lengths) + "   point / beam point")
    for V in (0.0, 100.0, 300.0):
        s0 = np.array([1e-6 + 0j])
        ks = shell_kernels(s0, V, lengths=lengths)
        kb = beam_kernels(s0, V, lengths=lengths)
        k1 = shell_kernels(s0, V, p=0.0, lengths=lengths)
        for name, k in (("beam", kb), ("shell, vacuum", ks), ("shell, 1 atm", k1)):
            v = [k["point"][0].real] + [k["mean"][L][0].real for L in lengths]
            print(f"   {V:7.0f}   {name:14s}" + "  ".join(f"{1e9 * x:9.3f}" for x in v)
                  + f"   {k['point'][0].real / kb['point'][0].real:6.2f}")
            rows.append(dict(V=V, guideway=name, s="0", point=v[0], **{f"mean_{L:g}m": x for L, x in zip(lengths, v[1:])}))
        print("             ratio shell (vacuum) / beam:  " + "  ".join(
            f"{a / b:9.2f}" for a, b in zip([ks["point"][0].real] + [ks["mean"][L][0].real for L in lengths],
                                            [kb["point"][0].real] + [kb["mean"][L][0].real for L in lengths])))
    print("\nreceptance at s = i omega, 300 m/s, vacuum (1e-9 m/N): point, mean over 20 m; shell and beam")
    f = np.array([1.0, 2.0, 5.0, 8.86, 14.0, 20.0, 40.0])
    s = 2j * np.pi * f
    ks, kb = shell_kernels(s, 300.0, lengths=(20.0,)), beam_kernels(s, 300.0, lengths=(20.0,))
    for i, fi in enumerate(f):
        a, b, c, e = ks["point"][i], ks["mean"][20.0][i], kb["point"][i], kb["mean"][20.0][i]
        print(f"   {fi:6.2f} Hz   shell {1e9 * a.real:8.2f} {1e9 * a.imag:+8.2f}i -> {1e9 * b.real:8.2f} {1e9 * b.imag:+8.2f}i"
              f"   beam {1e9 * c.real:7.3f} {1e9 * c.imag:+7.3f}i -> {1e9 * e.real:7.3f} {1e9 * e.imag:+7.3f}i"
              f"   |shell| / |beam|: {abs(a) / abs(c):6.2f} -> {abs(b) / abs(e):6.2f}")
        rows.append(dict(V=300.0, guideway="shell, vacuum", s=f"i 2 pi {fi:g}", point=a, mean_20m=b))
        rows.append(dict(V=300.0, guideway="beam", s=f"i 2 pi {fi:g}", point=c, mean_20m=e))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("V", "guideway", "s", "point"), k))
    with open(os.path.join(OUT, "receptance.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("written", os.path.join(OUT, "receptance.csv"))


def cmd_stability(speeds=(100.0, 200.0, 300.0, 400.0, 450.0, 500.0, 525.0, 550.0, 575.0, 600.0, 650.0),
                  N=40, L=20.0):
    Om, s_arc, d = contour()
    # The contour of the manuscript starts at 0.02 rad/s. With N stations the system has N - 1 real roots
    # near -a = -1.46 1/s, and the phase that the gap between -0.02i and +0.02i leaves out (1.6 degrees for
    # each) adds to that of the slow root near the divergence boundary: the count is then off by one for Kp
    # within 0.3 kV/m of Kp,min. The axis is therefore continued down to 1e-5 rad/s.
    Om = np.r_[np.geomspace(1e-5, Om[0], 81)[:-1], Om]
    s_all = np.r_[1j * Om, s_arc]
    n_i = len(Om)
    kp_line = np.arange(0.0, 200.001e3, 100.0)
    kd_col = np.arange(0.0, 40.001e3, 250.0)
    rows = []
    print(f"device {DEV}; {N} stations over {L:g} m; contour of {len(s_all)} points")
    print("stable Kp range at Kd = 20 kV s/m (kV/m) and smallest stable Kd at Kp = 40 kV/m (kV s/m)")
    print("   V (m/s)  guideway        point load              mean gap                local control           time")

    def kd_min(n):
        st = kd_col[np.asarray(n) == 0]
        return float(st.min()) / 1e3 if st.size else np.nan

    for V in speeds:
        for name, kern in (("beam", lambda: beam_kernels(s_all, V, lengths=(L,), cells=(N, L / N))),
                           ("shell, vacuum", lambda: shell_kernels(s_all, V, lengths=(L,), cells=(N, L / N)))):
            t0 = time.time()
            k = kern()
            res = {}
            for model, G in (("point", k["point"]), ("mean", k["mean"][L])):
                n = count_scalar(kp_line, np.full_like(kp_line, 20e3), Om, s_arc, G[:n_i], G[n_i:])
                lo, hi = stable_interval(n, kp_line)
                n2 = count_scalar(np.full_like(kd_col, 40e3), kd_col, Om, s_arc, G[:n_i], G[n_i:])
                res[model] = (lo / 1e3, hi / 1e3, kd_min(n2))
            n = count_local(kp_line, np.full_like(kp_line, 20e3), Om, s_arc, k["cell"])
            lo, hi = stable_interval(n, kp_line)
            n2 = count_local(np.full_like(kd_col, 40e3), kd_col, Om, s_arc, k["cell"])
            res["local"] = (lo / 1e3, hi / 1e3, kd_min(n2))
            print(f"   {V:6.0f}   {name:14s}" + "  ".join(
                f"{res[m][0]:5.1f}-{res[m][1]:5.1f}, Kd {res[m][2]:5.2f}" for m in ("point", "mean", "local"))
                + f"   {time.time() - t0:6.1f} s", flush=True)
            for m in res:
                rows.append(dict(V=V, guideway=name, load=m, Kp_lo_kV=res[m][0], Kp_hi_kV=res[m][1], Kd_min_kVs=res[m][2]))
    with open(os.path.join(OUT, "stability.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written", os.path.join(OUT, "stability.csv"))


def _axis(Om, refine=1):
    """Imaginary axis continued to 1e-5 rad/s; refine > 1 subdivides every interval."""
    Om = np.r_[np.geomspace(1e-5, Om[0], 81)[:-1], Om]
    if refine > 1:
        t = np.arange(len(Om), dtype=float)
        Om = np.exp(np.interp(np.arange(0, len(Om) - 1 + 1e-9, 1.0 / refine), t, np.log(Om)))
    return Om


def cmd_checks():
    """Convergence of the stability results with spread magnets, and the dependence on the magnet length."""
    Om0, s_arc, _ = contour()
    kd_col = np.arange(0.0, 40.001e3, 250.0)
    kp40 = np.full_like(kd_col, 40e3)

    def kd_min(n):
        st = kd_col[np.asarray(n) == 0]
        return float(st.min()) / 1e3 if st.size else np.nan

    print("smallest stable Kd at Kp = 40 kV/m (kV s/m), shell in vacuum")
    print("\n1. number of stations of the local model (20 m) and refinement of the frequency grid")
    for V in (300.0, 575.0, 600.0):
        row = f"   {V:4.0f} m/s:"
        for N, refine in ((20, 1), (40, 1), (80, 1), (40, 4)):
            Om = _axis(Om0, refine)
            k = shell_kernels(np.r_[1j * Om, s_arc], V, lengths=(20.0,), cells=(N, 20.0 / N))
            n = count_local(kp40, kd_col, Om, s_arc, k["cell"])
            row += f"   N = {N}, grid x{refine}: {kd_min(n):5.2f}"
            if N == 40:
                G = k["mean"][20.0]
                nm = count_scalar(kp40, kd_col, Om, s_arc, G[:len(Om)], G[len(Om):])
                row += f" (mean {kd_min(nm):5.2f}; point "
                G = k["point"]
                npt = count_scalar(kp40, kd_col, Om, s_arc, G[:len(Om)], G[len(Om):])
                row += f"{kd_min(npt):5.2f})"
        print(row, flush=True)

    print("\n2. magnet length (mean-gap model): smallest stable Kd at Kp = 40 kV/m; '-' none up to 40 kV s/m")
    lengths = (1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0)
    Om = _axis(Om0)
    n_i = len(Om)
    print("   V (m/s)   point " + "".join(f"{L:6g} m" for L in lengths))
    rows = []
    for V in (300.0, 450.0, 500.0, 525.0, 550.0, 575.0, 600.0, 650.0):
        k = shell_kernels(np.r_[1j * Om, s_arc], V, lengths=lengths)
        vals = []
        for G in [k["point"]] + [k["mean"][L] for L in lengths]:
            vals.append(kd_min(count_scalar(kp40, kd_col, Om, s_arc, G[:n_i], G[n_i:])))
        print(f"   {V:6.0f}  " + "".join(f"{v:7.2f} " if np.isfinite(v) else "      - " for v in vals), flush=True)
        rows.append(dict(V=V, point=vals[0], **{f"L_{L:g}m": v for L, v in zip(lengths, vals[1:])}))
    with open(os.path.join(OUT, "length_scan.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n3. stable share of the window Kp 0-110 kV/m x Kd 0-60 kV s/m (111 x 61) and of the inset "
          "Kp 8-26 x Kd 0-4 (181 x 81)")
    kp, kd = np.arange(0, 110.001e3, 1e3), np.arange(0, 60.001e3, 1e3)
    KP, KD = np.meshgrid(kp, kd)
    kpf, kdf = np.arange(8.0, 26.001, 0.1) * 1e3, np.arange(0.0, 4.001, 0.05) * 1e3
    KPF, KDF = np.meshgrid(kpf, kdf)
    rows = []
    for V in (300.0, 500.0, 600.0):
        k = shell_kernels(np.r_[1j * Om, s_arc], V, lengths=(20.0,), cells=(40, 0.5))
        res = {}
        for model, G in (("point", k["point"]), ("mean", k["mean"][20.0])):
            res[model] = (np.mean(count_scalar(KP, KD, Om, s_arc, G[:n_i], G[n_i:]) == 0),
                          np.mean(count_scalar(KPF, KDF, Om, s_arc, G[:n_i], G[n_i:]) == 0))
        res["local"] = (np.mean(count_local(KP, KD, Om, s_arc, k["cell"]) == 0),
                        np.mean(count_local(KPF, KDF, Om, s_arc, k["cell"]) == 0))
        print(f"   {V:4.0f} m/s: " + "   ".join(f"{m}: window {res[m][0]:.3f}, inset {res[m][1]:.3f}" for m in res),
              flush=True)
        for m in res:
            rows.append(dict(V=V, load=m, share_window=res[m][0], share_inset=res[m][1]))
    with open(os.path.join(OUT, "shares.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written", os.path.join(OUT, "length_scan.csv"), "and shares.csv")


def cmd_scan():
    """Smallest stable Kd at Kp = 40 kV/m against speed for the shell in vacuum with the magnets spread over
    20 m (stations that control their own gaps; mean gap over 20 m and over 10 m for comparison), on the grid
    of tables/min_derivative_gain_vs_speed.csv (25 m/s, 0.1 kV s/m). For Fig. 5d and Table 3 of the manuscript."""
    Om0, s_arc, _ = contour()
    Om = _axis(Om0)
    n_i = len(Om)
    kd_col = np.arange(0.0, 40.001e3, 100.0)
    kp40 = np.full_like(kd_col, 40e3)

    def kd_min(n):
        st = kd_col[np.asarray(n) == 0]
        return float(st.min()) if st.size else np.nan

    rows = []
    print("   V (m/s)   point   local 20 m   mean 20 m   mean 10 m   (smallest stable Kd at Kp = 40 kV/m, kV s/m)")
    for V in np.arange(100.0, 700.001, 25.0):
        k = shell_kernels(np.r_[1j * Om, s_arc], V, lengths=(10.0, 20.0), cells=(40, 0.5))
        v = [kd_min(count_scalar(kp40, kd_col, Om, s_arc, G[:n_i], G[n_i:]))
             for G in (k["point"], k["mean"][20.0], k["mean"][10.0])]
        loc = kd_min(count_local(kp40, kd_col, Om, s_arc, k["cell"]))
        print(f"   {V:6.0f}   {v[0] / 1e3:6.1f}   {loc / 1e3:6.1f}   {v[1] / 1e3:6.1f}   {v[2] / 1e3:6.1f}", flush=True)
        rows.append(dict(V=V, shell_vac_point_Kdmin_Kp40k=v[0], shell_vac_local20m_Kdmin_Kp40k=loc,
                         shell_vac_mean20m_Kdmin_Kp40k=v[1], shell_vac_mean10m_Kdmin_Kp40k=v[2]))
    path = os.path.join(ROOT, "tables", "min_derivative_gain_vs_speed_spread.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({a: ("" if isinstance(b, float) and np.isnan(b) else b) for a, b in r.items()})
    print("written", path)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": cmd_check, "receptance": cmd_receptance, "stability": cmd_stability, "checks": cmd_checks,
     "scan": cmd_scan}[cmd]()
