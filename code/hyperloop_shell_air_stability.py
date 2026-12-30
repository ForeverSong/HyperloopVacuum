"""
Hyperloop tube (shell) effects and residual-air effects on the stability of an
electromagnetically suspended (EMS) vehicle -- preliminary model.

Extends the EMS + guideway model of Faragau et al. (2025, JSV 608:119077):
  * guideway: Sanders thin cylindrical shell (steel) with vacuum prestress
    (net external pressure dp = p_atm - p_i, follower-pressure stiffness),
    smeared supports acting on the n = 1 (beam) harmonic only;
  * vehicle: same EMS magnet, current loop and PD gap control;
  * residual air: quasi-steady aero terms on the vehicle that scale with the
    gas density rho = p_i / (R T): galloping-type damping mu and gap stiffness k_a.

Outputs (written next to this script, in ./output):
  tables/*.csv and figures/*.png

Usage:  python hyperloop_shell_air_stability.py [--quick]
Needs:  numpy, scipy, sympy, matplotlib, pandas
"""
import argparse
import os
import pathlib

import numpy as np
import pandas as pd
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# 1. Parameters (base papers) and the steel tube equivalent to the beam
# --------------------------------------------------------------------------
EI_b, rhoA_b = 25e9, 1400.0             # beam bending stiffness, mass per length
kd, cd = 28e6, 20e3                     # smeared support stiffness / damping
M, Cem, Dss, Rc, g = 7650.0, 0.05, 0.015, 9.71, 9.81
Iss = Dss * np.sqrt(M * g / Cem)
kap = np.sqrt(M * g / Cem)              # kappa
kD = 2 * M * g / Dss                    # magnet negative-stiffness scale k_Delta
a_c = Rc * Dss / (2 * Cem)              # current-loop pole
Kp_min = Rc * np.sqrt(M * g / Cem)
c_beam = (4 * kd * EI_b / rhoA_b**2) ** 0.25

E_s, nu, rho_s = 210e9, 0.3, 7850.0
R_t = np.sqrt((EI_b / (E_s * np.pi)) / (rhoA_b / (2 * np.pi * rho_s)))
h_t = (rhoA_b / (2 * np.pi * rho_s)) / R_t
Dflex = E_s * h_t**3 / (12 * (1 - nu**2))
pcr2 = 3 * Dflex / R_t**3

Rair, gam, Tgas, mu_air, patm = 287.05, 1.4, 293.15, 1.81e-5, 101325.0
c0 = np.sqrt(gam * Rair * Tgas)
V_op = 300.0
pvac = patm - 100.0                      # net external pressure at 100 Pa inside
zeta_s = 1e-4                            # Kelvin-Voigt damping of the shell [s] (my pick)
b_rail = 0.30                            # circumferential width of the rail load [m] (my pick)

# aero coefficients (assumptions): S_eff makes mu = 4000 N s/m at 1 atm and 300 m/s
S_eff = 2 * 4000.0 / (1.204 * V_op)
S_gap_nom = 20.0 * 2.0 * 1.0 / 0.2      # L_pod * W_pod * C'_h / H_clear

# --------------------------------------------------------------------------
# 2. Sanders shell stiffness matrix (per circumferential order n), symbolic
#    u = U cos(n th), v = V sin(n th), w = W cos(n th), all * exp(-i k x)
# --------------------------------------------------------------------------
k = sp.symbols("k", real=True)
n, R_, h_, E_, nu_ = sp.symbols("n R h E nu", real=True)
I = sp.I
Kmem = E_ * h_ / (1 - nu_**2)
Dben = E_ * h_**3 / (12 * (1 - nu_**2))
a_x = [-I * k, 0, 0]
a_th = [0, n / R_, 1 / R_]
a_g = [-n / R_, -I * k, 0]
b_x = [0, 0, k**2]
b_th = [0, n / R_**2, n**2 / R_**2]
b_t = [n / (4 * R_**2), -sp.Rational(3, 4) * I * k / R_, -I * k * n / R_]   # Sanders twist
cj = sp.conjugate
coef_funcs = {}
for i in range(3):
    for j in range(3):
        mem = (cj(a_x[i]) * a_x[j] + cj(a_th[i]) * a_th[j]
               + nu_ * (cj(a_x[i]) * a_th[j] + cj(a_th[i]) * a_x[j])
               + (1 - nu_) / 2 * cj(a_g[i]) * a_g[j])
        ben = (cj(b_x[i]) * b_x[j] + cj(b_th[i]) * b_th[j]
               + nu_ * (cj(b_x[i]) * b_th[j] + cj(b_th[i]) * b_x[j])
               + 2 * (1 - nu_) * cj(b_t[i]) * b_t[j])
        poly = sp.Poly(sp.expand(Kmem * mem + Dben * ben), k)
        coef_funcs[(i, j)] = [sp.lambdify((n, R_, h_, E_, nu_), c, "numpy") for c in poly.all_coeffs()]


def K_coeffs(nn, R, h, p=0.0, c_ax=1.0, kfound=0.0):
    """poly coefficients in k (highest first): elastic K, prestress Kp, foundation Kf"""
    Kc = [[np.array([complex(f(nn, R, h, E_s, nu)) for f in coef_funcs[(i, j)]]) for j in range(3)] for i in range(3)]
    Kp = [[np.zeros(1, complex) for _ in range(3)] for _ in range(3)]
    Kp[2][2] = np.array([-c_ax * p * R / 2, 0, p / R * (1 - nn**2)], dtype=complex)
    Kf = [[np.zeros(1, complex) for _ in range(3)] for _ in range(3)]
    if nn == 1 and kfound:
        kf = kfound / (4 * np.pi * R)
        Kf[1][1] = np.array([kf], complex); Kf[2][2] = np.array([kf], complex)
        Kf[1][2] = np.array([-kf], complex); Kf[2][1] = np.array([-kf], complex)
    return Kc, Kp, Kf


def Kmat_num(nn, kk, R, h, p=0.0, kfound=0.0):
    Kc, Kp, Kf = K_coeffs(nn, R, h, p=p, kfound=kfound)
    kk = np.atleast_1d(kk)
    Km = np.zeros(kk.shape + (3, 3), complex)
    for i in range(3):
        for j in range(3):
            Km[..., i, j] = np.polyval(Kc[i][j], kk) + np.polyval(Kp[i][j], kk) + np.polyval(Kf[i][j], kk)
    if nn == 0:
        Km = Km[..., [0, 2]][..., [0, 2], :]
    return Km


def branches(nn, kk, R, h, p=0.0, kfound=0.0):
    Km = Kmat_num(nn, kk, R, h, p, kfound)
    ev = np.linalg.eigvalsh(0.5 * (Km + np.conj(np.swapaxes(Km, -1, -2))))
    w2 = ev / (rho_s * h)
    return np.sqrt(np.clip(w2, 0, None)), w2


kgrid = np.concatenate([np.linspace(1e-3, 0.05, 200), np.geomspace(0.05, 30, 3000)])


def crit_speed(nn, R, h, p, kfound=0.0, nbr=2):
    w, _ = branches(nn, kgrid, R, h, p=p, kfound=kfound)
    c = w[:, :nbr] / kgrid[:, None]
    j = np.unravel_index(np.nanargmin(c), c.shape)
    return c[j], kgrid[j[0]], w[j] / (2 * np.pi)


# --------------------------------------------------------------------------
# 3. Moving-load receptance at the crown, G(s), exact by residues (vectorised)
# --------------------------------------------------------------------------
def _pad(a, L):
    a = np.atleast_2d(a)
    return a if a.shape[1] == L else np.concatenate([np.zeros((a.shape[0], L - a.shape[1]), complex), a], axis=1)


def _add(*arrs):
    L = max(np.atleast_2d(x).shape[1] for x in arrs)
    N = max(np.atleast_2d(x).shape[0] for x in arrs)
    out = np.zeros((N, L), complex)
    for x in arrs:
        out = out + _pad(x, L)
    return out


def _mul(a, b):
    a = np.atleast_2d(a); b = np.atleast_2d(b)
    N = max(a.shape[0], b.shape[0]); la, lb = a.shape[1], b.shape[1]
    out = np.zeros((N, la + lb - 1), complex)
    for i in range(la):
        out[:, i:i + lb] += a[:, i:i + 1] * b
    return out


def _polyval(c, x):
    y = np.zeros(x.shape, complex)
    for j in range(c.shape[1]):
        y = y * x + c[:, j:j + 1]
    return y


def _roots(c):
    while np.all(np.abs(c[:, 0]) < 1e-300) and c.shape[1] > 1:
        c = c[:, 1:]
    d = c.shape[1] - 1
    Cm = np.zeros((c.shape[0], d, d), complex)
    Cm[:, 0, :] = -c[:, 1:] / c[:, :1]
    Cm[:, np.arange(1, d), np.arange(0, d - 1)] = 1.0
    return np.linalg.eigvals(Cm), c


_cache = {}


def _lam_coeffs(nn, R, h, p, kfound):
    key = (nn, R, h, p, kfound)
    if key not in _cache:
        Kc, Kp, Kf = K_coeffs(nn, R, h, p=p, kfound=kfound)
        def resc(c):
            c = np.asarray(c, complex); m = np.arange(len(c) - 1, -1, -1); return c / R**m
        _cache[key] = ([[resc(Kc[i][j]) for j in range(3)] for i in range(3)],
                       [[resc(Kp[i][j]) for j in range(3)] for i in range(3)],
                       [[resc(Kf[i][j]) for j in range(3)] for i in range(3)])
    return _cache[key]


def H33_int(nn, R, h, s_arr, V, p, zeta, kfound=0.0, cfound=0.0):
    """(1/2pi) * integral over real k of the radial-radial receptance of harmonic n, for an array of s"""
    s_arr = np.asarray(s_arr, complex); N = len(s_arr)
    Kc, Kp, Kf = _lam_coeffs(nn, R, h, p, kfound)
    D1 = np.stack([np.full(N, 1j * V / R), s_arr], axis=1)          # s + i k V  (in lam = kR)
    damp = np.stack([np.full(N, 1j * zeta * V / R), 1 + zeta * s_arr], axis=1)
    D2 = _mul(D1, D1)
    idx = [0, 2] if nn == 0 else [0, 1, 2]
    A = {}
    for i in idx:
        for j in idx:
            e = _add(_mul(Kc[i][j][None, :], damp), Kp[i][j][None, :], Kf[i][j][None, :])
            if nn == 1 and cfound and (i, j) in [(1, 1), (2, 2), (1, 2), (2, 1)]:
                e = _add(e, (cfound / (4 * np.pi * R) * (1 if i == j else -1)) * D1)
            if i == j:
                e = _add(e, rho_s * h * D2)
            A[(i, j)] = e
    if nn == 0:
        det = _add(_mul(A[(0, 0)], A[(2, 2)]), -_mul(A[(0, 2)], A[(2, 0)])); cof = A[(0, 0)]
    else:
        m11 = _add(_mul(A[(1, 1)], A[(2, 2)]), -_mul(A[(1, 2)], A[(2, 1)]))
        m12 = _add(_mul(A[(1, 0)], A[(2, 2)]), -_mul(A[(1, 2)], A[(2, 0)]))
        m13 = _add(_mul(A[(1, 0)], A[(2, 1)]), -_mul(A[(1, 1)], A[(2, 0)]))
        det = _add(_mul(A[(0, 0)], m11), -_mul(A[(0, 1)], m12), _mul(A[(0, 2)], m13))
        cof = _add(_mul(A[(0, 0)], A[(1, 1)]), -_mul(A[(0, 1)], A[(1, 0)]))
    rts, det = _roots(det)
    ddet = det[:, :-1] * np.arange(det.shape[1] - 1, 0, -1)[None, :]
    res = _polyval(cof, rts) / _polyval(ddet, rts)
    res = np.where(rts.imag > 0, res, 0.0)
    return 1j * res.sum(axis=1) / R


def G_shell(s_arr, V, R=R_t, h=h_t, p=pvac, zeta=zeta_s, Nn=30, b=b_rail):
    th0 = b / (2 * R); tot = np.zeros(len(s_arr), complex)
    for nn in range(Nn + 1):
        eps = 1.0 if nn == 0 else 2.0
        sinc = 1.0 if nn == 0 else np.sin(nn * th0) / (nn * th0)
        tot += eps * sinc / (2 * np.pi * R) * H33_int(nn, R, h, s_arr, V, p, zeta,
                                                       kd if nn == 1 else 0.0, cd if nn == 1 else 0.0)
    return tot


def G_beam(s_arr, V, EI=EI_b, rA=rhoA_b, kf=kd, cf=cd):
    out = []
    for s in np.atleast_1d(s_arr):
        D1 = np.array([1j * V, s], complex)
        poly = np.polyadd(np.polyadd(np.array([EI, 0, 0, 0, 0], complex), rA * np.polymul(D1, D1)),
                          np.polyadd(cf * D1, np.array([kf], complex)))
        rts = np.roots(np.trim_zeros(poly, "f")); up = rts[rts.imag > 0]
        out.append(1j * np.sum(1.0 / np.polyval(np.polyder(poly), up)))
    return np.array(out)


# --------------------------------------------------------------------------
# 4. Stability: characteristic function, D-curves, argument-principle counts
#    chi(s) = (s+a) m(s) + [1 + G m(s)] [kappa (Kp + Kd s) - kD a],  m = M s^2 - mu s + k_a
# --------------------------------------------------------------------------
def count_unstable(KP, KD, Om, Gi, s_arc, Ga, mu=0.0, ka=0.0):
    sI = 1j * Om
    mI = M * sI**2 - mu * sI + ka; mA = M * s_arc**2 - mu * s_arc + ka
    A0i, Bi = (sI + a_c) * mI, 1 + Gi * mI
    A0a, Ba = (s_arc + a_c) * mA, 1 + Ga * mA
    kp = KP.ravel(); kdv = KD.ravel(); out = np.empty(kp.size)
    for i0 in range(0, kp.size, 400):
        kp_ = kp[i0:i0 + 400, None]; kd_ = kdv[i0:i0 + 400, None]
        ci = A0i[None] + Bi[None] * (kap * (kp_ + kd_ * sI[None]) - kD * a_c)
        ca = A0a[None] + Ba[None] * (kap * (kp_ + kd_ * s_arc[None]) - kD * a_c)
        du = np.unwrap(np.angle(ci), axis=1); du = du[:, -1] - du[:, 0]
        da = np.unwrap(np.angle(ca), axis=1); da = da[:, -1] - da[:, 0]
        out[i0:i0 + 400] = (da - 2 * du) / (2 * np.pi)
    return np.round(out).reshape(KP.shape)


def aero_terms(p, V=V_op, S_e=S_eff, S_g=S_gap_nom):
    rho = p / (Rair * Tgas); q = 0.5 * rho * V**2
    return 0.5 * rho * V * S_e, -q * S_g


def width_ratio(p, Kd=20e3, **kw):
    mu, ka = aero_terms(p, **kw)
    return (1 - mu / (a_c * M)) * (1 - (mu * a_c - ka) / (kap * Kd))


def main(quick=False):
    print(f"equivalent tube: R = {R_t:.4f} m, h = {h_t*1e3:.2f} mm, p_cr2 = {pcr2/1e3:.1f} kPa; beam c_cr = {c_beam:.0f} m/s")
    # critical speeds per harmonic
    rows = []
    for nn in range(0, 7):
        for lab, pp in [("1 atm inside", 0.0), ("100 Pa inside", pvac)]:
            c, kc, f = crit_speed(nn, R_t, h_t, pp, kd if nn == 1 else 0.0)
            rows.append(dict(n=nn, case=lab, c_cr_m_s=c, wavelength_m=2 * np.pi / kc, f_Hz=f))
    pd.DataFrame(rows).to_csv(OUT / "tables" / "shell_critical_speeds.csv", index=False)

    # critical speed vs wall thickness
    hs = np.linspace(0.008, 0.045, 38); sw = []
    for hh in hs:
        pc2 = 3 * E_s * hh**3 / (12 * (1 - nu**2)) / R_t**3
        EIh, rAh = E_s * np.pi * R_t**3 * hh, 2 * np.pi * R_t * hh * rho_s
        sw.append(dict(h_mm=hh * 1e3,
                       c_n2_1atm=crit_speed(2, R_t, hh, 0.0)[0],
                       c_n2_vac=crit_speed(2, R_t, hh, pvac)[0] if pc2 > pvac else np.nan,
                       c_n3_vac=crit_speed(3, R_t, hh, pvac)[0] if pc2 > pvac else np.nan,
                       c_tang=(E_s**2 * hh**2 / (3 * rho_s**2 * R_t**2 * (1 - nu**2)))**0.25,
                       c_beam=(4 * kd * EIh / rAh**2)**0.25))
    sw = pd.DataFrame(sw); sw.to_csv(OUT / "tables" / "critical_speed_vs_wall_thickness.csv", index=False)

    # stability maps
    Rsc = 4000.0
    nOm = (1500, 2000) if quick else (3500, 5000)
    Om = np.unique(np.concatenate([np.geomspace(0.02, Rsc, nOm[0]), np.linspace(0.5, 600, nOm[1])]))
    s_arc = Rsc * np.exp(1j * np.linspace(-np.pi / 2, np.pi / 2, 601 if quick else 1201))
    kp_ax = np.linspace(0, 110e3, 91 if quick else 181); kd_ax = np.linspace(0, 60e3, 76 if quick else 151)
    KP, KD = np.meshgrid(kp_ax, kd_ax)
    cases = {"rigid": None,
             "beam_V300": lambda s: G_beam(s, 300.0),
             "shell_V300": lambda s: G_shell(s, 300.0, p=pvac),
             "shell_V300_1atm": lambda s: G_shell(s, 300.0, p=0.0),
             "shell_V500": lambda s: G_shell(s, 500.0, p=pvac)}
    maps = {}
    for name, f in cases.items():
        Gi = np.zeros_like(Om, complex) if f is None else f(1j * Om)
        Ga = np.zeros_like(s_arc, complex) if f is None else f(s_arc)
        maps[name] = count_unstable(KP, KD, Om, Gi, s_arc, Ga)
        print(f"{name}: stable share of window {np.mean(maps[name] == 0):.3f}")

    # aero criterion (rigid guideway, closed form)
    pp = np.geomspace(10, patm, 400)
    crit_rows = []
    for lab, kw in [("both, nominal", {}), ("galloping only", dict(S_g=0.0)), ("gap stiffness only", dict(S_e=0.0)),
                    ("both, low", dict(S_e=5.0, S_g=20.0)), ("both, high", dict(S_e=50.0, S_g=600.0))]:
        eps = 1 - width_ratio(pp, **kw)
        crit_rows.append(dict(case=lab, p_star_1pct_Pa=np.interp(0.01, eps, pp), p_star_10pct_Pa=np.interp(0.10, eps, pp)))
    pd.DataFrame(crit_rows).to_csv(OUT / "tables" / "aero_pressure_criterion.csv", index=False)

    # simple figures (plain matplotlib)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, nm in zip(axs, ["beam_V300", "shell_V300", "shell_V500"]):
        ax.contourf(kp_ax / 1e3, kd_ax / 1e3, (maps[nm] == 0).astype(float), levels=[0.5, 1.5], colors=["#d6eaf8"])
        ax.contour(kp_ax / 1e3, kd_ax / 1e3, (maps["rigid"] == 0).astype(float), levels=[0.5], colors=["0.5"], linestyles=":")
        ax.set_title(nm); ax.set_xlabel("Kp (kV/m)"); ax.set_ylabel("Kd (kVs/m)")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "stability_maps.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.loglog(pp, 100 * (1 - width_ratio(pp)), label="both (nominal)")
    ax.loglog(pp, 100 * (1 - width_ratio(pp, S_g=0.0)), label="galloping damping")
    ax.loglog(pp, 100 * (1 - width_ratio(pp, S_e=0.0)), label="gap stiffness")
    ax.axhline(1, ls=":", c="0.5"); ax.axvline(100, ls="--", c="0.3")
    ax.set_xlabel("Pressure inside the tube (Pa)"); ax.set_ylabel("Loss of stable Kp range (%)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "vacuum_criterion.png", dpi=200); plt.close(fig)
    print(f"done; outputs in {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="coarser grids (about a minute)")
    main(quick=ap.parse_args().quick)
