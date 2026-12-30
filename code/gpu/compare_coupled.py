"""Two-way coupled 3D runs (run_coupled.py) against the roots of the characteristic function chi(s)
with the transfer function H(s) identified from the forced-heave runs of the same mesh.

  python code/gpu/compare_coupled.py predict coarse      roots only (before the coupled runs)
  python code/gpu/compare_coupled.py coarse              fit of the coupled responses against the roots

H(s): static stiffness from the +5/-5 mm pair and K(f), C(f) from the forced-heave pair of the level
(summary_levels.dynamic_level: the long pair fitted over a late window when it exists), times p_target
(the Euler forces are proportional to the pressure). Two roots are given:
  p-k         H(s) ~ -K(w) - C(w) s with w = Im s, as in code/coupled_check.py; exact on the stability
              boundary (sigma = 0) and first-order wrong in sigma away from it;
  continued   H(s) = H(iw) + sigma dH/d(iw), the first-order continuation of the identified H(iw) to
              complex s (derivatives of the pchip curves). The correction is -sigma K'(w) on the
              imaginary part: K falls quickly with frequency (added mass), so a decaying oscillation
              sees less damping and a growing one more damping than the p-k form assumes.
The response is fitted with a decaying or growing oscillation plus a real exponential and an offset
from 0.1 s after the kick to T_VALID = 2.15 s: later the wave reflected at the inlet is at the pod (the
drag of cpl_ref jumps at 2.19 s; the coarse runs of 2026-12-22 went on to 2.5 s). From the fitted root
the script also gives the K and C that the coupled run implies at its frequency (chi(s) = 0 solved for
H(s), moved to the imaginary axis with the same dH/ds).
Writes results_raw/gpu/<level>/coupled_analysis.npz.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import summary_levels as sl                      # noqa: E402
import coupled_check as cc                       # noqa: E402
from hyperloop_tube_ems.ems_coupling import M, kap, kD, a_c   # noqa: E402

KPS = (30e3, 48e3, 60e3)
KD, P_T = 20e3, 101325.0
T_VALID = 2.15


def gains(level):
    """Gains of the coupled runs present for the level (folders cpl_kp<number>), else the default three."""
    import re
    d = os.path.join(ROOT, "results_raw", "gpu", level)
    kp = sorted(1e3 * float(m.group(1)) for m in (re.fullmatch(r"cpl_kp(\d+(?:\.\d+)?)", n) for n in os.listdir(d))
                if m and os.path.exists(os.path.join(d, m.group(0), "coupled.npz"))) if os.path.isdir(d) else []
    return tuple(kp) or KPS


def level_H(level):
    f, K, C, _ = sl.dynamic_level(level)
    K0 = sl.static_level(level)["K"] * P_T
    om = 2 * np.pi * f
    return K0, om, P_T * (-K - 1j * om * C)


def curves(K0, om, H):
    from scipy.interpolate import PchipInterpolator
    om_t = np.r_[0.0, om]
    return PchipInterpolator(om_t, np.r_[K0, -H.real]), PchipInterpolator(om_t, np.r_[-H.imag[0] / om[0], -H.imag / om])


def dH_ds(fK, fC, w):
    """d/ds of H = -K(w) - i w C(w) along the imaginary axis (s = i w)."""
    return 1j * float(fK.derivative()(w)) - float(fC(w)) - w * float(fC.derivative()(w))


def pk(Kp, K0, om, H):
    s0 = cc.roots(Kp, KD, None)
    s0 = s0[s0.imag > 1.0][0]
    return cc.pk_root(Kp, KD, K0, om, H, s0), s0


def continued(Kp, K0, om, H, s_start):
    """Root of chi(s) = (s + a)(M s^2 - H(s)) + kap (Kp + Kd s) - kD a with H continued to first order."""
    from scipy.optimize import root
    fK, fC = curves(K0, om, H)

    def fun(x):
        sg, w = x
        s = complex(sg, w)
        Hs = -float(fK(w)) - 1j * w * float(fC(w)) + sg * dH_ds(fK, fC, w)
        v = (s + a_c) * (M * s * s - Hs) + kap * (Kp + KD * s) - kD * a_c
        return [v.real, v.imag]
    r = root(fun, [s_start.real, s_start.imag], tol=1e-12)
    return complex(r.x[0], r.x[1])


def boundary(K0, om, H):
    from scipy.optimize import brentq
    return brentq(lambda kp: pk(kp, K0, om, H)[0].real, 42e3, 70e3)


def predict(level):
    K0, om, H = level_H(level)
    print(f"{level}: K0/p = {K0 / P_T:.4f} m; roots of chi(s) at Kd = {KD / 1e3:.0f} kV s/m, p = {P_T:.0f} Pa")
    for Kp in KPS:
        s, s0 = pk(Kp, K0, om, H)
        sc = continued(Kp, K0, om, H, s)
        print(f"  Kp = {Kp / 1e3:.0f} kV/m: with air sigma = {sc.real:+.4f} 1/s (p-k {s.real:+.4f}), f = {sc.imag / 2 / np.pi:.4f} Hz;  "
              f"no air sigma = {s0.real:+.4f} 1/s, f = {s0.imag / 2 / np.pi:.4f} Hz")
    print(f"  upper boundary of the stable range: {boundary(K0, om, H) / 1e3:.2f} kV/m")


def fit_response(t, z, t_kick, s_start, t_from=0.1, t_to=T_VALID, every=20):
    from scipy.optimize import least_squares
    w = (t - t_kick >= t_from) & (t <= t_to + 1e-9)
    x, y = (t[w] - t_kick)[::every], z[w][::every]

    def model(par):
        s_, w_, A, B, C, lam, D0 = par
        return np.exp(s_ * x) * (A * np.cos(w_ * x) + B * np.sin(w_ * x)) + C * np.exp(lam * x) + D0
    fit = least_squares(lambda q: model(q) - y, [s_start.real, s_start.imag, 0.0, 3e-4, 0.0, -1.0, 0.0],
                        x_scale=[0.1, 1.0, 1e-4, 1e-4, 1e-4, 0.1, 1e-5])
    return complex(fit.x[0], fit.x[1]), np.sqrt(np.mean(fit.fun ** 2)) / np.sqrt(np.mean(y ** 2)), x[-1]


def analyse(level):
    K0, om, H = level_H(level)
    fK, fC = curves(K0, om, H)
    res = []
    print(f"{level} mesh: coupled 3D run against chi(s) with the H(s) of the same mesh, p = {P_T:.0f} Pa, Kd = {KD / 1e3:.0f} kV s/m")
    print("  Kp   sigma [1/s]: coupled  continued      p-k   no air |   f [Hz]: coupled continued | change by the air: coupled  continued   ratio |"
          " implied K/p   C/p  (curve K/p   C/p)")
    for Kp in gains(level):
        fn = os.path.join(ROOT, "results_raw", "gpu", level, f"cpl_kp{Kp / 1e3:g}", "coupled.npz")
        if not os.path.exists(fn):
            continue
        d = np.load(fn)
        s_pk, s0 = pk(Kp, K0, om, H)
        s_c = continued(Kp, K0, om, H, s_pk)
        s, rms, t_fit = fit_response(d["t"], d["z"], float(d["t_kick"]), s_pk)
        # H at the fitted root from chi(s) = 0, moved to the imaginary axis
        w = s.imag
        Hi = M * s * s + (kap * (Kp + KD * s) - kD * a_c) / (s + a_c) - s.real * dH_ds(fK, fC, w)
        Ki, Ci = -Hi.real / P_T, -Hi.imag / w / P_T
        res.append(dict(Kp=Kp, sigma_cpl=s.real, f_cpl=w / 2 / np.pi, sigma_pk=s_pk.real, f_pk=s_pk.imag / 2 / np.pi,
                        sigma_cont=s_c.real, f_cont=s_c.imag / 2 / np.pi, sigma_noair=s0.real, f_noair=s0.imag / 2 / np.pi,
                        fit_rms=rms, t_fit=t_fit, K_implied=Ki, C_implied=Ci, K_curve=float(fK(w)) / P_T, C_curve=float(fC(w)) / P_T))
        r = res[-1]
        print(f"  {Kp / 1e3:2.0f}   {s.real:+20.4f} {s_c.real:+10.4f} {s_pk.real:+8.4f} {s0.real:+8.4f} | {r['f_cpl']:17.4f} {r['f_cont']:9.4f} |"
              f" {s.real - s0.real:+26.4f} {s_c.real - s0.real:+10.4f} {(s.real - s0.real) / (s_c.real - s0.real):7.3f} |"
              f" {Ki:11.4f} {Ci:.5f}  ({r['K_curve']:.4f} {r['C_curve']:.5f})   fit residual {rms:.2%}, {t_fit:.2f} s after the kick")
    if res:
        np.savez(os.path.join(ROOT, "results_raw", "gpu", level, "coupled_analysis.npz"),
                 **{k: np.array([r[k] for r in res]) for k in res[0]})
        if len(res) > 1:
            kp, sg = np.array([r["Kp"] for r in res]), np.array([r["sigma_cpl"] for r in res])
            if sg.min() < 0 < sg.max():
                i = np.where(sg < 0)[0][-1]
                kb = kp[i] - sg[i] * (kp[i + 1] - kp[i]) / (sg[i + 1] - sg[i])
                print(f"  upper boundary of the stable range: coupled runs (linear between {kp[i] / 1e3:g} and {kp[i + 1] / 1e3:g} kV/m) "
                      f"{kb / 1e3:.2f} kV/m, chi(s) {boundary(K0, om, H) / 1e3:.2f} kV/m")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[2])
    else:
        analyse(sys.argv[1])
