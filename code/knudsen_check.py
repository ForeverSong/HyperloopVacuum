"""Rarefaction check for the air models of the manuscript (Section 2.1, Table 1).

Mean free path from simple kinetic theory, nu = lambda * c_bar / 2 (Gad-el-Hak 1999, Eqs. 6-7):
    lambda = (mu / p) * sqrt(pi * R * T / 2)
Regimes (Gad-el-Hak 1999, Fig. 3 and Sec. 2.5): Navier-Stokes with no slip for Kn <= 1e-3,
with first-order slip / temperature jump for 1e-3 < Kn < 0.1, transition 0.1-10, free molecular > 10.
Laminar boundary layer: delta = 5 sqrt(nu x / U), Kn_delta = lambda / delta (Gad-el-Hak Eqs. 9-10).
Run:  python code/knudsen_check.py
"""
import numpy as np

Rg, gam, kB = 287.05, 1.4, 1.380649e-23
T0 = 293.15
d_air = 3.7e-10                              # hard-sphere diameter of air molecules, m
R_tube, e0, Rp = 1.1554, 0.138, 1.1554 / np.sqrt(2)
H_top, H_mag, V, Lpod = R_tube - e0 - Rp, 0.015, 300.0, 20.0


def mu_suth(T):
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


def mfp(p, T=T0):
    return mu_suth(T) / p * np.sqrt(np.pi * Rg * T / 2)


def main():
    print(f"top gap {H_top:.4f} m, magnet gap {H_mag} m, mu(293 K) = {mu_suth(T0):.3e} Pa s")
    print(f"{'p (Pa)':>9s} {'lambda':>10s} {'Kn top':>9s} {'Kn magnet':>10s} {'spacing/d':>9s} {'coll/s':>9s}"
          f" {'Re_L':>9s} {'Re_gap':>8s}")
    for p in (1, 10, 100, 1e3, 1e4, 101325):
        lam = mfp(p); n = p / (kB * T0); rho = p / (Rg * T0)
        cbar = np.sqrt(8 * Rg * T0 / np.pi)
        print(f"{p:9.0f} {lam:10.3e} {lam / H_top:9.2e} {lam / H_mag:10.2e} {n ** (-1 / 3) / d_air:9.0f}"
              f" {cbar / lam:9.2e} {rho * V * Lpod / mu_suth(T0):9.2e} {rho * V * H_top / mu_suth(T0):8.0f}")
    print("pressure at which Kn of the top gap reaches 0.1:", f"{mfp(1.0) / (0.1 * H_top):.2f} Pa")

    # boundary layer on the pod, 100 Pa and 10 Pa, U = V
    for p in (100.0, 10.0):
        rho = p / (Rg * T0); nu = mu_suth(T0) / rho; lam = mfp(p)
        d = lambda x: 5 * np.sqrt(nu * x / V)
        x_1e3 = (lam / 1e-3 / 5) ** 2 * V / nu          # Kn_delta = 1e-3
        x_1e1 = (lam / 1e-1 / 5) ** 2 * V / nu
        print(f"{p:5.0f} Pa: delta(5 m) = {d(5):.3f} m, delta(20 m) = {d(20):.3f} m; Kn_delta(1 m) = {lam / d(1):.2e},"
              f" Kn_delta < 1e-3 for x > {x_1e3:.2f} m, > 0.1 only for x < {1e3 * x_1e1:.2f} mm;"
              f" delta = H_top/2 at x = {(H_top / 2 / 5) ** 2 * V / nu:.2f} m")

    # precursor shock (shock speed relative to the pod from the 1D leaky-piston theory, Table 7)
    a0 = np.sqrt(gam * Rg * T0)
    for Vp, ws in ((300.0, 170.4), (200.0, 201.1)):
        Ms = (Vp + ws) / a0
        pr = 1 + 2 * gam / (gam + 1) * (Ms ** 2 - 1)
        print(f"V = {Vp:.0f} m/s: shock Mach number {Ms:.3f}, pressure ratio {pr:.3f}")

    # most rarefied point of the 100 Pa runs: expansion over the tail, p/p_tube = 0.147 at x = 19.7 m
    Ms = (300 + 170.4) / a0
    r_rho = (gam + 1) * Ms ** 2 / ((gam - 1) * Ms ** 2 + 2)
    p2 = 1 + 2 * gam / (gam + 1) * (Ms ** 2 - 1); T2 = T0 * p2 / r_rho
    u2 = 2 / (gam + 1) * (Ms - 1 / Ms) * a0                       # gas speed behind the shock, tube frame
    cp = gam * Rg / (gam - 1); Tt = T2 + (300 - u2) ** 2 / (2 * cp); pt = p2 * (Tt / T2) ** (gam / (gam - 1))
    pl = 0.147; Tl = Tt * (pl / pt) ** ((gam - 1) / gam)
    lam_l = mfp(100 * pl, Tl)
    r_tail = Rp * np.sqrt(1 - ((19.7 - 17.0) / 3.0) ** 2)
    print(f"tail, x = 19.7 m: T ~ {Tl:.0f} K (isentropic from the stagnation state), lambda = {1e3 * lam_l:.2f} mm,"
          f" Kn on 0.2 m = {lam_l / 0.2:.1e}, on the local pod radius {r_tail:.2f} m = {lam_l / r_tail:.1e}")
    # tail tip, singular point of the inviscid flow: minimum surface pressure 0.028 p_tube in the medium Euler runs
    # (exports/surface_medium_euler_*.npz, x = 19.95 m; p < 0.1 p_tube on 0.2% of the pod area)
    pl = 0.028; Tl = Tt * (pl / pt) ** ((gam - 1) / gam); lam_l = mfp(100 * pl, Tl)
    print(f"tail tip: T ~ {Tl:.0f} K, lambda = {1e3 * lam_l:.2f} mm, Kn on 0.2 m = {lam_l / 0.2:.1e},"
          f" on the 0.035 m surface cells (bound of the gradient-length Kn) = {lam_l / 0.035:.3f}")

    # first-order Maxwell slip in the top gap: slip length Ls = (2 - s) / s * lambda, s = 0.8 - 1
    for p in (100.0, 10.0):
        for s in (1.0, 0.8):
            k = (2 - s) / s * mfp(p) / H_top
            print(f"{p:5.0f} Pa, sigma_v = {s}: laminar wall shear x {1 / (1 + 2 * k):.4f} (Couette) to"
                  f" x {1 / (1 + 6 * k):.4f} (Poiseuille)")
    # ROM at 10 Pa: K/p = -3.60 m with friction, -4.41 m without; linear in the friction coefficient
    for red in (0.02, 0.03):
        print(f"friction -{100 * red:.0f}%: K/p = {-3.60 + red * (-4.41 + 3.60):.3f} m")


if __name__ == "__main__":
    main()
