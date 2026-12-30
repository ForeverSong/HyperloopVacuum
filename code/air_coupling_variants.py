"""Two checks of the stability analysis with air that need no flow computation.

  python code/air_coupling_variants.py relative   air force on the heave relative to the crown (shell guideway)
  python code/air_coupling_variants.py mass       widening of the stable Kp range against vehicle mass and Kd

relative: the manuscript lets the air force act on the absolute heave u of the vehicle, H u, and loads the
guideway by the magnet alone: chi = (s + a)(M s^2 - H) + [1 + G (M s^2 - H)] N_c. On the shell guideway the
crown moves by an amount comparable to u at the frequency of the suspension, so two bounding variants are
evaluated with the same H:
  'relative'  air force H (u - w) on the vehicle, guideway loaded by the magnet only
              chi = (s + a)(M s^2 - H) + [1 + G M s^2] N_c
  'reaction'  air force H (u - w), and its reaction carried by the crown as well
              chi = (s + a)(M s^2 - H [1 + G M s^2]) + [1 + G M s^2] N_c
(w: crown displacement, G: crown receptance, N_c = kappa (Kp + Kd s) - k_Delta a).

mass: on the rigid guideway the width of the stable Kp range without air is a Kd whatever the mass; the air
changes it by about C_a / (a M) + (a C_a + K) / (kappa Kd) with the derivatives at the flutter frequency, so
the relative widening falls as the vehicle gets heavier. The scan gives the exact values for the calibrated
derivatives of the manuscript.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "manuscript", "figure_code"))
import distributed_load as dl          # noqa: E402
import make_figs as mf                 # noqa: E402

OUT = os.path.join(ROOT, "results_raw", "distload")
PATM = 101325.0


_TAB = {}


def air_tables(key, p):
    if not _TAB:
        _TAB["tab"], _TAB["corr"] = mf.calibrated_tables()
    tab, corr = _TAB["tab"], _TAB["corr"]
    om, K, C = mf.tables_at(tab, p, corr[key])
    Hi, Ha = mf.H_tables(om, K, C, p)
    return Hi, Ha, (om, K, C)


def cmd_relative():
    Om, s_arc, d = dl.contour()
    n_i = len(Om)
    kp, kd = np.arange(0, 110.001e3, 1e3), np.arange(0, 60.001e3, 1e3)
    KP, KD = np.meshgrid(kp, kd)
    kp_line = np.arange(0.0, 200.001e3, 100.0)
    rows = []
    print(f"shell guideway, 300 m/s; window Kp 0-110 kV/m x Kd 0-60 kV s/m (111 x 61 points); device {dl.DEV}")
    for p, gkey in ((PATM, "shell_V300_1atm"), (1.0e4, None), (100.0, "shell_V300")):
        if gkey:
            Gi, Ga = d[gkey + "_Gi"], d[gkey + "_Ga"]
        else:                                  # receptance with the prestress of this tube pressure
            g = dl.shell_kernels(np.r_[1j * Om, s_arc], 300.0, p=PATM - p)["point"]
            Gi, Ga = g[:n_i], g[n_i:]
        n0 = dl.count_scalar(KP, KD, Om, s_arc, Gi, Ga)
        lo0, hi0 = dl.stable_interval(dl.count_scalar(kp_line, np.full_like(kp_line, 20e3), Om, s_arc, Gi, Ga), kp_line)
        print(f"\ntube pressure {p:g} Pa: without air stable share {np.mean(n0 == 0):.3f}, "
              f"Kp range at Kd = 20: {lo0 / 1e3:.1f}-{hi0 / 1e3:.1f} kV/m")
        print("   air force        treatment    stable share   Kp range at Kd = 20 (kV/m)   points that change against no air")
        for key in ("rom", "M4", "ext"):
            Hi, Ha, _ = air_tables(key, p)
            for mode in ("base", "relative", "reaction"):
                n = dl.count_scalar(KP, KD, Om, s_arc, Gi, Ga, Hi, Ha, mode=mode)
                nl = dl.count_scalar(kp_line, np.full_like(kp_line, 20e3), Om, s_arc, Gi, Ga, Hi, Ha, mode=mode)
                lo, hi = dl.stable_interval(nl, kp_line)
                ch = int(np.sum((n == 0) != (n0 == 0)))
                print(f"   {key:14s}   {mode:9s}    {np.mean(n == 0):.3f}          {lo / 1e3:5.1f}-{hi / 1e3:5.1f}"
                      f"                 {ch:4d} of {n.size}")
                rows.append(dict(p_Pa=p, air=key, treatment=mode, stable_share=float(np.mean(n == 0)),
                                 share_no_air=float(np.mean(n0 == 0)), Kp_lo_kV=lo / 1e3, Kp_hi_kV=hi / 1e3,
                                 points_changed=ch))
        # size of the crown motion: w / u = -G (M s^2 - H) for the magnet load of the manuscript
        Hi, _, _ = air_tables("M4", p)
        for f in (5.0, 8.86, 14.0):
            j = int(np.argmin(np.abs(Om - 2 * np.pi * f)))
            r = -Gi[j] * (dl.MV * (1j * Om[j]) ** 2 - Hi[j])
            print(f"   crown motion over vehicle motion at {f:5.2f} Hz: |w / u| = {abs(r):.2f} "
                  f"(phase {np.degrees(np.angle(r)):+.0f} deg)")
    with open(os.path.join(OUT, "air_relative.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written", os.path.join(OUT, "air_relative.csv"))


def cmd_spread():
    """The shell map with air once more, with the load spread over 20 m (mean-gap receptance)."""
    Om, s_arc, _ = dl.contour()
    n_i = len(Om)
    kp, kd = np.arange(0, 110.001e3, 1e3), np.arange(0, 60.001e3, 1e3)
    KP, KD = np.meshgrid(kp, kd)
    kp_line = np.arange(0.0, 200.001e3, 100.0)
    print("shell guideway, 300 m/s, 1 atm in the tube: point load against load spread over 20 m (mean gap)")
    k = dl.shell_kernels(np.r_[1j * Om, s_arc], 300.0, p=0.0, lengths=(20.0,))
    for name, G in (("point", k["point"]), ("spread 20 m", k["mean"][20.0])):
        Gi, Ga = G[:n_i], G[n_i:]
        n0 = dl.count_scalar(KP, KD, Om, s_arc, Gi, Ga)
        lo0, hi0 = dl.stable_interval(dl.count_scalar(kp_line, np.full_like(kp_line, 20e3), Om, s_arc, Gi, Ga), kp_line)
        print(f"   {name:12s} no air: share {np.mean(n0 == 0):.3f}, Kp at Kd = 20: {lo0 / 1e3:.1f}-{hi0 / 1e3:.1f}")
        for key in ("M4", "ext"):
            Hi, Ha, _ = air_tables(key, PATM)
            for mode in ("base", "relative", "reaction"):
                n = dl.count_scalar(KP, KD, Om, s_arc, Gi, Ga, Hi, Ha, mode=mode)
                nl = dl.count_scalar(kp_line, np.full_like(kp_line, 20e3), Om, s_arc, Gi, Ga, Hi, Ha, mode=mode)
                lo, hi = dl.stable_interval(nl, kp_line)
                print(f"   {name:12s} {key:4s} {mode:9s}: share {np.mean(n == 0):.3f}, Kp at Kd = 20: "
                      f"{lo / 1e3:.1f}-{hi / 1e3:.1f}")


def cmd_mass():
    Om, s_arc, _ = dl.contour()
    zi, za = np.zeros_like(Om, complex), np.zeros_like(s_arc, complex)
    masses = (5000.0, 7650.0, 10000.0, 15000.0, 20000.0, 30000.0)
    kds = (10e3, 20e3, 30e3, 40e3)
    kp_line = np.arange(0.0, 300.001e3, 20.0)
    rows = []
    print(f"rigid guideway, 300 m/s; Kp grid of 0.02 kV/m; device {dl.DEV}")
    for p in (PATM, 1.0e4):
        for key in ("M4", "ext"):
            Hi, Ha, (om, K, C) = air_tables(key, p)
            print(f"\ntube pressure {p:g} Pa, derivatives '{key}': widening of the stable Kp range (%), exact and "
                  f"[closed form]; flutter frequency without air (Hz)")
            print("   M (kg)    " + "".join(f"Kd = {k / 1e3:2.0f} kV s/m          " for k in kds))
            for M in masses:
                kap, kD, a = dl.vehicle(M)
                line = f"   {M:6.0f}   "
                for Kd in kds:
                    kdv = np.full_like(kp_line, Kd)
                    lo0, hi0 = dl.stable_interval(dl.count_scalar(kp_line, kdv, Om, s_arc, zi, za, M=M), kp_line)
                    lo, hi = dl.stable_interval(dl.count_scalar(kp_line, kdv, Om, s_arc, zi, za, Hi, Ha, M=M), kp_line)
                    wid = ((hi - lo) / (hi0 - lo0) - 1) * 100
                    wc = np.sqrt(kap * Kd / M)                       # flutter frequency without air
                    Kc, Cc = np.interp(wc, om, K) * p, np.interp(wc, om, C) * p
                    est = ((1 + Cc / (a * M)) * (1 + (a * Cc + Kc) / (kap * Kd)) - 1) * 100
                    line += f"{wid:6.2f} [{est:6.2f}] {wc / (2 * np.pi):5.2f}   "
                    rows.append(dict(p_Pa=p, derivatives=key, M_kg=M, Kd_kVs=Kd / 1e3, Kp_lo0_kV=lo0 / 1e3,
                                     Kp_hi0_kV=hi0 / 1e3, Kp_lo_kV=lo / 1e3, Kp_hi_kV=hi / 1e3, widening_pct=wid,
                                     closed_form_pct=est, flutter_Hz=wc / (2 * np.pi),
                                     Ca_over_aM=Cc / (a * M), aCa_plus_K_over_kapKd=(a * Cc + Kc) / (kap * Kd)))
                print(line)
    with open(os.path.join(OUT, "mass_scan.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written", os.path.join(OUT, "mass_scan.csv"))


if __name__ == "__main__":
    {"relative": cmd_relative, "mass": cmd_mass, "spread": cmd_spread}[sys.argv[1] if len(sys.argv) > 1 else "relative"]()
