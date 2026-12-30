"""Stable Kp range when the magnet is re-trimmed for the static lift of the air.

The stability analysis of the manuscript linearises the magnet about the force M g. The base flow
also lifts the pod towards the rail, F0 = (F0/p) p (0.41 m^2 in 3D, 0.49 m^2 in the ROM), which is 41 to
50 kN at 1 atm against a weight of 75 kN. The magnet then carries F_s = M g - F0, and with the gap
held at its nominal value by the controller
    kappa = sqrt(F_s / C),   k_Delta = 2 F_s / Delta,   a = R_c Delta / (2 C) unchanged,
because F = C (I / delta)^2 gives k_i = 2 sqrt(C F_s) / Delta, L = 2 C / Delta, kappa = k_i / L and
k_Delta = k_i^2 / L = 2 F_s / Delta.

Without the dynamic air force the stable range on a rigid guideway is
    R_c sqrt(F_s / C) < Kp < R_c sqrt(F_s / C) + a Kd,
so the trim moves the range and leaves its width a Kd. This script gives the range with the air
derivatives (ROM, and ROM calibrated with the 3D derivatives of each GPU level, as stability_levels.py)
with and without the trim, at Kd = 20 kV s/m.

  python code/gpu/trim_check.py          writes results_raw/gpu/trim_check.csv

Static lift: ROM (viscous) at 100 Pa, 10 kPa and 1 atm from results_raw/sweep/b05_static.pkl,
interpolated in log p; for a 3D calibration it is scaled by F0(3D) / F0(inviscid ROM), as the damping is.
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "manuscript", "figure_code"))
import summary_levels as sl                      # noqa: E402
import stability_levels as stl                   # noqa: E402
import make_figs as mf                           # noqa: E402
import hyperloop_tube_ems.ems_coupling as ec     # noqa: E402
import hyperloop_tube_ems.run_batches as rb      # noqa: E402

KD = 20e3
PP = (1e3, 1e4, 10 ** 4.5, 10 ** 4.75, mf.PATM)
KAP0, KD0, A0 = ec.kap, ec.kD, ec.a_c
W = ec.M * ec.g


def rom_lift():
    """F0/p of the viscous and of the inviscid ROM (mean of the +/-5 mm runs over 0.6-0.8 s)."""
    out = {}
    for sfx in ("", "_inviscid"):
        S = pickle.load(open(os.path.join(ROOT, "results_raw", "sweep", f"b05{sfx}_static.pkl"), "rb"))
        m = (S["t"] > 0.6) & (S["t"] <= 0.8)
        p = S["p_inf"][::2]
        out[sfx] = (p, np.array([0.5 * (S["Fz"][m, 2 * i].mean() + S["Fz"][m, 2 * i + 1].mean()) / p[i] for i in range(len(p))]))
    return out


def stable(Hi, Ha, Fs, fixed_current=False):
    """Stable Kp range with the magnet linearised about the static force Fs.
    Default: the current is re-trimmed and the gap stays at Delta. fixed_current: the current stays
    at its vacuum value and the gap opens to Delta sqrt(M g / Fs); then kappa is the same,
    k_Delta = 2 Fs / gap is smaller and a = R_c gap / (2 C) is larger (the change of the pod position
    by a few mm is not fed back into the air derivatives)."""
    gap = ec.Dss * np.sqrt(W / Fs) if fixed_current else ec.Dss
    ec.kap, ec.kD, ec.a_c = np.sqrt(Fs / ec.Cem), 2 * Fs / gap, ec.Rc * gap / (2 * ec.Cem)
    try:
        return mf.stable_range(None, Hi, Ha, Kd=KD)
    finally:
        ec.kap, ec.kD, ec.a_c = KAP0, KD0, A0


def main():
    L = rom_lift()
    pv, Fv = L[""]
    F_inv = float(L["_inviscid"][1][0])
    lift_rom = lambda p: float(np.interp(np.log10(p), np.log10(pv), Fv))
    T3, _ = mf.res3d()
    KROM, CROM = T3["coarse"]["KROM"], T3["coarse"]["CROM"]
    tab, _ = mf.calibrated_tables()
    lo0, hi0 = mf.stable_range()
    W0 = hi0 - lo0
    print(f"weight {W / 1e3:.2f} kN; without air: {lo0 / 1e3:.1f}-{hi0 / 1e3:.1f} kV/m (formula {ec.Rc * KAP0 / 1e3:.2f}-{(ec.Rc * KAP0 + ec.a_c * KD) / 1e3:.2f})")
    print(f"static lift F0/p: viscous ROM {dict(zip(pv.tolist(), np.round(Fv, 4).tolist()))}, inviscid ROM {F_inv:.4f} m^2")
    cases = [("ROM", None, 1.0)]
    for lvl in sl.LEVELS:
        if sl.have_dyn(lvl) and sl.have(lvl, "euler_zp5") and sl.have(lvl, "euler_zm5"):
            s = sl.static_level(lvl)
            f, K, C, _ = sl.dynamic_level(lvl)
            rC = C / CROM
            cases.append((lvl, (np.r_[s["K"] - stl.K0ROM, K - KROM], np.r_[rC[0], rC]), s["F0"] / F_inv))
    rows = []
    for name, corr, rF in cases:
        print(f"\n{name}" + ("" if corr is None else f" (3D lift / inviscid ROM lift = {rF:.3f})"))
        print(f"  {'p (Pa)':>9s} {'lift (kN)':>10s} {'lift/weight':>11s} | {'no trim: range (kV/m)':>22s} {'width':>8s} | {'trimmed: range (kV/m)':>22s} {'width':>8s} {'no dynamic air force':>22s}  vacuum range inside")
        for p in PP:
            F0 = lift_rom(p) * rF * p
            Fs = W - F0
            Hi, Ha = mf.H_tables(*mf.tables_at(tab, p, corr), p)
            lo, hi = stable(Hi, Ha, W)
            lt, ht = stable(Hi, Ha, Fs)
            ln, hn = stable(None, None, Fs)
            inside = (lt <= lo0 + 1e-6) and (ht >= hi0 - 1e-6)
            print(f"  {p:9.0f} {F0 / 1e3:10.2f} {F0 / W:11.1%} | {lo / 1e3:10.1f}-{hi / 1e3:<10.1f} {100 * ((hi - lo) / W0 - 1):+7.2f}% | "
                  f"{lt / 1e3:10.1f}-{ht / 1e3:<10.1f} {100 * ((ht - lt) / W0 - 1):+7.2f}% {ln / 1e3:11.1f}-{hn / 1e3:<10.1f}  {'yes' if inside else 'NO'}", flush=True)
            rows.append((name, p, F0, F0 / W, lo / 1e3, hi / 1e3, 100 * ((hi - lo) / W0 - 1), lt / 1e3, ht / 1e3,
                         100 * ((ht - lt) / W0 - 1), ln / 1e3, hn / 1e3, int(inside)))
        # 1 atm with the current left at its vacuum value (the gap opens instead)
        lf, hf = stable(Hi, Ha, Fs, fixed_current=True)
        l2, h2 = stable(None, None, Fs, fixed_current=True)
        print(f"  1 atm, current not re-trimmed (gap {1e3 * ec.Dss * np.sqrt(W / Fs):.1f} mm): {lf / 1e3:.1f}-{hf / 1e3:.1f} kV/m with the air, "
              f"{l2 / 1e3:.1f}-{h2 / 1e3:.1f} kV/m without the dynamic air force", flush=True)
    with open(os.path.join(ROOT, "results_raw", "gpu", "trim_check.csv"), "w") as fh:
        fh.write("derivatives,p_Pa,lift_N,lift_over_weight,Kp_lo_kV_m,Kp_hi_kV_m,widening_pct,Kp_lo_trim_kV_m,Kp_hi_trim_kV_m,"
                 "widening_trim_pct,Kp_lo_trim_no_dynamic_air_kV_m,Kp_hi_trim_no_dynamic_air_kV_m,vacuum_range_inside\n")
        for r in rows:
            fh.write(r[0] + "," + ",".join(f"{v:.6g}" for v in r[1:]) + "\n")


if __name__ == "__main__":
    main()
