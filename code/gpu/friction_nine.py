"""Heave derivatives at the nine frequencies with wall friction, against the Euler pair of the same mesh, and
what the ratios would do to the stable range of the control gain.

  python code/gpu/friction_nine.py [level] [stability_level]      (default: coarse h035)

Runs: lam9_ref_muNNN / lam9_osc_muNNN (make_friction_cases.py LEVEL nine SCALE ...: euler_ref_long and
euler_osc_long with the laminar terms and the viscosity times SCALE, to 2.15 s), fitted over 0.45-2.15 s as
the Euler pair. Printed: K/p and C/p of the Euler pair and of every friction size, their ratios frequency by
frequency, and the shear drag of the pod at rest. Then, for the level `stability_level` and the calibration of
the manuscript (stability_levels.py): the widening of the stable Kp range at 1 atm and at 10 kPa with the
damping of that level multiplied by the ratio of each frequency and its stiffness shifted by the difference
(first entry of the tables, the static one: the values of 2 Hz). The ROM tables used there already hold the
friction term of the ROM (about +3 % in damping at 1 atm, +5 % at 10 kPa), which is left in.
Writes results_raw/gpu/friction_nine_<level>.csv.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "manuscript", "figure_code"))
import compare_dynamic as cdyn                   # noqa: E402
import laminar_dyn as ld                         # noqa: E402

GPU = os.path.join(ROOT, "results_raw", "gpu")
T_FIT = (0.45, 2.15)


def pair(lv, cr, cs, t_fit=T_FIT):
    md = json.load(open(os.path.join(HERE, "ref", lv, cs, "case.json")))
    to, Fo, Vo = ld.forces(lv, cs)
    tr, Fr, Vr = ld.forces(lv, cr)
    te = min(to[-1], tr[-1], t_fit[1])
    K, C = cdyn.derivatives(md["motion"], md["p"], to, Fo[:, 2] + Vo[:, 2], tr, Fr[:, 2] + Vr[:, 2], (t_fit[0], te))
    return np.array(md["motion"]["freqs"]), np.array(K), np.array(C), md


def runs(lv):
    out = []
    ref = os.path.join(HERE, "ref", lv)
    for d in sorted(os.listdir(ref)):
        if d.startswith("lam9_osc_mu") and ld.have(lv, d) and ld.have(lv, d.replace("lam9_osc", "lam9_ref")):
            md = json.load(open(os.path.join(ref, d, "case.json")))
            out.append((float(md["mu_scale"]), d.replace("lam9_osc", "lam9_ref"), d))
    return sorted(out)


def widening(level, rC, dK):
    """Widening (%) of the stable Kp range at 1 atm and 10 kPa: calibration of the manuscript for `level`, damping
    times rC and stiffness plus dK at the nine frequencies."""
    import summary_levels as sl
    import stability_levels as stl
    import make_figs as mf
    T3, _ = mf.res3d()
    KROM, CROM = T3["coarse"]["KROM"], T3["coarse"]["CROM"]
    tab, _ = mf.calibrated_tables()
    f, K, C, _ = sl.dynamic_level(level)
    K0 = sl.static_level(level)["K"]
    lo0, hi0 = mf.stable_range()
    W0 = hi0 - lo0
    dK0 = np.r_[K0 - stl.K0ROM, K - KROM] + np.r_[dK[0], dK]
    r0 = np.r_[(C / CROM)[0], C / CROM] * np.r_[rC[0], rC]
    out = []
    for p in (mf.PATM, 1e4):
        om, Kv, Cv = mf.tables_at(tab, p)
        lo, hi = mf.stable_range(None, *mf.H_tables(om, Kv + dK0, Cv * r0, p))
        out.append((p, 100 * ((hi - lo) / W0 - 1), lo / 1e3, hi / 1e3))
    return out


def main(lv="coarse", stab="h035"):
    f, Ke, Ce, _ = pair(lv, "euler_ref_long", "euler_osc_long")
    print(f"{lv}: nine sines, fit {T_FIT[0]}-{T_FIT[1]} s, whole pod per unit tube pressure")
    print("  f (Hz)         " + " ".join(f"{v:8.1f}" for v in f))
    print("  Euler   K/p    " + " ".join(f"{v:8.3f}" for v in Ke))
    print("          C/p    " + " ".join(f"{v:8.5f}" for v in Ce))
    rows = [(0.0, 0.0, Ke, Ce)]
    for sc, cr, cs in runs(lv):
        _, K, C, md = pair(lv, cr, cs)
        sh = ld.rest(lv, cr, 0.45, 2.15, md["p"])["dragv"]
        rows.append((sc, sh, K, C))
        print(f"  viscosity x {sc:g}, shear drag / p {sh:.4f}")
        print("          K/p    " + " ".join(f"{v:8.3f}" for v in K))
        print("          C/p    " + " ".join(f"{v:8.5f}" for v in C))
        print("          K ratio" + " ".join(f"{v:8.3f}" for v in K / Ke))
        print("          C ratio" + " ".join(f"{v:8.3f}" for v in C / Ce))
        for a, b in ((0.45, 1.30), (1.30, 2.15)):
            _, K2, C2, _ = pair(lv, cr, cs, (a, b))
            _, Ke2, Ce2, _ = pair(lv, "euler_ref_long", "euler_osc_long", (a, b))
            print(f"          C ratio, fit {a:.2f}-{b:.2f} s: " + " ".join(f"{v:6.3f}" for v in C2 / Ce2))
    with open(os.path.join(GPU, f"friction_nine_{lv}.csv"), "w") as fh:
        fh.write("mu_scale,shear_drag_over_p_m2," + ",".join(f"K_{v:g}Hz" for v in f) + "," + ",".join(f"C_{v:g}Hz" for v in f) + "\n")
        for sc, sh, K, C in rows:
            fh.write(f"{sc:g},{sh:.6g}," + ",".join(f"{v:.8g}" for v in K) + "," + ",".join(f"{v:.8g}" for v in C) + "\n")
    print(f"\nstable Kp range with the calibration of the manuscript for {stab}, damping times the ratio of each frequency:")
    for sc, sh, K, C in rows:
        for p, w, lo, hi in widening(stab, C / Ce, K - Ke):
            print(f"  viscosity x {sc:<5g} p = {p:8.0f} Pa: {w:6.2f} %   {lo:.1f}-{hi:.1f} kV/m", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
