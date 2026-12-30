"""What the limiter check means for the stable gain range at 1 atm (calibration of the manuscript,
stability_levels.py), level by level:

  Minmod                     derivatives of the Minmod runs (the values of Table 6 of the manuscript)
  vanLeer at 8.86 Hz         static stiffness of the vanLeer pair; Minmod damping at all nine frequencies times
                             the ratio vanLeer / Minmod of the single sine at 8.86 Hz (the nine-sine fit with
                             vanLeer is too noisy below 10 Hz to be used directly, README "Limiter check")
  ... and 28, 40 Hz          the same, with the nine-sine vanLeer damping at 28 and 40 Hz, where it is 25-50 %
                             above Minmod on all three levels

  python code/gpu/limiter_stability.py [LEVEL ...]        (default coarse medium h05; about a minute per line)
Writes results_raw/gpu/limiter_stability.csv.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "manuscript", "figure_code"))
import summary_levels as sl                      # noqa: E402
import stability_levels as stl                   # noqa: E402
import make_figs as mf                           # noqa: E402
import limiter_levels as ll                      # noqa: E402
import sine_levels                               # noqa: E402
import compare_dynamic as cdyn                   # noqa: E402
import json                                      # noqa: E402


def sine_ratio(level):
    md = json.load(open(os.path.join(HERE, "ref", level, "vl_sineb_long", "case.json")))
    to, Fo = cdyn.gpu_forces(level, "vl_sineb_long")
    tr, Fr = cdyn.gpu_forces(level, "vl_ref_long")
    _, C = cdyn.derivatives(md["motion"], md["p"], to, Fo, tr, Fr, (0.45, min(to[-1], tr[-1])))
    return C[0] / sine_levels.level(level)[1][1]


def main(levels):
    T3, _ = mf.res3d()
    KROM, CROM = T3["coarse"]["KROM"], T3["coarse"]["CROM"]
    tab, _ = mf.calibrated_tables()
    lo0, hi0 = mf.stable_range()
    p = mf.PATM
    om, Kv, Cv = mf.tables_at(tab, p)
    rows = []
    print(f"stable Kp range at 1 atm (kV/m) and widening against no air ({lo0 / 1e3:.2f}-{hi0 / 1e3:.2f})")
    for l in levels:
        f, K, C, _ = sl.dynamic_level(l)
        K0m = sl.static_level(l)["K"]
        K0v = sl.static_level(l, cases=("vl_zp5", "vl_zm5"))["K"]
        r = sine_ratio(l)
        _, _, Cvl, _ = ll.dyn(l, "vl")
        Chi = r * C.copy()
        Chi[f >= 27.0] = Cvl[f >= 27.0]
        for name, K0, Cc in (("Minmod", K0m, C), ("vanLeer at 8.86 Hz", K0v, r * C), ("... and 28, 40 Hz", K0v, Chi)):
            dK = np.r_[K0 - stl.K0ROM, K - KROM]
            rC = np.r_[(Cc / CROM)[0], Cc / CROM]
            lo, hi = mf.stable_range(None, *mf.H_tables(om, Kv + dK, Cv * rC, p))
            w = 100 * ((hi - lo) / (hi0 - lo0) - 1)
            print(f"{l:8s} {name:20s} ratio {r:.3f}   {lo / 1e3:.2f}-{hi / 1e3:.2f}   {w:+.2f} %", flush=True)
            rows.append((l, name, r, lo / 1e3, hi / 1e3, w))
    with open(os.path.join(ROOT, "results_raw", "gpu", "limiter_stability.csv"), "w") as fh:
        fh.write("level,set,C_ratio_8p86Hz,Kp_lo_kV_m,Kp_hi_kV_m,widening_pct\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]:.5f},{r[3]:.4f},{r[4]:.4f},{r[5]:.3f}\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["coarse", "medium", "h05"])
