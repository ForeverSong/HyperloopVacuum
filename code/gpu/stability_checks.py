"""Robustness checks of Section 5.2 of the manuscript with the 3D derivatives of one GPU level.

  python code/gpu/stability_checks.py [level]          (default coarse; HL_FIT=paper for the old fit)

Widening of the stable Kp range at 1 atm (rigid guideway, Kd = 20 kV s/m), calibration as in
stability_levels.py, with
  - the full calibration (stiffness shifted, damping scaled),
  - only the stiffness calibrated (damping of the ROM),
  - the friction contribution of the ROM damping removed (inviscid ROM damping in place of the viscous
    one at 1 atm, times the 3D / inviscid ROM ratio, i.e. the 3D damping itself),
  - the damping changed by -10 % and +10 %.
With HL_FIT=paper and the coarse level these are the numbers of the manuscript of 19 Dec 2026:
34.4 %, 45.7 % (fine mesh), 33.3 %, 30.9-37.8 %.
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


def main(level):
    T3, _ = mf.res3d()
    KROM, CROM = T3["coarse"]["KROM"], T3["coarse"]["CROM"]
    tab, _ = mf.calibrated_tables()
    f, K, C, _ = sl.dynamic_level(level)
    K0 = sl.static_level(level)["K"]
    lo0, hi0 = mf.stable_range()
    W0 = hi0 - lo0
    p = mf.PATM
    dK = np.r_[K0 - stl.K0ROM, K - KROM]
    rC = np.r_[(C / CROM)[0], C / CROM]
    om, Kv, Cv = mf.tables_at(tab, p)                       # viscous ROM at 1 atm
    Cinv = np.r_[CROM[0], CROM]

    def widen(Kp, Cp):
        lo, hi = mf.stable_range(None, *mf.H_tables(om, Kp, Cp, p))
        return 100 * ((hi - lo) / W0 - 1), lo / 1e3, hi / 1e3

    print(f"{level}, fit of the forced-heave runs: {sl.FIT}; stable range without air {lo0 / 1e3:.1f}-{hi0 / 1e3:.1f} kV/m")
    for name, Kp, Cp in (("ROM alone", Kv, Cv),
                         ("full calibration", Kv + dK, Cv * rC),
                         ("stiffness only", Kv + dK, Cv),
                         ("damping only", Kv, Cv * rC),
                         ("friction part of the ROM damping removed", Kv + dK, Cinv * rC),
                         ("damping -10 %", Kv + dK, 0.9 * Cv * rC),
                         ("damping +10 %", Kv + dK, 1.1 * Cv * rC)):
        w, lo, hi = widen(Kp, Cp)
        print(f"  {name:42s} {w:6.2f}%   {lo:.1f}-{hi:.1f} kV/m", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "coarse")
