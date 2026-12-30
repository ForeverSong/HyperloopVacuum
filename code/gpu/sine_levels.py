"""Stiffness and damping at the frequency of the vehicle mode from single-frequency forced heave
(cases sinea_osc: 8.86 Hz, 0.35 mm; reference run euler_ref of the level), per mesh level, with the
observed order and the extrapolated value when three levels are present, against the value that the
nine-sine fit of the same level gives by interpolation (pchip between 7 and 10 Hz).

  python code/gpu/sine_levels.py [case]        (default sinea_osc; writes results_raw/gpu/levels_sine.csv)

The single-frequency fit does not depend on the window (coarse mesh: C/p = 0.04183-0.04202 for starts of
0.35 to 0.55 s), so it gives the damping at this frequency to about 0.5 %, against 2-3 % for the nine-sine
fit. The upper boundary of the stable gain range is set by the damping at this frequency.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import compare_dynamic as cdyn                   # noqa: E402
import summary_levels as sl                      # noqa: E402


def level(lv, case="sinea_osc", skip=0.10):
    md = json.load(open(os.path.join(HERE, "ref", lv, case, "case.json")))
    mot = md["motion"]
    to, Fo = cdyn.gpu_forces(lv, case)
    tr, Fr = cdyn.gpu_forces(lv, "euler_ref")
    out = {}
    for s in (skip, 0.0, 0.20):
        K, C = cdyn.derivatives(mot, md["p"], to, Fo, tr, Fr, (mot["t0"] + mot["ramp"] + s, min(to[-1], tr[-1])))
        out[s] = (K[0], C[0])
    return mot["freqs"][0], out[skip], out, md["mesh"]["h0"]


def main(case="sinea_osc"):
    from scipy.interpolate import PchipInterpolator
    lv = [l for l in sl.LEVELS if os.path.exists(os.path.join(ROOT, "results_raw", "gpu", l, case, "run.json"))]
    rows = []
    print(f"{case}: single-frequency fit from 0.1 s after the ramp to the end of the run")
    print(f"{'level':8s} {'h0 (m)':>7s} {'f (Hz)':>7s} {'K/p (m)':>9s} {'C/p (m s)':>10s}   C/p for other starts (0, +0.2 s)   nine-sine fit, interpolated: K/p, C/p")
    for l in lv:
        f, (K, C), allw, h0 = level(l, case)
        multi = (np.nan, np.nan)
        if sl.have_dyn(l):
            fm, Km, Cm, _ = sl.dynamic_level(l)
            multi = (float(PchipInterpolator(fm, Km)(f)), float(PchipInterpolator(fm, Cm)(f)))
        print(f"{l:8s} {h0:7.3f} {f:7.2f} {K:9.4f} {C:10.5f}   {allw[0.0][1]:.5f}, {allw[0.2][1]:.5f}"
              f"{'':15s}{multi[0]:9.4f} {multi[1]:.5f} ({100 * (multi[1] / C - 1):+.1f}%)")
        rows.append((l, h0, f, K, C, multi[0], multi[1]))
    if len(rows) >= 3:
        h = [r[1] for r in rows]
        for name, j in (("K/p", 3), ("C/p", 4)):
            p, ext = sl.richardson(h, [r[j] for r in rows])
            print(f"   {name}: observed order {p:.2f}, extrapolated {ext:.5f} (three finest levels), {100 * (ext / rows[-1][j] - 1):+.1f}% from the finest")
    if rows:
        with open(os.path.join(ROOT, "results_raw", "gpu", "levels_sine.csv"), "w") as fh:
            fh.write("level,h0_m,f_Hz,K_over_p_m,C_over_p_ms,K_over_p_multisine_m,C_over_p_multisine_ms\n")
            for r in rows:
                fh.write(r[0] + "," + ",".join(f"{v:.8g}" for v in r[1:]) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
