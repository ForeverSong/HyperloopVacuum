"""Limiter check: the static pair and the long forced-heave pair with vanLeer (cases vl_*, see
make_limiter_cases.py) against the same runs with Minmod (cases euler_*), level by level.

  python code/gpu/limiter_levels.py            every level whose vl_* runs are finished
  python code/gpu/limiter_levels.py tail       share of the static stiffness that arises on the pod faces
                                               inside the box where Minmod is kept (Minmod runs)

Prints K/p, lift and drag of the static pairs, K(f)/p and C(f)/p of the forced-heave pairs with the ratio
vanLeer / Minmod, the order and the extrapolated damping of each limiter where three levels are there, and
the widening of the stable gain range at 1 atm with the calibration of the manuscript (stability_levels.py).
Writes results_raw/gpu/limiter_levels.csv.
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

GPU = os.path.join(ROOT, "results_raw", "gpu")
LEVELS = ("coarse", "medium", "h05", "h035")
SETS = (("Minmod", "euler"), ("vanLeer", "vl"))


def done(level, case):
    return os.path.exists(os.path.join(GPU, level, case, "run.json"))


def dyn(level, pre):
    osc, refc = pre + "_osc_long", pre + "_ref_long"
    md = json.load(open(os.path.join(HERE, "ref", level, osc, "case.json")))
    to, Fo = cdyn.gpu_forces(level, osc)
    tr, Fr = cdyn.gpu_forces(level, refc)
    K, C = cdyn.derivatives(md["motion"], md["p"], to, Fo, tr, Fr, sl.fit_window(md["motion"], min(to[-1], tr[-1]), "late"))
    return np.array(md["motion"]["freqs"]), K, C, md["mesh"]["h0"]


def tail_share(levels=("coarse", "medium")):
    """Static stiffness from the pod faces inside the Minmod box, Minmod runs, mean of the stored times in t_avg."""
    import surface_levels as su
    from make_limiter_cases import ZONE
    xa, xb, ya, yb, za, zb = ZONE[0]
    for level in levels:
        md = json.load(open(os.path.join(HERE, "ref", level, "euler_zp5", "case.json")))
        Cp, Sp, cells = su.pod_faces(level, "points_zp5")
        Cm, Sm, _ = su.pod_faces(level, "points_zm5")
        inside = (Cp[:, 0] > xa) & (Cp[:, 0] < xb) & (Cp[:, 1] > ya) & (Cp[:, 1] < yb) & (Cp[:, 2] > za) & (Cp[:, 2] < zb)
        t0, t1 = md["t_avg"]
        ts = [t for t in su.stored_times(level, "euler_zp5") if t0 - 1e-9 <= float(t) <= t1 + 1e-9]
        kin, ktot = [], []
        for t in ts:
            pp = np.load(os.path.join(GPU, level, "euler_zp5", f"p_{t}.npy"), mmap_mode="r")[cells] / md["p"]
            pm = np.load(os.path.join(GPU, level, "euler_zm5", f"p_{t}.npy"), mmap_mode="r")[cells] / md["p"]
            kf = -2.0 * (pp * Sp[:, 2] - pm * Sm[:, 2]) / (2 * su.DZ)
            kin.append(kf[inside].sum())
            ktot.append(kf.sum())
        print(f"{level}: {int(inside.sum())} of {inside.size} pod faces inside the box; K/p from them {np.mean(kin):+.4f} m "
              f"of {np.mean(ktot):+.4f} m ({100 * np.mean(kin) / np.mean(ktot):.1f} %), times {', '.join(ts)} s")


def main():
    rows = []
    lv_s = [l for l in LEVELS if done(l, "vl_zp5") and done(l, "vl_zm5")]
    S = {}
    if lv_s:
        print("static pair (window of case.json)")
        print(f"{'level':8s} {'limiter':8s} {'K/p (m)':>9s} {'F0/p':>8s} {'drag/p':>8s} {'p21':>7s} {'shock':>7s} {'steps':>8s}")
        for l in lv_s:
            for name, pre in SETS:
                s = sl.static_level(l, cases=(pre + "_zp5", pre + "_zm5"))
                S[l, name] = s
                print(f"{l:8s} {name:8s} {s['K']:9.4f} {s['F0']:8.4f} {s['drag']:8.4f} {s.get('p21', np.nan):7.4f} "
                      f"{s.get('shock', np.nan):7.2f} {s['steps']:8d}")
            a, b = S[l, "Minmod"], S[l, "vanLeer"]
            print(f"{'':8s} {'ratio':8s} {b['K'] / a['K']:9.4f} {b['F0'] / a['F0']:8.4f} {b['drag'] / a['drag']:8.4f}")
    lv_d = [l for l in LEVELS if done(l, "vl_osc_long") and done(l, "vl_ref_long")]
    D = {}
    for l in lv_d:
        for name, pre in SETS:
            D[l, name] = dyn(l, pre)
        f = D[l, "Minmod"][0]
        print(f"\n{l}: forced heave, fit as the Minmod runs")
        print(f"{'f (Hz)':>7s} {'K/p Minmod':>11s} {'vanLeer':>9s} {'ratio':>7s}   {'C/p Minmod':>11s} {'vanLeer':>9s} {'ratio':>7s}")
        for i, fi in enumerate(f):
            Km, Cm, Kv, Cv = D[l, "Minmod"][1][i], D[l, "Minmod"][2][i], D[l, "vanLeer"][1][i], D[l, "vanLeer"][2][i]
            print(f"{fi:7.1f} {Km:11.4f} {Kv:9.4f} {Kv / Km:7.3f}   {Cm:11.5f} {Cv:9.5f} {Cv / Cm:7.3f}")
            rows.append([l, fi, Km, Kv, Cm, Cv])
    if len(lv_d) >= 3:
        h = [D[l, "Minmod"][3] for l in lv_d]
        f = D[lv_d[0], "Minmod"][0]
        print(f"\ndamping C/p extrapolated to zero cell size from {', '.join(lv_d[-3:])}: order and value, each limiter")
        for i, fi in enumerate(f):
            out = []
            for name, _ in SETS:
                p, ex = sl.richardson(h, [D[l, name][2][i] for l in lv_d])
                out.append(f"{name} {p:5.2f} {ex:8.5f}")
            print(f"{fi:7.1f}   " + "   ".join(out))
    # widening of the stable range at 1 atm, calibration of the manuscript
    both = [l for l in lv_d if l in lv_s]
    if both:
        sys.path.insert(0, os.path.join(ROOT, "manuscript", "figure_code"))
        import make_figs as mf
        from stability_levels import K0ROM
        T3, _ = mf.res3d()
        KROM, CROM = T3["coarse"]["KROM"], T3["coarse"]["CROM"]
        tab, _ = mf.calibrated_tables()
        lo0, hi0 = mf.stable_range()
        print(f"\nstable Kp range at 1 atm (kV/m) and widening against no air ({lo0 / 1e3:.1f}-{hi0 / 1e3:.1f})")
        for l in both:
            for name, _ in SETS:
                _, K, C, _ = D[l, name]
                dK = np.r_[S[l, name]["K"] - K0ROM, K - KROM]
                rC = C / CROM
                Hi, Ha = mf.H_tables(*mf.tables_at(tab, mf.PATM, (dK, np.r_[rC[0], rC])), mf.PATM)
                lo, hi = mf.stable_range(None, Hi, Ha)
                print(f"{l:8s} {name:8s} {lo / 1e3:.1f}-{hi / 1e3:.1f}   {100 * ((hi - lo) / (hi0 - lo0) - 1):+.1f} %   "
                      f"C/C_ROM {rC.min():.2f}-{rC.max():.2f}", flush=True)
    # single sine at the frequency of the vehicle mode (3.5 mm with vanLeer; 0.35 mm with Minmod, sine_levels.py)
    lv_1 = [l for l in LEVELS if done(l, "vl_sineb_long") and done(l, "vl_ref_long")]
    if lv_1:
        import sine_levels
        print("\nsingle sine at 8.86 Hz: K/p (m), C/p (m s); vanLeer 3.5 mm, fit from 0.45 s (and from 0.65, 0.85, 1.25 s) to the end")
        for l in lv_1:
            md = json.load(open(os.path.join(HERE, "ref", l, "vl_sineb_long", "case.json")))
            mot = md["motion"]
            to, Fo = cdyn.gpu_forces(l, "vl_sineb_long")
            tr, Fr = cdyn.gpu_forces(l, "vl_ref_long")
            t1 = min(to[-1], tr[-1])
            w = [cdyn.derivatives(mot, md["p"], to, Fo, tr, Fr, (a, t1)) for a in (0.45, 0.65, 0.85, 1.25)]
            halves = [cdyn.derivatives(mot, md["p"], to, Fo, tr, Fr, ab) for ab in ((0.45, 1.30), (1.30, t1))]
            mm = sine_levels.level(l)[1] if done(l, "sinea_osc") else (np.nan, np.nan)
            Kv, Cv = w[0][0][0], w[0][1][0]
            print(f"{l:8s} vanLeer {Kv:9.4f} {Cv:9.5f}   other starts C/p: " + ", ".join(f"{x[1][0]:.5f}" for x in w[1:])
                  + f"; halves: {halves[0][1][0]:.5f}, {halves[1][1][0]:.5f}   Minmod {mm[0]:9.4f} {mm[1]:9.5f}   ratio K {Kv / mm[0]:.3f}, C {Cv / mm[1]:.3f}")
            rows.append([l, mot["freqs"][0], mm[0], Kv, mm[1], Cv])
    if rows:
        with open(os.path.join(GPU, "limiter_levels.csv"), "w") as fh:
            fh.write("level,f_Hz,K_minmod,K_vanLeer,C_minmod,C_vanLeer\n")
            for r in rows:
                fh.write(r[0] + "," + ",".join(f"{v:.8g}" for v in r[1:]) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["tail"]:
        tail_share(sys.argv[2:] or ("coarse", "medium"))
    else:
        main()
