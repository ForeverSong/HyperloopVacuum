"""Mesh-convergence summary of the GPU runs: static pair and forced-heave pair of every level present.

  python code/gpu/summary_levels.py            (levels coarse, medium, h05, h035 if their results exist)

Static: K/p, mean lift, drag, pressure ratio ahead of the nose, shock speed (window of case.json).
Dynamic: K/p and C/p at the nine forcing frequencies. For three or more levels the observed order of
convergence p and the Richardson-extrapolated value are given for the three finest levels
(constant refinement ratio assumed where the ratios differ by less than 5 %; otherwise the order is
found by iteration).  Writes results_raw/gpu/levels_static.csv and levels_dynamic.csv.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import compare_dynamic as cdyn                   # noqa: E402
import compare_openfoam as cst                   # noqa: E402

LEVELS = ("coarse", "medium", "h05", "h035")
FAC = 2.0


def have(level, case):
    return os.path.exists(os.path.join(ROOT, "results_raw", "gpu", level, case, "forces.npz"))


def static_level(level, cases=("euler_zp5", "euler_zm5"), t_avg=None):
    """t_avg: averaging window (default: the one of case.json)."""
    r = {}
    for case in cases:
        md = json.load(open(os.path.join(HERE, "ref", level, case, "case.json")))
        g = np.load(os.path.join(ROOT, "results_raw", "gpu", level, case, "forces.npz"))
        t, F = g["t"], FAC * g["F"]
        t0, t1 = t_avg or md["t_avg"]
        d = dict(Fz=cst.window(t, F[:, 2], t0, t1), Fx=cst.window(t, F[:, 0], t0, t1)[0], md=md)
        pf = os.path.join(ROOT, "results_raw", "gpu", level, case, "probes.npz")
        if os.path.exists(pf):
            q = np.load(pf)
            d["shock"] = cst.shock_speed(md, q["locs"], q["t"], q["p"])
            front = np.abs(q["locs"][:, 0] + 1.0) < 1e-6
            d["p21"] = q["p"][q["t"] >= t0][:, front].mean() / md["p"]
        r[case] = d
    p = md["p"]
    cp, cm = cases
    dz = r[cp]["md"]["zs"] - r[cm]["md"]["zs"]
    (Fp, dp), (Fm, dm) = r[cp]["Fz"], r[cm]["Fz"]
    out = dict(h0=md["mesh"]["h0"], K=-(Fp - Fm) / dz / p, F0=0.5 * (Fp + Fm) / p,
               drag=0.5 * (r[cp]["Fx"] + r[cm]["Fx"]) / p,
               drift=abs((dp - dm) / dz) / abs((Fp - Fm) / dz), V=md["V"], T=md["T"])
    for k in ("p21", "shock"):
        if k in r[cp]:
            out[k] = 0.5 * (r[cp][k] + r[cm][k])
    info = json.load(open(os.path.join(ROOT, "results_raw", "gpu", level, cp, "run.json")))
    out["cells"], out["steps"] = info["cells"], info["steps"]
    return out


# Fit of the forced-heave runs.
#   "late"  (default): the long pair (euler_osc_long, euler_ref_long, see make_long_cases.py), fitted from
#           T_SKIP after the end of the ramp, as the ROM runs are (ramp to 0.5 s, fit from 0.6 s);
#   "paper": the 1.4 s pair fitted over the 1 s that starts at the end of the ramp (0.35-1.35 s), as in the
#           manuscript until 2026-12-22 and in the comparison with OpenFOAM. The response to the start of
#           the motion is still in that window and lowers C by 35 % at 2 Hz and 7-11 % at 7-10 Hz.
# HL_FIT=paper selects the old fit.
FIT = os.environ.get("HL_FIT", "late")
T_SKIP = 0.10


def dyn_suffix(fit=None):
    return "_long" if (fit or FIT) == "late" else ""


def have_dyn(level, fit=None):
    s = dyn_suffix(fit)
    return all(os.path.exists(os.path.join(ROOT, "results_raw", "gpu", level, c + s, "run.json")) for c in ("euler_osc", "euler_ref"))


def fit_window(mot, t_last, fit=None):
    start = mot["t0"] + mot["ramp"]
    return (start, start + 1.0) if (fit or FIT) == "paper" else (start + T_SKIP, t_last)


def dynamic_level(level, fit=None, t_fit=None):
    s = dyn_suffix(fit)
    md = json.load(open(os.path.join(HERE, "ref", level, "euler_osc" + s, "case.json")))
    to, Fo = cdyn.gpu_forces(level, "euler_osc" + s)
    tr, Fr = cdyn.gpu_forces(level, "euler_ref" + s)
    if t_fit is None and os.environ.get("HL_TFIT"):          # window study: HL_TFIT=0.40,1.40
        t_fit = tuple(float(v) for v in os.environ["HL_TFIT"].split(","))
    if t_fit is None:
        t_fit = fit_window(md["motion"], min(to[-1], tr[-1]), fit)
    K, C = cdyn.derivatives(md["motion"], md["p"], to, Fo, tr, Fr, t_fit)
    return np.array(md["motion"]["freqs"]), K, C, md["mesh"]["h0"]


def richardson(h, f):
    """Observed order and extrapolated value from the three finest levels (h decreasing: h[-3] > h[-2] > h[-1])."""
    h1, h2, h3 = h[-1], h[-2], h[-3]                 # fine, medium, coarse
    f1, f2, f3 = f[-1], f[-2], f[-3]
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 / e21 <= 0:
        return np.nan, np.nan                        # not monotone
    r21, r32 = h2 / h1, h3 / h2
    p = np.log(abs(e32 / e21)) / np.log(r21)
    for _ in range(100):                             # Celik et al. (2008) fixed point for unequal ratios
        q = np.log((r21 ** p - 1.0) / (r32 ** p - 1.0))
        p_new = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
        if abs(p_new - p) < 1e-10:
            break
        p = p_new
    return p, f1 + (f1 - f2) / (r21 ** p - 1.0)


def main():
    lv = [l for l in LEVELS if have(l, "euler_zp5") and have(l, "euler_zm5")]
    if lv:
        S = [static_level(l) for l in lv]
        print("static pair")
        print(f"{'level':8s} {'h0 (m)':>7s} {'cells':>9s} {'steps':>7s} {'K/p (m)':>9s} {'F0/p':>8s} {'drag/p':>8s} {'p21':>7s} {'shock':>7s} {'drift':>8s}")
        for l, s in zip(lv, S):
            print(f"{l:8s} {s['h0']:7.3f} {s['cells']:9d} {s['steps']:7d} {s['K']:9.4f} {s['F0']:8.4f} {s['drag']:8.4f} "
                  f"{s.get('p21', np.nan):7.4f} {s.get('shock', np.nan):7.2f} {s['drift']:8.1e}")
        if len(lv) >= 3:
            h = [s["h0"] for s in S]
            for key in ("K", "F0", "drag"):
                p, ext = richardson(h, [s[key] for s in S])
                print(f"   {key}: observed order {p:.2f}, extrapolated {ext:.4f} (three finest levels)")
        with open(os.path.join(ROOT, "results_raw", "gpu", "levels_static.csv"), "w") as fh:
            keys = ("h0", "cells", "steps", "K", "F0", "drag", "p21", "shock", "drift")
            fh.write("level," + ",".join(keys) + "\n")
            for l, s in zip(lv, S):
                fh.write(l + "," + ",".join(f"{s.get(k, float('nan')):.8g}" for k in keys) + "\n")
    lv = [l for l in LEVELS if have_dyn(l)]
    if lv:
        D = [dynamic_level(l) for l in lv]
        f = D[0][0]
        md = json.load(open(os.path.join(HERE, "ref", lv[0], "euler_osc" + dyn_suffix(), "case.json")))
        tw = fit_window(md["motion"], md["t_end"])
        print(f"\nforced heave ({'long' if dyn_suffix() else '1.4 s'} pair, fit over {tw[0]:.2f}-{tw[1]:.2f} s): K/p (m)")
        print(f"{'f (Hz)':>7s} " + " ".join(f"{l:>10s}" for l in lv) + ("   order  extrap." if len(lv) >= 3 else ""))
        rows = []
        for i, fi in enumerate(f):
            vals = [d[1][i] for d in D]
            ex = richardson([d[3] for d in D], vals) if len(lv) >= 3 else (np.nan, np.nan)
            print(f"{fi:7.1f} " + " ".join(f"{v:10.4f}" for v in vals) + (f"   {ex[0]:5.2f} {ex[1]:9.4f}" if len(lv) >= 3 else ""))
            rows.append([fi] + vals + list(ex))
        print("forced heave: C/p (m s)")
        for i, fi in enumerate(f):
            vals = [d[2][i] for d in D]
            ex = richardson([d[3] for d in D], vals) if len(lv) >= 3 else (np.nan, np.nan)
            print(f"{fi:7.1f} " + " ".join(f"{v:10.5f}" for v in vals) + (f"   {ex[0]:5.2f} {ex[1]:9.5f}" if len(lv) >= 3 else ""))
            rows[i] += vals + list(ex)
        with open(os.path.join(ROOT, "results_raw", "gpu", "levels_dynamic.csv" if FIT == "late" else "levels_dynamic_paper_fit.csv"), "w") as fh:
            fh.write("f_Hz," + ",".join(f"K_{l}" for l in lv) + ",K_order,K_extrap," + ",".join(f"C_{l}" for l in lv) + ",C_order,C_extrap\n")
            for r in rows:
                fh.write(",".join(f"{v:.8g}" for v in r) + "\n")


if __name__ == "__main__":
    main()
