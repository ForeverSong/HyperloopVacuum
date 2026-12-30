"""Time-step check: stiffness and damping at 8.86 Hz with the Courant number of the production runs (0.2) and
with smaller ones on the same mesh (cases of make_courant_cases.py), against the sequence of meshes.

  python code/gpu/courant_check.py [LEVEL]        (default coarse; writes results_raw/gpu/courant_check.csv)

Every run is fitted as sine_levels.py fits the single sine: from 0.1 s after the ramp to the end of the run,
against the reference run with the same Courant number. If the mesh dependence of the damping were the error
of the first-order time step alone, halving the Courant number on the coarse mesh (h0 = 0.10 m) would give the
time step of a mesh with h0 = 0.05 m and move the damping to about the value of that mesh; if it were the
spatial discretisation alone, the damping would stay.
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


def have(level, case):
    return os.path.exists(os.path.join(GPU, level, case, "run.json"))


def fit(level, osc, ref, starts=(0.10, 0.0, 0.20)):
    md = json.load(open(os.path.join(HERE, "ref", level, osc, "case.json")))
    mot = md["motion"]
    to, Fo = cdyn.gpu_forces(level, osc)
    tr, Fr = cdyn.gpu_forces(level, ref)
    out = []
    for s in starts:
        K, C = cdyn.derivatives(mot, md["p"], to, Fo, tr, Fr, (mot["t0"] + mot["ramp"] + s, min(to[-1], tr[-1])))
        out.append((K[0], C[0]))
    m = (tr >= 0.8) & (tr <= min(to[-1], tr[-1]))
    steps = json.load(open(os.path.join(GPU, level, osc, "run.json")))["steps"]
    return dict(co=md["max_co"], K=out[0][0], C=out[0][1], C_other=[o[1] for o in out[1:]], steps=steps,
                t_end=float(to[-1]), lift=float(Fr[m].mean() / md["p"]), h0=md["mesh"]["h0"])


def main(level="coarse"):
    rows = []
    if have(level, "sinea_osc") and have(level, "euler_ref"):
        rows.append(("sinea_osc", fit(level, "sinea_osc", "euler_ref")))
    ref_dir = os.path.join(HERE, "ref", level)
    for d in sorted(os.listdir(ref_dir)):
        if d.startswith("co") and d.endswith("_sinea") and have(level, d) and have(level, d[:-6] + "_ref"):
            rows.append((d, fit(level, d, d[:-6] + "_ref")))
    rows.sort(key=lambda r: -r[1]["co"])
    print(f"{level}: single sine at 8.86 Hz, 0.35 mm, Minmod; fit from 0.1 s after the ramp to the end")
    print(f"{'case':14s} {'Co':>5s} {'steps':>8s} {'K/p (m)':>9s} {'C/p (m s)':>10s}   other starts (0, +0.2 s)   lift/p at rest (0.8 s to end)")
    for name, r in rows:
        print(f"{name:14s} {r['co']:5.2f} {r['steps']:8d} {r['K']:9.4f} {r['C']:10.5f}   {r['C_other'][0]:.5f}, {r['C_other'][1]:.5f}"
              f"{'':10s}{r['lift']:.5f}")
    base = next((r for n, r in rows if n == "sinea_osc"), None)
    seq = [(l, fit(l, "sinea_osc", "euler_ref")) for l in sl.LEVELS if have(l, "sinea_osc") and have(l, "euler_ref")]
    if seq:
        print("mesh sequence at Co 0.2: " + ", ".join(f"{l} (h0 {r['h0']:.3f}) {r['C']:.5f}" for l, r in seq))
    if base:
        for name, r in rows:
            if r is base:
                continue
            dC = r["C"] / base["C"] - 1
            print(f"{name}: C/p changes by {100 * dC:+.2f} % and K/p by {100 * (r['K'] / base['K'] - 1):+.2f} % against Co 0.2")
            # the mesh with the same time step: h0 * Co / 0.2, by interpolation in the mesh sequence (log h)
            if len(seq) >= 2:
                h = np.array([s[1]["h0"] for s in seq])[::-1]
                c = np.array([s[1]["C"] for s in seq])[::-1]
                h_eq = base["h0"] * r["co"] / 0.2
                if h.min() <= h_eq <= h.max():
                    c_eq = float(np.interp(np.log(h_eq), np.log(h), c))
                    share = (r["C"] - base["C"]) / (c_eq - base["C"])
                    print(f"   the mesh with this time step (h0 = {h_eq:.3f} m) has C/p = {c_eq:.5f} ({100 * (c_eq / base['C'] - 1):+.2f} %): "
                          f"the time step accounts for {100 * share:.0f} % of that change")
    with open(os.path.join(GPU, "courant_check.csv"), "w") as fh:
        fh.write("level,case,max_co,steps,K_over_p_m,C_over_p_ms,lift_over_p_m2\n")
        for name, r in rows:
            fh.write(f"{level},{name},{r['co']:g},{r['steps']},{r['K']:.8g},{r['C']:.8g},{r['lift']:.8g}\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
