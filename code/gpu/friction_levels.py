"""Heave stiffness and damping at 8.86 Hz against the size of the wall friction: the laminar forced-heave
pairs with the viscosity scaled (make_friction_cases.py), the unscaled laminar pair and the Euler pair of the
same mesh and motion.

  python code/gpu/friction_levels.py [level]            (default coarse)

On these meshes the laminar terms act as a wall friction whose size the viscosity sets (README, "Laminar
forced heave on coarse"), so the runs are ordered by the shear drag of the pod at rest. Printed per run:
shear drag / p and drag / p of the pod at rest (two windows, for the growth of the flow), K/p and C/p from the
whole window and from its two halves, their ratio to Euler, and, where the run has sections, C/p and K/p by
region of the pod. Then a straight line of K and C against the shear drag, read at the flat-plate values of
the shear drag (laminar at 100 Pa, turbulent at 1 atm).
Writes results_raw/gpu/friction_levels_<level>.csv.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import compare_dynamic as cdyn                   # noqa: E402
import laminar_dyn as ld                         # noqa: E402
import sections_levels as sl                     # noqa: E402

GPU = os.path.join(ROOT, "results_raw", "gpu")
# shear drag / p_tube of the pod for flat-plate friction at the conditions of the gap (q / p_tube = 0.72,
# wetted area 100 m^2): laminar at 100 Pa, mean c_f = 1.328 Re_L^-1/2 = 2.0e-3; turbulent at 1 atm,
# c_f = 0.455 / (log10 Re_L)^2.58 = 1.7e-3
FLAT = (("laminar flat plate, 100 Pa", 0.143), ("turbulent flat plate, 1 atm", 0.125))


def pairs(lv):
    """(scale, reference case, forced case, has sections), Euler first."""
    out = []
    eul = next((c for c in ("sineb_osc", "sinea_osc") if ld.have(lv, c)), None)
    if eul and ld.have(lv, "euler_ref"):
        out.append((0.0, "euler_ref", eul, False))
    ref = os.path.join(HERE, "ref", lv)
    found = {}
    for d in sorted(os.listdir(ref)):
        if d.startswith("lam_sine_mu") and ld.have(lv, d) and ld.have(lv, d.replace("lam_sine", "lam_ref")):
            md = json.load(open(os.path.join(ref, d, "case.json")))
            found[float(md["mu_scale"])] = (d.replace("lam_sine", "lam_ref"), d, "sections" in md)
    if 1.0 not in found and ld.have(lv, "lam_sine") and ld.have(lv, "lam_ref"):
        found[1.0] = ("lam_ref", "lam_sine", False)
    return out + [(s,) + found[s] for s in sorted(found)]


def regions(lv, pair):
    o = sl.level(lv, pair=pair)
    xe = o["x_edges"]
    xc = 0.5 * (xe[1:] + xe[:-1])
    return {n: (o["K_pod_cell"][(xc > a) & (xc < b)].sum(), o["C_pod_cell"][(xc > a) & (xc < b)].sum()) for n, a, b in sl.REGIONS}


def main(lv="coarse"):
    rows = []
    print(f"{lv}: single sine at 8.86 Hz, forced minus reference run, whole pod per unit tube pressure")
    print(f"  {'viscosity x':>11s} {'shear drag':>10s} {'drag early':>10s} {'drag late':>10s} {'K/p':>9s} {'C/p':>9s} {'C halves':>17s} {'K ratio':>8s} {'C ratio':>8s}")
    for sc, cr, cs, sec in pairs(lv):
        md = json.load(open(os.path.join(HERE, "ref", lv, cs, "case.json")))
        mot, p = md["motion"], md["p"]
        to, Fo, Vo = ld.forces(lv, cs)
        tr, Fr, Vr = ld.forces(lv, cr)
        te = min(to[-1], tr[-1], 1.35)
        ts = mot["t0"] + mot["ramp"] + 0.1
        mid = 0.5 * (ts + te)
        fit = lambda a, b: np.array(ld.fit(mot, p, to, Fo[:, 2] + Vo[:, 2], tr, Fr[:, 2] + Vr[:, 2], (a, b)))
        K, C = fit(ts, te)
        C1, C2 = fit(ts, mid)[1], fit(mid, te)[1]
        r1, r2 = ld.rest(lv, cr, 0.45, 0.90, p), ld.rest(lv, cr, 0.90, te, p)
        reg = regions(lv, (cr, cs)) if sec else None
        rows.append(dict(scale=sc, shear=0.5 * (r1["dragv"] + r2["dragv"]), drag1=r1["drag"], drag2=r2["drag"], K=K, C=C, C1=C1, C2=C2,
                         reg=reg, amp=mot["amps"][0]))
    if not rows:
        print("  no finished pair")
        return
    e = rows[0]
    for r in rows:
        print(f"  {r['scale']:11.2f} {r['shear']:10.4f} {r['drag1']:10.4f} {r['drag2']:10.4f} {r['K']:9.4f} {r['C']:9.5f} "
              f"{r['C1']:8.5f} {r['C2']:8.5f} {r['K'] / e['K']:8.4f} {r['C'] / e['C']:8.4f}")
    # by region; the Euler split comes from the section pair of the level (sec_ref, sec_sine: 0.35 mm)
    if sl.done(lv):
        e["reg"] = regions(lv, ("sec_ref", "sec_sine"))
    if any(r["reg"] for r in rows):
        print(f"\n  by region of the pod (pressure force): C/p (m s) and K/p (m)")
        print(f"  {'viscosity x':>11s} " + " ".join(f"{'C ' + n:>10s}" for n, _, _ in sl.REGIONS) + "   " + " ".join(f"{'K ' + n:>10s}" for n, _, _ in sl.REGIONS))
        for r in rows:
            if r["reg"]:
                print(f"  {r['scale']:11.2f} " + " ".join(f"{r['reg'][n][1]:10.5f}" for n, _, _ in sl.REGIONS) + "   "
                      + " ".join(f"{r['reg'][n][0]:10.4f}" for n, _, _ in sl.REGIONS))
    if len(rows) >= 3:
        x = np.array([r["shear"] for r in rows])
        A = np.stack([np.ones_like(x), x], 1)
        print("\n  straight line against the shear drag (all runs), read at flat-plate friction:")
        for key in ("K", "C"):
            y = np.array([r[key] for r in rows])
            co = np.linalg.lstsq(A, y, rcond=None)[0]
            dev = np.abs(A @ co - y).max() / np.abs(y).max()
            print(f"    {key}/p = {co[0]:.5f} + {co[1]:.5f} x shear drag/p   (largest deviation {100 * dev:.1f} %)")
            for name, s in FLAT:
                v = np.interp(s, x, y) if x[0] <= s <= x[-1] else co[0] + co[1] * s
                print(f"      {name:28s} shear drag/p {s:.3f}: {key}/p = {v:.5f}  ({100 * (v / e[key] - 1):+.1f} % against Euler, interpolated between the runs)")
    with open(os.path.join(GPU, f"friction_levels_{lv}.csv"), "w") as fh:
        fh.write("mu_scale,shear_drag_over_p_m2,drag_over_p_0.45-0.90_m2,drag_over_p_0.90-end_m2,K_over_p_m,C_over_p_ms,C_first_half,C_second_half,"
                 + ",".join(f"C_{n},K_{n}" for n, _, _ in sl.REGIONS) + "\n")
        for r in rows:
            reg = ",".join(f"{r['reg'][n][1]:.8g},{r['reg'][n][0]:.8g}" if r["reg"] else "," for n, _, _ in sl.REGIONS)
            fh.write(f"{r['scale']:g},{r['shear']:.8g},{r['drag1']:.8g},{r['drag2']:.8g},{r['K']:.8g},{r['C']:.8g},{r['C1']:.8g},{r['C2']:.8g},{reg}\n")
    print("  written", os.path.join(GPU, f"friction_levels_{lv}.csv"))


if __name__ == "__main__":
    main(*sys.argv[1:2])
