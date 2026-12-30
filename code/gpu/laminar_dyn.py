"""Stiffness and damping at 8.86 Hz from the laminar forced-heave pair (lam_sine - lam_ref), next to the
Euler pair of the same mesh and the same motion (sineb_osc - euler_ref; sinea_osc where there is no sineb_osc).

  python code/gpu/laminar_dyn.py [level ...] [--pair=REF,SINE]     (default: coarse; pair lam_ref,lam_sine)

For each level: K/p and C/p from the pressure force, from the shear force and from their sum, for three
starts of the fit window and for the two halves of the window; the force on the pod at rest (lift, drag,
their change over the run and the fluctuation of the lift), laminar against Euler.
Writes results_raw/gpu/laminar_dyn_<level>.csv.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import compare_dynamic as cdyn                   # noqa: E402

FAC = 2.0


def forces(level, case):
    g = np.load(os.path.join(ROOT, "results_raw", "gpu", level, case, "forces.npz"))
    Fv = FAC * g["Fv"] if "Fv" in g.files else np.zeros_like(g["F"])
    return g["t"], FAC * g["F"], Fv


def have(level, case):
    return os.path.exists(os.path.join(ROOT, "results_raw", "gpu", level, case, "run.json"))


def fit(mot, p, to, Fo, tr, Fr, t_fit):
    K, C = cdyn.derivatives(mot, p, to, Fo, tr, Fr, t_fit)
    return K[0], C[0]


def rest(level, case, t0, t1, p):
    """Force on the pod at rest: means of lift and drag (pressure and shear), drift between the halves of the
    window and standard deviation of the lift after a linear trend is taken out."""
    t, F, Fv = forces(level, case)
    m = (t >= t0) & (t <= t1)
    half = t[m] < 0.5 * (t0 + t1)
    lift, drag = (F[m, 2] + Fv[m, 2]) / p, (F[m, 0] + Fv[m, 0]) / p
    res = lift - np.polyval(np.polyfit(t[m], lift, 1), t[m])
    return dict(lift=lift.mean(), drag=drag.mean(), dragv=Fv[m, 0].mean() / p, liftv=Fv[m, 2].mean() / p,
                dlift=lift[~half].mean() - lift[half].mean(), ddrag=drag[~half].mean() - drag[half].mean(),
                std=res.std())


def level(lv, pair=("lam_ref", "lam_sine")):
    cr, cs = pair
    md = json.load(open(os.path.join(HERE, "ref", lv, cs, "case.json")))
    mot, p = md["motion"], md["p"]
    to, Fo, Vo = forces(lv, cs)
    tr, Fr, Vr = forces(lv, cr)
    te = min(to[-1], tr[-1])
    ts = mot["t0"] + mot["ramp"]
    print(f"\n{lv}: {cs} - {cr}, f = {mot['freqs'][0]} Hz, amplitude {1e3 * mot['amps'][0]:.2f} mm, runs to {te:.3f} s")
    eul = next((c for c in ("sineb_osc", "sinea_osc") if have(lv, c)), None)
    if md.get("laminar_of") in ("sineb_osc", "sinea_osc") and have(lv, md["laminar_of"]):
        eul = md["laminar_of"]
    rows = []
    print(f"  {'fit window (s)':16s} {'K/p pressure':>13s} {'K/p shear':>10s} {'K/p total':>10s} {'C/p pressure':>13s} {'C/p shear':>10s} {'C/p total':>10s}"
          + (f"   Euler ({eul}): K/p, C/p" if eul else ""))
    mid = 0.5 * (ts + 0.1 + te)
    for a, b in ((ts + 0.1, te), (ts, te), (ts + 0.2, te), (ts + 0.1, mid), (mid, te)):
        Kp, Cp = fit(mot, p, to, Fo[:, 2], tr, Fr[:, 2], (a, b))
        Kv, Cv = fit(mot, p, to, Vo[:, 2], tr, Vr[:, 2], (a, b))
        s = f"  {a:5.2f}-{b:5.2f}       {Kp:13.4f} {Kv:10.5f} {Kp + Kv:10.4f} {Cp:13.5f} {Cv:10.6f} {Cp + Cv:10.5f}"
        Ke = Ce = np.nan
        if eul:
            mde = json.load(open(os.path.join(HERE, "ref", lv, eul, "case.json")))
            t1, F1 = cdyn.gpu_forces(lv, eul)
            t2, F2 = cdyn.gpu_forces(lv, "euler_ref")
            if min(t1[-1], t2[-1]) >= b - 1e-6:
                Ke, Ce = fit(mde["motion"], mde["p"], t1, F1, t2, F2, (a, b))
                s += f"   {Ke:9.4f} {Ce:9.5f}   laminar / Euler: K {(Kp + Kv) / Ke:.4f}, C {(Cp + Cv) / Ce:.4f}"
        print(s)
        rows.append((a, b, Kp, Kv, Cp, Cv, Ke, Ce))
    print("  pod at rest, forces of the full pod per unit tube pressure (m^2):")
    print(f"  {'case':12s} {'window (s)':>12s} {'lift':>8s} {'shear':>9s} {'drag':>8s} {'shear':>8s} {'change of lift':>15s} {'of drag':>9s} {'lift std':>9s}")
    for case in (cr, "euler_ref"):
        if not have(lv, case):
            continue
        for a, b in ((0.45, 0.90), (0.90, te)):
            r = rest(lv, case, a, b, p)
            print(f"  {case:12s} {a:5.2f}-{b:5.2f}  {r['lift']:8.4f} {r['liftv']:9.5f} {r['drag']:8.4f} {r['dragv']:8.4f} "
                  f"{r['dlift']:+15.5f} {r['ddrag']:+9.5f} {r['std']:9.5f}")
    f = os.path.join(ROOT, "results_raw", "gpu", f"laminar_dyn_{lv}{'' if pair == ('lam_ref', 'lam_sine') else '_' + cs}.csv")
    with open(f, "w") as fh:
        fh.write("t_fit0_s,t_fit1_s,K_over_p_pressure_m,K_over_p_shear_m,C_over_p_pressure_ms,C_over_p_shear_ms,K_over_p_Euler_m,C_over_p_Euler_ms\n")
        for r in rows:
            fh.write(",".join(f"{v:.8g}" for v in r) + "\n")
    print("  written", f)
    return rows


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pair = next((tuple(a.split("=", 1)[1].split(",")) for a in sys.argv[1:] if a.startswith("--pair=")), ("lam_ref", "lam_sine"))
    for lv in (args or ["coarse"]):
        level(lv, pair)
