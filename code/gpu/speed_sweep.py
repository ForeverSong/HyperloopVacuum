"""Static heave stiffness against speed from the GPU runs (cases v<V>_zp5 / v<V>_zm5 of make_speed_cases.sh),
with the ROM values of tables/aero_stiffness_vs_speed.csv and the OpenFOAM values of results_3d.txt.

  python code/gpu/speed_sweep.py [level ...]        (default coarse medium; writes results_raw/gpu/speed_sweep.csv)

K/q = (K/p) / (q/p), q/p = V^2 / (2 R T). 300 m/s is the base pair euler_zp5 / euler_zm5 of the level.
A pair v<V>_zp5_long / v<V>_zm5_long (same case run for longer, later window) is used where it exists.

Averaging windows (case.json), changed on 22 Dec 2026:
  100 m/s (not choked)  0.7-1.1 s. The pod is open to the outlet, and the outlet sends an expansion upstream
                        from t = 0 (the tube mesh flares by 0.18 % in its last metre; with the zero-gradient
                        velocity and the wave-transmissive pressure the outlet settles 1.2 % below the tube
                        pressure). It reaches the tail at 280 m / (a - V) = 1.15 s. With 0.1 s windows the
                        stiffness scatters by 2 % (unsteady wake); 0.7-0.9 and 0.9-1.1 s differ by 0.14 %.
  150 m/s               0.8-1.0 s (pair _long): at 0.5-0.6 s the stiffness still rises by 0.7 % per 0.05 s.
  200-333 m/s           0.5-0.6 s as the base case. Behind a choked pod the flow is supersonic (300 m/s: Mach 2
                        out to x = 130 m at 2.15 s), so nothing from the outlet reaches the pod.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import summary_levels as sl                      # noqa: E402

SPEEDS = (100, 150, 200, 250, 300, 333)
# OpenFOAM, coarse mesh: K/p (m) and its window (results_3d.txt)
FOAM_COARSE = {100: (-0.7251, (0.95, 1.05)), 200: (-1.7476, (0.5, 0.6)), 300: (-3.3146, (0.5, 0.6))}


def rom_table():
    a = np.genfromtxt(os.path.join(ROOT, "tables", "aero_stiffness_vs_speed.csv"), delimiter=",", names=True,
                      usecols=(0, 1, 2, 3))
    return a["V"], a["K_over_q_m"]


def done(level, cases):
    return all(os.path.exists(os.path.join(ROOT, "results_raw", "gpu", level, c, "run.json")) for c in cases)


def pair(level, V):
    """Cases of the speed V: the base pair at 300 m/s, the long pair where it is finished, else the short one.
    Long pairs: 150 m/s to 1.0 s, 250 m/s to 1.0 s, 333 m/s to 1.2 s (their 0.6 s pairs are not settled)."""
    if V == 300:
        return ("euler_zp5", "euler_zm5")
    long = (f"v{V}_zp5_long", f"v{V}_zm5_long")
    return long if done(level, long) else (f"v{V}_zp5", f"v{V}_zm5")


def main(levels):
    Vr, Kr = rom_table()
    rows = []
    for level in levels:
        print(f"{level}:  V (m/s)   K/p (m)   K/q (m)   drift   window (s)    ROM K/q   3D/ROM   OpenFOAM K/p (GPU in the same window)")
        for V in SPEEDS:
            cases = pair(level, V)
            if not done(level, cases):
                continue
            s = sl.static_level(level, cases)
            md = json.load(open(os.path.join(HERE, "ref", level, cases[0], "case.json")))
            qp = 0.5 * s["V"] ** 2 / (287.05 * s["T"])
            kq = s["K"] / qp
            # the ROM table stops at 300 m/s: no value beyond it (np.interp would repeat the last one)
            rom = float(np.interp(V, Vr, Kr)) if Vr.min() <= V <= Vr.max() else float("nan")
            txt = ""
            if level == "coarse" and V in FOAM_COARSE:
                fo, win = FOAM_COARSE[V]
                short = cases if V == 300 else (f"v{V}_zp5", f"v{V}_zm5")
                if done(level, short):
                    kg = sl.static_level(level, short, t_avg=win)["K"]
                    txt = f"   {fo:.4f} ({kg:.4f}, {100 * (kg / fo - 1):+.3f}%, {win[0]:.2f}-{win[1]:.2f} s)"
            print(f"        {V:6.0f} {s['K']:10.4f} {kq:9.3f} {s['drift']:7.2%}   {md['t_avg'][0]:.2f}-{md['t_avg'][1]:.2f}  {rom:9.3f} {kq / rom:8.3f}" + txt)
            rows.append((level, V, s["K"], kq, s["drift"], rom, s["F0"], s["drag"], s.get("p21", np.nan), s.get("shock", np.nan),
                         md["t_avg"][0], md["t_avg"][1]))
    if rows:
        with open(os.path.join(ROOT, "results_raw", "gpu", "speed_sweep.csv"), "w") as fh:
            fh.write("level,V_m_s,K_over_p_m,K_over_q_m,drift,K_over_q_ROM_m,F0_over_p_m2,drag_over_p_m2,p21,shock_m_s,t0_s,t1_s\n")
            for r in rows:
                fh.write(r[0] + "," + ",".join(f"{v:.8g}" for v in r[1:]) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["coarse", "medium"])
