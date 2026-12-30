"""Longer version of a static-offset case: <case>_long with a later end time and averaging window.

  python code/gpu/make_static_long.py LEVEL T_END T0 T1 CASE [CASE ...]
  e.g.  make_static_long.py h05 1.0 0.8 1.0 v150_zp5 v150_zm5

Why: at 150, 250 and 333 m/s the stiffness of the +5/-5 mm pair is not settled in the 0.5-0.6 s window of
the base case (README, "Speed sweep"). The long pairs used so far: 150 m/s to 1.0 s (window 0.8-1.0 s),
250 m/s to 1.0 s (0.8-1.0 s), 333 m/s to 1.2 s (1.0-1.2 s). A static run has no checkpoint, so the long
case starts from t = 0. speed_sweep.py uses v<V>_zp5_long / v<V>_zm5_long where they are finished.
Then add  static:LEVEL:<case>_long  to results_raw/gpu/queue.txt.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def make(level, case, t_end, t_avg):
    src = os.path.join(HERE, "ref", level, case)
    dst = src + "_long"
    os.makedirs(dst, exist_ok=True)
    d = json.load(open(os.path.join(src, "case.json")))
    d["t_end"], d["t_avg"], d["long_of"] = t_end, list(t_avg), case
    json.dump(d, open(os.path.join(dst, "case.json"), "w"), indent=2)
    if os.path.exists(os.path.join(src, "controlDict")):       # only the cases made by make_speed_cases.sh have one
        shutil.copy2(os.path.join(src, "controlDict"), os.path.join(dst, "controlDict"))
    print(f"{level}/{case}_long: V {d['V']} m/s, zs {d.get('zs')} m, t_end {t_end} s, window {t_avg[0]}-{t_avg[1]} s")


if __name__ == "__main__":
    level, t_end, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    for case in sys.argv[5:]:
        make(level, case, t_end, (t0, t1))
