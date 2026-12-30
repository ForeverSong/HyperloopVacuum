"""Longer forced-heave runs: <case>_long continues a finished forced-heave or reference run to T_END.

  python code/gpu/make_long_cases.py LEVEL [T_END] [CASE ...]       (default 2.15 s, euler_ref and euler_osc)

Why: the forced-heave runs end at 1.4 s and their transfer function is fitted over 0.35-1.35 s, which
starts at the end of the ramp of the motion. The response to the start of the motion has not died out
there and lowers the identified damping at 7-10 Hz by 7-11 % (found on 2026-12-22 by comparing with
the two-way coupled runs and by moving the fitting window). The usable time ends when the wave
reflected at the inlet is back at the pod: the upstream shock leaves the domain (x = -300 m) at 1.65 s
and the drag of a pod at rest jumps at 2.19 s, so the runs can go to 2.15 s.

For every case this writes code/gpu/ref/LEVEL/<case>_long/ (case.json with the new t_end and the heave
table continued with the same formula and the same sampling) and, when the short run is finished,
copies its last checkpoint to results_raw/gpu/LEVEL/<case>_long/state.npz, so that run_dynamic.py
continues from 1.4 s instead of starting again (the checkpoint holds the force history from t = 0).
Then add  dynamic:LEVEL:<case>_long  to results_raw/gpu/queue.txt.
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import compare_dynamic as cdyn                   # noqa: E402
from run_dynamic import read_table               # noqa: E402

T_LONG = 2.15


def t_valid(md, margin=0.05):
    """Time until which the pod does not feel the inlet: the shock (1D speed of case.json) reaches x_min,
    and the wave reflected there returns with u2 + a2. Base case: 1.61 + 0.60 = 2.22 s (the drag of the
    pod at rest jumps at 2.19 s), so 2.15 s after the margin and rounding down to 0.05 s."""
    lp, s2 = md.get("leaky_piston"), md.get("state2")
    if not lp or not lp.get("choked", True):
        return None
    L0 = md["x_shock0"] - md["mesh"]["x_min"]
    a2 = (1.4 * 287.05 * s2["T"]) ** 0.5
    t = L0 / lp["Us_rel"] - md["mesh"]["x_min"] / (s2["U"] + a2) - margin
    return round(float(np.floor(t / 0.05 + 1e-9) * 0.05), 2)


def make(level, case, t_end=None):
    src = os.path.join(HERE, "ref", level, case)
    dst = os.path.join(HERE, "ref", level, case + "_long")
    md = json.load(open(os.path.join(src, "case.json")))
    tv = t_valid(md)
    if t_end is None:
        t_end = min(T_LONG, tv) if tv else T_LONG
    elif tv and t_end > tv + 1e-9:
        raise SystemExit(f"{level}/{case}: t_end {t_end} s is later than the return of the inlet reflection ({tv:.2f} s)")
    tt, zz = read_table(os.path.join(src, "heaveMotion"))
    dt = tt[1] - tt[0]
    moving = np.abs(zz).max() > 0
    if moving:
        # the table is the motion of case.json with the sign of the OpenFOAM case; check before continuing it
        za = cdyn.motion_z(md["motion"], tt)
        sign = 1.0 if np.abs(zz - za).max() < np.abs(zz + za).max() else -1.0
        err = np.abs(zz - sign * za).max()
        if err > 2e-12:
            raise SystemExit(f"{level}/{case}: heave table differs from the formula by {err:.2e} m")
    n = int(round((t_end + 0.05 - tt[-1]) / dt))
    t2 = tt[-1] + dt * np.arange(1, n + 1)
    z2 = sign * cdyn.motion_z(md["motion"], t2) if moving else np.zeros_like(t2)
    tt, zz = np.r_[tt, t2], np.r_[zz, z2]
    md.update(t_end=t_end, long_of=case, t_end_short=md["t_end"])
    os.makedirs(dst, exist_ok=True)
    json.dump(md, open(os.path.join(dst, "case.json"), "w"), indent=2)
    with open(os.path.join(dst, "heaveMotion"), "w", newline="\n") as f:
        f.write("(\n" + "".join(f"    ({t:.6f} (0 0 {z:.9e}))\n" for t, z in zip(tt, zz)) + ")\n")
    msg = f"{level}/{case}_long: t_end {t_end} s, heave table {len(tt)} rows to {tt[-1]:.4f} s"
    res = os.path.join(ROOT, "results_raw", "gpu", level)
    ck, done = os.path.join(res, case, "state.npz"), os.path.join(res, case, "run.json")
    ck2 = os.path.join(res, case + "_long", "state.npz")
    if os.path.exists(ck2):
        msg += "; checkpoint already there"
    elif os.path.exists(ck) and os.path.exists(done):
        os.makedirs(os.path.dirname(ck2), exist_ok=True)
        shutil.copyfile(ck, ck2)
        msg += f"; continues from the end of {case}"
    else:
        msg += f"; {case} is not finished, so the long run would start from t = 0 (run this script again after it)"
    print(msg)


if __name__ == "__main__":
    level = sys.argv[1]
    t_end = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "auto" else None
    for case in (sys.argv[3:] or ["euler_ref", "euler_osc"]):
        make(level, case, t_end)
