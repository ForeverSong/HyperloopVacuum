"""Pressure on the pod along its length, at the top and at the bottom, from the pressure fields that the
static runs store every 0.05 s (p_<time>.npy): two cases of one level side by side, e.g. Euler and laminar.

  python code/gpu/gap_profile.py [LEVEL] [CASE_A] [CASE_B] [times ...]
  (default: coarse euler_zp5 lam_zp5 0.30 0.45 0.60)

Mean of p / p_tube over the cells on the pod within 15 degrees of the top (and of the bottom), in 1 m bins
from x = 0 to 20 m.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
from backend import mesh_class                   # noqa: E402

POINTS = {0.005: "points_zp5", -0.005: "points_zm5", 0.0: "points_z0"}


def main(level="coarse", a="euler_zp5", b="lam_zp5", *times):
    times = times or ("0.30", "0.45", "0.60")
    md = json.load(open(os.path.join(HERE, "ref", level, a, "case.json")))
    m = mesh_class()(foam_io.read_mesh(os.path.join(HERE, "ref", level, "mesh"), points=POINTS[round(md["zs"], 6)]))
    sp = m.patch["pod"]
    c = m.bcell[sp].cpu().numpy()
    cf = m.Cf_b[sp].cpu().numpy()
    zc = md["mesh"]["geo"]["e0"] + md["zs"]
    psi = np.degrees(np.arctan2(np.abs(cf[:, 1]), cf[:, 2] - zc))
    xe = np.arange(0.0, md["mesh"]["geo"]["L"] + 0.01, 1.0)
    for side, sel in (("top (within 15 deg)", psi < 15), ("bottom (within 15 deg)", psi > 165)):
        print(f"\n{level}, {side}: p / p_tube on the pod, 1 m bins from x = 0 to {xe[-1]:.0f} m")
        for case in (a, b):
            for tt in times:
                f = os.path.join(ROOT, "results_raw", "gpu", level, case, f"p_{tt}.npy")
                if not os.path.exists(f):
                    continue
                p = np.load(f)[c] / md["p"]
                row = [p[sel & (cf[:, 0] >= x0) & (cf[:, 0] < x1)].mean() for x0, x1 in zip(xe[:-1], xe[1:])]
                print(f"  {case:10s} t = {tt} s: " + " ".join(f"{v:5.2f}" for v in row))


if __name__ == "__main__":
    main(*sys.argv[1:])
