"""Heave stiffness of the 3D runs split by region of the pod, at 100, 200 and 300 m/s (18 Dec 2026).

Face-by-face difference of the vertical pressure force of the static runs at z = +5 and -5 mm
(mean surface pressure over 0.5-0.6 s, code/cfd3d/exports/surface_*.npz), as in Section 4.5 of
the manuscript, for the coarse mesh at the three speeds and the fine mesh at 300 m/s.
Regions: nose 0-2.5 m, throat 2.5-6 m, parallel section 6-17 m, tail 17-20 m.
Run:  python code/stiffness_regions_speed.py
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "code", "cfd3d", "exports")
GAM, RG, T0, DZ = 1.4, 287.05, 293.15, 0.005
REG = dict(nose=(0, 2.5), throat=(2.5, 6), parallel=(6, 17), tail=(17, 20.5))


def force(fn):
    d = np.load(fn)
    return d["centres"][:, 0], 2.0 * d["p"] * d["area"][:, 2], float(d["p_tube"])


def regions(level, run, V):
    xa, fa, p0 = force(os.path.join(EXP, f"surface_{level}_{run}_zp5.npz"))
    xb, fb, _ = force(os.path.join(EXP, f"surface_{level}_{run}_zm5.npz"))
    assert np.abs(xa - xb).max() < 0.02
    x = 0.5 * (xa + xb)
    dK = -(fa - fb) / (2 * DZ)                 # stiffness per face, N/m (K = -dF/dz)
    q = 0.5 * GAM * p0 * (V / np.sqrt(GAM * RG * T0)) ** 2
    out = {k: dK[(x >= a) & (x < b)].sum() for k, (a, b) in REG.items()}
    out["total"] = dK.sum()
    return out, p0, q


if __name__ == "__main__":
    print(f"{'case':22s} {'':4s}" + "".join(f"{k:>10s}" for k in list(REG) + ["total"]))
    for level, run, V in (("coarse", "v100", 100.0), ("coarse", "v200", 200.0), ("coarse", "euler", 300.0),
                          ("medium", "euler", 300.0)):
        r, p0, q = regions(level, run, V)
        print(f"{level + ' ' + run:22s} K/p " + "".join(f"{v / p0:10.3f}" for v in r.values()))
        print(f"{'':22s} K/q " + "".join(f"{v / q:10.3f}" for v in r.values()))
        print(f"{'':22s} %   " + "".join(f"{100 * v / r['total']:10.1f}" for v in r.values()))
