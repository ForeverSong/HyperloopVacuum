#!/usr/bin/env python3
"""
test_post3d.py -- check post3d.py on synthetic OpenFOAM output with known answers.

Writes three fake case directories (static +5 mm / -5 mm, multi-sine ref / osc)
whose force.dat and probe files follow the format of OpenFOAM v1806 and later,
with a prescribed stiffness, damping, added mass, shock speed and nose pressure,
and checks that post3d.py recovers them.

  python3 test_post3d.py            (needs make_case.py and post3d.py next to it)
"""
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_case as mc      # noqa: E402
import post3d as pp         # noqa: E402

P = 100.0
K_P, C_P, M_P, F0_P = -4.4, 0.055, 1.4e-3, 0.49        # K/p [m], C/p [m s], m/p [kg/Pa], F0/p [m^2]
US, P21 = 170.4, 2.0246


def fake_case(root, name, zs=0.0, motion=None, ref=False, t_end=0.35, seed=0):
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "postProcessing", "forces", "0"))
    os.makedirs(os.path.join(d, "postProcessing", "probes", "0"))
    lp = mc.leaky_piston(0.5, 300.0, 293.15)
    meta = dict(kind="run", physics="euler", p=P, V=300.0, T=293.15, zs=zs, motion=motion, ref=ref,
                t_end=t_end, t_avg=[t_end - 0.1, t_end], leaky_piston=lp,
                state2=dict(p=P * lp["p21"], T=293.15 * lp["T21"], U=300.0 - lp["u2"]),
                mesh=dict(level="synthetic", h_gap=0.05), nprocs=1, force_factor=2.0)
    with open(os.path.join(d, "case.json"), "w") as f:
        json.dump(meta, f)
    rng = np.random.default_rng(seed)
    t = np.arange(1e-5, t_end + 1e-9, 2e-5)
    z = pp.motion_z(motion, t) if (motion and not ref) else np.full_like(t, zs)
    dt = t[1] - t[0]
    zd = np.gradient(z, dt)
    zdd = np.gradient(zd, dt)
    common = 3.0 * P * np.exp(-t / 0.05) + 0.02 * P * np.sin(2 * np.pi * 0.7 * t)   # transient + slow wander
    F = F0_P * P - K_P * P * z - C_P * P * zd - M_P * P * zdd + common + 0.001 * P * rng.standard_normal(t.size)
    with open(os.path.join(d, "postProcessing", "forces", "0", "force.dat"), "w") as f:
        f.write("# Force\n# CofR                : (1.000000e+01 0.000000e+00 1.380000e-01)\n#\n")
        f.write("# Time          \ttotal_x\ttotal_y\ttotal_z\tpressure_x\tpressure_y\tpressure_z\t"
                "viscous_x\tviscous_y\tviscous_z\n")
        for ti, Fi in zip(t, F):
            h = 0.5 * Fi                                     # half domain
            f.write(f"{ti:.8e}\t1.5e+02\t0\t{h:.10e}\t1.5e+02\t0\t{h:.10e}\t0\t0\t0\n")
    # probes: shock tracking on the axis, ring at x = -1, a few gap points; one probe "missing"
    locs = [(x, 0.05, 0.0) for x in np.arange(-2.0, -296.0, -2.0)]
    locs += [(-1.0, r * math.sin(a), r * math.cos(a)) for r in (0.4, 0.7) for a in (0.3, 1.2, 2.5)]
    locs += [(10.0, 0.5, 0.9), (10.0, 0.9, 0.1)]
    del locs[10]                                             # OpenFOAM skips probes it cannot find
    locs = np.array(locs)
    tp = t[::10]
    xs = -25.0 - US * tp
    vals = np.where(locs[None, :, 0] > xs[:, None], P * P21, P)
    vals[:, np.abs(locs[:, 0] + 1.0) < 1e-9] = P * 2.03
    with open(os.path.join(d, "postProcessing", "probes", "0", "p"), "w") as f:
        for i, L in enumerate(locs):
            f.write(f"# Probe {i} ({L[0]:g} {L[1]:g} {L[2]:g})\n")
        f.write("#    Probe" + "".join(f" {i:>10d}" for i in range(len(locs))) + "\n#     Time\n")
        for ti, row in zip(tp, vals):
            f.write(f"{ti:12.6e} " + " ".join(f"{v:.8e}" for v in row) + "\n")
    return d


def main():
    root = tempfile.mkdtemp(prefix="post3d_test_")
    ok = True
    try:
        fake_case(root, "zp", zs=+0.005, seed=1)
        fake_case(root, "zm", zs=-0.005, seed=2)
        row = pp.static(os.path.join(root, "zp"), os.path.join(root, "zm"))
        err = abs(row["K_over_p_m"] / K_P - 1)
        print(f"static : K/p = {row['K_over_p_m']:.4f} m (true {K_P}), error {err:.2e}")
        ok &= err < 2e-3
        mot = mc.motion_spec("multisine")
        fake_case(root, "ref", motion=mot, ref=True, t_end=1.4, seed=3)
        fake_case(root, "osc", motion=mot, t_end=1.4, seed=3)
        rows = pp.dynamic(os.path.join(root, "osc"), os.path.join(root, "ref"))
        print(" f [Hz]   K/p 3D   K/p true   C/p 3D   C/p true")
        for r in rows:
            w = 2 * np.pi * r["f_Hz"]
            Kt = K_P - M_P * w * w
            print(f"{r['f_Hz']:7.1f} {r['K_over_p_m']:9.3f} {Kt:9.3f} {r['C_over_p_ms']:9.5f} {C_P:9.5f}")
            ok &= abs(r["K_over_p_m"] / Kt - 1) < 0.02 and abs(r["C_over_p_ms"] / C_P - 1) < 0.05
        ts, xsh, us = pp.shock(os.path.join(root, "zp"))
        tn, pn = pp.nose_pressure(os.path.join(root, "zp"))
        print(f"shock speed {us:.1f} m/s (true {US}); nose pressure ratio {pn[-1]:.4f} (true 2.03)")
        ok &= abs(us / US - 1) < 0.02 and abs(pn[-1] - 2.03) < 1e-6
        print(pp.summary(os.path.join(root, "zp")))
    finally:
        shutil.rmtree(root)
    print("post3d.py test", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
