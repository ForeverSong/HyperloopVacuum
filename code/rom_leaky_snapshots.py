"""ROM comparison run for the 3D cases: pressure snapshots for Figs. 9 and 10 of the manuscript.

Inviscid ROM, free cross-flow, 100 Pa, 300 m/s, beta = 0.5, e0 = 0.138 m, static heave +-5 mm, started
from the same one-dimensional leaky-piston state as the 3D runs (post-shock state for -25 <= x <= 0 m,
undisturbed gas elsewhere) on a domain -300 <= x <= 300 m. Snapshots every 0.025 s in 0.5-0.6 s, the
averaging window of the 3D static stiffness. Check: K/p over 0.5-0.6 s against the 'leaky' column of
code/cfd3d/rom_reference_Kt.csv (-4.436 m).

Run:  python code/rom_leaky_snapshots.py      (about 10 min; writes results_raw/rom_leaky_snaps.pkl)
"""
import os
import sys
import csv
import pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "cfd3d"))
import hyperloop_tube_ems.aero_rom as ar          # noqa: E402
import hyperloop_tube_ems.run_batches as rb       # noqa: E402
from make_case import leaky_piston                # noqa: E402

P, V, T1, X_SHOCK0 = 100.0, 300.0, 293.15, -25.0
SNAPS = (0.5, 0.525, 0.55, 0.575, 0.6)


def main():
    geo = ar.PodTube(beta=rb.BETA, e0=rb.E0)
    cfgs = [dict(geo=geo, zs=s * rb.DELTA, p=P, friction=False, cross_flow="full") for s in (+1, -1)]
    sol = ar.BatchSolver(cfgs, x_min=-300.0, x_max=300.0, V=V, T_inf=T1)
    lp = leaky_piston(rb.BETA, V, T1)
    p2, T2, U2 = P * lp["p21"], T1 * lp["T21"], V - lp["u2"]
    rho2 = p2 / (ar.RGAS * T2)
    m = (sol.xc >= X_SHOCK0) & (sol.xc <= 0.0)
    U = sol.U
    U[0][:, :, m] = rho2
    U[1][:, :, m] = rho2 * U2
    U[2][:, :, m] = 0.0
    U[3][:, :, m] = p2 / (ar.GAM - 1.0) + 0.5 * rho2 * U2 ** 2
    out = sol.run(SNAPS[-1] + 1e-9, snap_times=SNAPS)
    out["xc"], out["dx"], out["phi_e"] = sol.xc, sol.dx, sol.phi_e
    out["fz"] = sol.G0["fz"]          # vertical projection of the pod surface per sector and unit length
    out["names"] = ["inviscid full leaky z=+d", "inviscid full leaky z=-d"]
    t, F = out["t"], out["Fz"]
    w = (t >= 0.5) & (t <= 0.6)
    K = -(F[w, 0].mean() - F[w, 1].mean()) / (2 * rb.DELTA) / P
    ref = [r for r in csv.reader(open(os.path.join(HERE, "cfd3d", "rom_reference_Kt.csv"))) if not r[0].startswith("#")]
    a = np.array(ref[1:], float)
    wr = (a[:, 0] >= 0.5) & (a[:, 0] <= 0.6)
    print(f"K/p over 0.5-0.6 s: {K:.4f} m (reference, leaky: {a[wr, 3].mean():.4f} m)")
    pickle.dump(out, open(os.path.join(ROOT, "results_raw", "rom_leaky_snaps.pkl"), "wb"))
    print("wrote results_raw/rom_leaky_snaps.pkl")


if __name__ == "__main__":
    main()
