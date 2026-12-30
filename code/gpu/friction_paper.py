"""Flat-plate shear drag of the pod, and the numbers of the runs with a scaled viscosity.

  python code/gpu/friction_paper.py

Since 29 Dec 2026 (afternoon) the manuscript takes its wall-friction numbers from the runs with the
wall-friction law (wallfric_levels.py). Of this script only part 1 still feeds the manuscript (wetted
area 97 m^2 and the flat-plate shear drag of 0.09-0.13 m^2 at 1 atm, paragraph "Wall friction" of
Supplementary Section S5). Parts 2 and 3 belong to the runs with a scaled viscosity, which the paper does not use.

1. Wetted area of the pod and the shear drag of a flat plate of that area per unit tube pressure: laminar at
   100 Pa (mean c_f = 1.328 Re_L^-1/2) and turbulent at 1 atm (c_f = 0.455 / (log10 Re_L)^2.58), for the free
   stream of the tube (300 m/s, 293.15 K) and for that of the gap of the Euler run (mean over 8-14 m at the
   end of euler_ref on medium).
2. Mach number and pressure along the gap at the end of the reference runs (pod at rest, 1.35 s), Euler and
   the friction sizes, as section means; pressure 1 m ahead of the nose.
3. Widening of the stable Kp range at 1 atm and 10 kPa with the 3D damping of M4, and with the damping
   extrapolated to zero cell size, multiplied by the ratios of the friction runs at 8.86 Hz, in place of the
   friction term of the ROM (inviscid ROM damping x 3D / inviscid ROM ratio x friction ratio).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "manuscript", "figure_code"))
import foam_io                                   # noqa: E402
from backend import mesh_class                   # noqa: E402

GPU = os.path.join(ROOT, "results_raw", "gpu")
RG, L = 287.0502554, 20.0
RATIOS = (("factor 0.25", 1.209), ("factor 0.5", 1.313), ("factor 1", 1.515))     # C / C_Euler at 8.86 Hz on M1


def mu_s(T):
    return 1.458e-6 * T ** 1.5 / (T + 110.4)


def flat_plate_and_gap():
    md = json.load(open(os.path.join(HERE, "ref", "coarse", "euler_ref", "case.json")))
    geo = md["mesh"]["geo"]
    R, e0 = geo["R"], geo["e0"]
    rp = R * np.sqrt(geo["beta"])
    rho_t = 100.0 / (RG * 293.15)
    for level, cases in (("coarse", ("euler_ref", "lam_ref_mu025", "lam_ref_mu050", "lam_ref_mu100")),
                         ("medium", ("euler_ref", "lam_ref_mu035"))):
        m = mesh_class()(foam_io.read_mesh(os.path.join(HERE, "ref", level, "mesh"), points="points_z0"))
        A = 2 * float(m.bSf[m.patch["pod"]].norm(dim=1).sum())
        C, V = m.C.cpu().numpy(), m.V.cpu().numpy()
        ingap = (np.hypot(C[:, 1], C[:, 2] - e0) > rp) & (np.hypot(C[:, 1], C[:, 2]) < R)
        print(f"{level}: wetted area of the pod {A:.2f} m^2")
        for case in cases:
            f = os.path.join(GPU, level, case, "state.npz")
            if not os.path.exists(f):
                continue
            st = np.load(f)
            U, p, T, rho = st["U"], st["p"], st["T"], st["rho"]
            row = []
            for x0 in (3.0, 6.0, 10.0, 14.0, 16.5):
                s = ingap & (np.abs(C[:, 0] - x0) < 0.25)
                um = (rho[s] * U[s, 0] * V[s]).sum() / (rho[s] * V[s]).sum()
                Tm = (T[s] * V[s]).sum() / V[s].sum()
                row.append(f"x={x0:4.1f}: M {um / np.sqrt(1.4 * RG * Tm):.2f}, p {(p[s] * V[s]).sum() / V[s].sum() / 100:.2f}")
            s = np.abs(C[:, 0] + 1.0) < 0.25
            print(f"  {case:14s} " + " | ".join(row) + f" | p at -1 m {(p[s] * V[s]).sum() / V[s].sum() / 100:.3f}")
            if level == "medium" and case == "euler_ref":
                g = ingap & (C[:, 0] > 8.0) & (C[:, 0] < 14.0) & (np.hypot(C[:, 1], C[:, 2] - e0) > rp + 0.03) & (np.hypot(C[:, 1], C[:, 2]) < R - 0.03)
                w = V[g] / V[g].sum()
                ug, Tg, rg = (U[g, 0] * w).sum(), (T[g] * w).sum(), (rho[g] * w).sum() / rho_t
                print(f"  free stream of the gap (8-14 m): u = {ug:.1f} m/s, T = {Tg:.1f} K, rho / rho_tube = {rg:.3f}")
                print("  flat plate of the wetted area, shear drag / p_tube (m^2):")
                for name, u, T_, rr in (("free stream of the tube", 300.0, 293.15, 1.0), ("free stream of the gap", ug, Tg, rg)):
                    for pt, reg in ((100.0, "laminar"), (101325.0, "turbulent")):
                        rho_ = rr * pt / (RG * 293.15)
                        Re = rho_ * u * L / mu_s(T_)
                        cf = 1.328 / np.sqrt(Re) if reg == "laminar" else 0.455 / np.log10(Re) ** 2.58
                        print(f"    {name:24s} {pt:8.0f} Pa, {reg:9s}: Re_L = {Re:.3e}, mean c_f = {cf:.3e}, shear drag / p = {cf * 0.5 * rho_ * u * u * A / pt:.4f}")


def widening():
    import summary_levels as sl
    import stability_levels as stl
    import make_figs as mf
    T3, _ = mf.res3d()
    KROM, CROM = T3["coarse"]["KROM"], T3["coarse"]["CROM"]
    tab, _ = mf.calibrated_tables()
    lo0, hi0 = mf.stable_range()
    W0 = hi0 - lo0
    Cinv = np.r_[CROM[0], CROM]
    f, K, C4, _ = sl.dynamic_level("h035")
    K0 = sl.static_level("h035")["K"]
    dK = np.r_[K0 - stl.K0ROM, K - KROM]
    print("widening of the stable Kp range (%), stiffness of M4:")
    for name, Cc in (("damping of M4", C4), ("damping extrapolated to zero cell size", mf.gpu_levels()["Cext"])):
        rC = np.r_[(Cc / CROM)[0], Cc / CROM]
        for p in (mf.PATM, 1e4):
            om, Kv, Cv = mf.tables_at(tab, p)
            row = []
            for lab, Cp in [("as in the manuscript", Cv * rC), ("ROM friction term removed", Cinv * rC)] + [(n, r * Cinv * rC) for n, r in RATIOS]:
                lo, hi = mf.stable_range(None, *mf.H_tables(om, Kv + dK, Cp, p))
                row.append(f"{lab}: {100 * ((hi - lo) / W0 - 1):.2f} ({lo / 1e3:.1f}-{hi / 1e3:.1f} kV/m)")
            print(f"  {name}, p = {p:.0f} Pa: " + "; ".join(row), flush=True)


if __name__ == "__main__":
    flat_plate_and_gap()
    widening()
