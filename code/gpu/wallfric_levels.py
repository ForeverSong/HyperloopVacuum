"""Heave derivatives of the runs with the wall-friction law (wall_friction.py, cases of make_wallfric_cases.py)
against the Euler runs of the same mesh and motion.

  python code/gpu/wallfric_levels.py [level ...] [--stab=h035] [--widen]   (default: every level that has a finished pair)

Per level and per pressure of the closure (1atm, 10kPa, 100Pa):
  single sine   wf_ref_<tag>, wf_sine_<tag> against sec_ref, sec_sine (8.86 Hz, 0.35 mm, 0.45-1.35 s):
                K/p and C/p (pressure force plus friction force), ratio to Euler, the two halves of the window,
                by region of the pod; shear drag, lift and drag of the pod at rest in two windows; Mach number and
                pressure in the gap at the end of the reference runs; with --widen the stable range at the
                pressure of the closure with this one ratio at all frequencies (a minute per pair)
  nine sines    wf9_ref_<tag>, wf9_osc_<tag> against euler_ref_long, euler_osc_long (0.45-2.15 s): K(f), C(f)
                and their ratios, and the widening of the stable Kp range at 1 atm and 10 kPa when the damping of
                the level --stab is multiplied by the ratio of each frequency (calibration of the manuscript with
                the friction term of the ROM taken out: inviscid ROM damping x 3D / inviscid ROM x friction ratio)
  static pair   wf_zp5_<tag>, wf_zm5_<tag> against euler_zp5, euler_zm5 (0.5-0.6 s): stiffness, lift, drag
Writes results_raw/gpu/wallfric_levels.csv.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "manuscript", "figure_code"))
import compare_dynamic as cdyn                   # noqa: E402
import laminar_dyn as ld                         # noqa: E402
import sections_levels as sl                     # noqa: E402

GPU = os.path.join(ROOT, "results_raw", "gpu")
LEVELS = ("coarse", "medium", "h05", "h035")
TAGS = ("1atm", "10kPa", "1kPa", "100Pa")


def fit_pair(lv, cr, cs, t_fit):
    md = json.load(open(os.path.join(HERE, "ref", lv, cs, "case.json")))
    to, Fo, Vo = ld.forces(lv, cs)
    tr, Fr, Vr = ld.forces(lv, cr)
    te = min(to[-1], tr[-1], t_fit[1])
    K, C = cdyn.derivatives(md["motion"], md["p"], to, Fo[:, 2] + Vo[:, 2], tr, Fr[:, 2] + Vr[:, 2], (t_fit[0], te))
    return np.array(md["motion"]["freqs"]), np.array(K), np.array(C), md


def regions(lv, pair):
    o = sl.level(lv, pair=pair)
    xe = o["x_edges"]
    xc = 0.5 * (xe[1:] + xe[:-1])
    return [(o["K_pod_cell"][(xc > a) & (xc < b)].sum(), o["C_pod_cell"][(xc > a) & (xc < b)].sum()) for _, a, b in sl.REGIONS]


def static_pair(lv, cp, cm, win=(0.5, 0.6)):
    out = {}
    for c in (cp, cm):
        md = json.load(open(os.path.join(HERE, "ref", lv, c, "case.json")))
        t, F, Fv = ld.forces(lv, c)
        m = (t >= win[0]) & (t <= win[1])
        out[c] = (md["zs"], (F[m, 2] + Fv[m, 2]).mean() / md["p"], (F[m, 0] + Fv[m, 0]).mean() / md["p"], Fv[m, 0].mean() / md["p"])
    (zp, lp, dp, sp), (zm, lm, dm, sm) = out[cp], out[cm]
    return dict(K=-(lp - lm) / (zp - zm), lift=0.5 * (lp + lm), drag=0.5 * (dp + dm), shear=0.5 * (sp + sm))


PRESSURE = {"1atm": 101325.0, "10kPa": 1e4, "1kPa": 1e3, "100Pa": 100.0}
_MESH = {}


def gap_flow(lv, case, xs=(3.0, 10.0, 16.0)):
    """Section means over the gap at the end of a run: Mach number of the mass-mean axial velocity and pressure
    over the tube pressure at the stations xs, and the pressure 1 m ahead of the nose."""
    import foam_io
    from backend import mesh_class
    md = json.load(open(os.path.join(HERE, "ref", lv, case, "case.json")))
    geo = md["mesh"]["geo"]
    R, e0, rp = geo["R"], geo["e0"], geo["R"] * np.sqrt(geo["beta"])
    if lv not in _MESH:
        m = mesh_class()(foam_io.read_mesh(os.path.join(HERE, "ref", lv, "mesh"), points="points_z0"))
        _MESH[lv] = (m.C.cpu().numpy(), m.V.cpu().numpy())
    C, V = _MESH[lv]
    st = np.load(os.path.join(GPU, lv, case, "state.npz"))
    U, p, T, rho = st["U"], st["p"], st["T"], st["rho"]
    ingap = (np.hypot(C[:, 1], C[:, 2] - e0) > rp) & (np.hypot(C[:, 1], C[:, 2]) < R)
    M, pr = [], []
    for x0 in xs:
        s = ingap & (np.abs(C[:, 0] - x0) < 0.25)
        um = (rho[s] * U[s, 0] * V[s]).sum() / (rho[s] * V[s]).sum()
        M.append(um / np.sqrt(md.get("gamma", 1.4) * 287.0502554 * (T[s] * V[s]).sum() / V[s].sum()))
        pr.append((p[s] * V[s]).sum() / V[s].sum() / md["p"])
    s = np.abs(C[:, 0] + 1.0) < 0.25
    return np.array(M), np.array(pr), (p[s] * V[s]).sum() / V[s].sum() / md["p"]


def widening(level, rC, dK, pressures=(101325.0, 1e4)):
    import summary_levels as su
    import stability_levels as stl
    import make_figs as mf
    T3, _ = mf.res3d()
    KROM, CROM = T3["coarse"]["KROM"], T3["coarse"]["CROM"]
    tab, _ = mf.calibrated_tables()
    lo0, hi0 = mf.stable_range()
    W0 = hi0 - lo0
    Cinv = np.r_[CROM[0], CROM]
    f, K, C, _ = su.dynamic_level(level)
    K0 = su.static_level(level)["K"]
    out = []
    for name, Cc in (("damping of " + level, C), ("damping extrapolated", mf.gpu_levels()["Cext"])):
        r0 = np.r_[(Cc / CROM)[0], Cc / CROM]
        for p in pressures:
            om, Kv, Cv = mf.tables_at(tab, p)
            row = [name, p]
            for dKk, rr in ((0.0 * dK, 1.0 + 0.0 * rC), (dK, rC)):
                d0 = np.r_[K0 - stl.K0ROM, K - KROM] + np.r_[dKk[0], dKk]
                lo, hi = mf.stable_range(None, *mf.H_tables(om, Kv + d0, Cinv * r0 * np.r_[rr[0], rr], p))
                row += [100 * ((hi - lo) / W0 - 1), lo / 1e3, hi / 1e3]
            out.append(row)
    return out


def main(argv):
    stab = next((a.split("=", 1)[1] for a in argv if a.startswith("--stab=")), "h035")
    levels = [a for a in argv if not a.startswith("--")] or list(LEVELS)
    rows = []
    for lv in levels:
        for tag in TAGS:
            cr, cs = f"wf_ref_{tag}", f"wf_sine_{tag}"
            if ld.have(lv, cr) and ld.have(lv, cs) and sl.done(lv):
                _, K, C, md = fit_pair(lv, cr, cs, (0.45, 1.35))
                _, Ke, Ce, _ = fit_pair(lv, "sec_ref", "sec_sine", (0.45, 1.35))
                h = [fit_pair(lv, cr, cs, w)[2][0] for w in ((0.45, 0.90), (0.90, 1.35))]
                r1, r2 = ld.rest(lv, cr, 0.45, 0.90, md["p"]), ld.rest(lv, cr, 0.90, 1.35, md["p"])
                re_ = ld.rest(lv, "sec_ref", 0.90, 1.35, md["p"])
                print(f"\n{lv}, closure at {tag}: single sine at 8.86 Hz, {1e3 * md['motion']['amps'][0]:.2f} mm, fit 0.45-1.35 s")
                print(f"  K/p = {K[0]:.4f} m (Euler {Ke[0]:.4f}, ratio {K[0] / Ke[0]:.4f});  C/p = {C[0]:.5f} m s (Euler {Ce[0]:.5f}, ratio {C[0] / Ce[0]:.4f}); "
                      f"C of the two halves {h[0]:.5f}, {h[1]:.5f}")
                print(f"  pod at rest: shear drag / p {r2['dragv']:.4f} m^2; drag / p {r1['drag']:.4f} then {r2['drag']:.4f} (Euler {re_['drag']:.4f}); "
                      f"lift / p {r1['lift']:.4f} then {r2['lift']:.4f} (Euler {re_['lift']:.4f}); lift std {r2['std']:.5f}")
                rg, rge = regions(lv, (cr, cs)), regions(lv, ("sec_ref", "sec_sine"))
                print("  by region (pressure force)    " + " ".join(f"{n:>10s}" for n, _, _ in sl.REGIONS))
                print("    C/p with friction (1e-3)    " + " ".join(f"{1e3 * v[1]:10.2f}" for v in rg))
                print("    C/p Euler (1e-3)            " + " ".join(f"{1e3 * v[1]:10.2f}" for v in rge))
                print("    K/p with friction           " + " ".join(f"{v[0]:10.3f}" for v in rg))
                print("    K/p Euler                   " + " ".join(f"{v[0]:10.3f}" for v in rge))
                for cc in ("sec_ref", cr):
                    M, pr, pn = gap_flow(lv, cc)
                    print(f"  gap at the end of {cc:12s}: Mach " + ", ".join(f"{v:.3f}" for v in M) + "; p / p_tube " + ", ".join(f"{v:.3f}" for v in pr)
                          + f" at x = 3, 10, 16 m; {pn:.3f} at 1 m ahead of the nose")
                if "--widen" in argv:
                    print(f"  stable Kp range for {stab} with this one ratio at all frequencies (without -> with friction):")
                    for name, p, w0, lo0, hi0, w1, lo1, hi1 in widening(stab, C[0] / Ce[0] * np.ones(9), (K[0] - Ke[0]) * np.ones(9), (PRESSURE[tag],)):
                        print(f"    {name:24s} p = {p:8.0f} Pa: {w0:6.2f} % ({lo0:.1f}-{hi0:.1f})  ->  {w1:6.2f} % ({lo1:.1f}-{hi1:.1f} kV/m)", flush=True)
                rows.append((lv, tag, "sine", r2["dragv"], K[0], C[0], K[0] / Ke[0], C[0] / Ce[0]) + tuple(v[1] for v in rg))
            cp, cm = f"wf_zp5_{tag}", f"wf_zm5_{tag}"
            if ld.have(lv, cp) and ld.have(lv, cm):
                s, e = static_pair(lv, cp, cm), static_pair(lv, "euler_zp5", "euler_zm5")
                print(f"\n{lv}, closure at {tag}: static pair, 0.5-0.6 s: K/p {s['K']:.4f} m (Euler {e['K']:.4f}), lift / p {s['lift']:.4f} ({e['lift']:.4f}), "
                      f"drag / p {s['drag']:.4f} ({e['drag']:.4f}), of which friction {s['shear']:.4f}")
                rows.append((lv, tag, "static", s["shear"], s["K"], np.nan, s["K"] / e["K"], np.nan) + (np.nan,) * 4)
            cr9, cs9 = f"wf9_ref_{tag}", f"wf9_osc_{tag}"
            if ld.have(lv, cr9) and ld.have(lv, cs9):
                f, K, C, md = fit_pair(lv, cr9, cs9, (0.45, 2.15))
                _, Ke, Ce, _ = fit_pair(lv, "euler_ref_long", "euler_osc_long", (0.45, 2.15))
                print(f"\n{lv}, closure at {tag}: nine sines, fit 0.45-2.15 s")
                print("  f (Hz)      " + " ".join(f"{v:8.1f}" for v in f))
                print("  K/p         " + " ".join(f"{v:8.3f}" for v in K))
                print("  K/p Euler   " + " ".join(f"{v:8.3f}" for v in Ke))
                print("  C/p         " + " ".join(f"{v:8.5f}" for v in C))
                print("  C/p Euler   " + " ".join(f"{v:8.5f}" for v in Ce))
                print("  K ratio     " + " ".join(f"{v:8.3f}" for v in K / Ke))
                print("  C ratio     " + " ".join(f"{v:8.3f}" for v in C / Ce))
                for w in ((0.45, 1.30), (1.30, 2.15)):
                    _, _, C2, _ = fit_pair(lv, cr9, cs9, w)
                    _, _, Ce2, _ = fit_pair(lv, "euler_ref_long", "euler_osc_long", w)
                    print(f"  fit {w[0]:.2f}-{w[1]:.2f} s: C/p       " + " ".join(f"{v:8.5f}" for v in C2))
                    print(f"                    C/p Euler " + " ".join(f"{v:8.5f}" for v in Ce2))
                    print(f"                    C ratio   " + " ".join(f"{v:8.3f}" for v in C2 / Ce2))
                print(f"  stable Kp range, calibration of the manuscript without the ROM friction term, for {stab}: without and with the friction ratios of {lv}")
                for name, p, w0, lo0, hi0, w1, lo1, hi1 in widening(stab, C / Ce, K - Ke, (PRESSURE[tag],)):
                    print(f"    {name:24s} p = {p:8.0f} Pa: {w0:6.2f} % ({lo0:.1f}-{hi0:.1f})  ->  {w1:6.2f} % ({lo1:.1f}-{hi1:.1f} kV/m)", flush=True)
                if "--widen" in argv:                    # the same with the Euler values kept at the highest frequency
                    rC, dK = C / Ce, K - Ke
                    rC[-1], dK[-1] = 1.0, 0.0
                    print(f"  the same with the Euler values kept at {f[-1]:g} Hz")
                    for name, p, w0, lo0, hi0, w1, lo1, hi1 in widening(stab, rC, dK, (PRESSURE[tag],)):
                        print(f"    {name:24s} p = {p:8.0f} Pa: {w0:6.2f} % ({lo0:.1f}-{hi0:.1f})  ->  {w1:6.2f} % ({lo1:.1f}-{hi1:.1f} kV/m)", flush=True)
                for i in range(len(f)):
                    rows.append((lv, tag, f"nine_{f[i]:g}Hz", np.nan, K[i], C[i], K[i] / Ke[i], C[i] / Ce[i]) + (np.nan,) * 4)
    if rows:
        with open(os.path.join(GPU, "wallfric_levels.csv"), "w") as fh:
            fh.write("level,closure,kind,shear_drag_over_p_m2,K_over_p_m,C_over_p_ms,K_ratio_to_Euler,C_ratio_to_Euler,C_nose,C_throat,C_parallel,C_tail\n")
            for r in rows:
                fh.write(",".join(str(v) if isinstance(v, str) else f"{v:.8g}" for v in r) + "\n")
        print("\nwritten", os.path.join(GPU, "wallfric_levels.csv"))
    else:
        print("no finished wall-friction pair yet")


if __name__ == "__main__":
    main(sys.argv[1:])
