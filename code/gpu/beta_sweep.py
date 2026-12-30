"""3D air derivatives at other blockage ratios (GPU runs of the levels b03_c ... b06_m) against the
inviscid ROM of the same geometry, and the stable gain range with the ROM tables calibrated by them.

  python code/gpu/beta_sweep.py rom b03      inviscid ROM of one geometry at 100 Pa: static pair and forced
                                             heave as in code/rom_param_sweep.py (about 20 min on one core)
  python code/gpu/beta_sweep.py              analysis; writes results_raw/gpu/beta_sweep.csv

Geometries as in code/rom_param_sweep.py: beta = 0.3, 0.4, 0.6 with the top gap kept at 0.2 m (tags b03,
b04, b06), the base case beta = 0.5, e0 = 0.138 m (b05: levels coarse, medium, h05, h035), and beta = 0.5
with e0 = 0 and 0.20 m (e000, e200). Mesh levels of a geometry: <tag>_c, <tag>_m, <tag>_h (h0 = 0.10, 0.07,
0.05 m; make_sweep_levels.sh, make_wave3_levels.sh). For every geometry and level: static stiffness from the
+5/-5 mm pair, K(f) and C(f) from the long forced-heave pair (summary_levels.dynamic_level). Calibration as
for the base case (make_figs.calibrated_tables): the viscous ROM tables of the geometry
(results_raw/sweep/<tag>_*.pkl) get the stiffness shifted by 3D - inviscid ROM and the damping scaled by
3D / inviscid ROM. The damping is also extrapolated to zero cell size: with three or more levels with the
order observed at each frequency (three finest levels), with two levels with the order observed in the
base case (argument of analyse, default from stability_levels.common_order).
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))

SWEEP = os.path.join(ROOT, "results_raw", "sweep")
TAGS = ("b03", "b04", "b05", "b06", "e000", "e069", "e200")
BASE_LEVELS = ("coarse", "medium", "h05", "h035")        # the base case b05 (beta = 0.5, e0 = 0.138 m)
P_INV = 100.0


def levels_of(tag):
    """Mesh levels of a geometry, coarse to fine: h0 = 0.10, 0.07, 0.05 m (and 0.035 m for the base case)."""
    return BASE_LEVELS if tag == "b05" else tuple(tag + s for s in ("_c", "_m", "_h"))


def run_rom(tag):
    """Inviscid ROM at 100 Pa (the forces of the inviscid model are proportional to the pressure)."""
    import hyperloop_tube_ems.aero_rom as ar
    import hyperloop_tube_ems.run_batches as rb
    import rom_param_sweep as rp
    beta, e0 = rp.GEOS[tag]
    geo = ar.PodTube(beta=beta, e0=e0)
    print(f"{tag}: beta = {beta}, e0 = {e0:.4f} m, inviscid, p = {P_INV:g} Pa", flush=True)
    cfgs = [dict(geo=geo, zs=s * rb.DELTA, p=P_INV, friction=False, cross_flow="full") for s in (+1, -1)]
    out = ar.BatchSolver(cfgs).run(rp.T_STATIC)
    out.update(p_inf=np.array([P_INV, P_INV]), beta=beta, e0=e0)
    pickle.dump(out, open(os.path.join(SWEEP, f"{tag}_inviscid_static.pkl"), "wb"))
    print(f"{tag}: static done, {out['nstep']} steps", flush=True)
    mot = dict(t0=rb.T0, ramp=rb.RAMP, freqs=rb.FREQS, amps=np.full(rb.FREQS.size, rb.AMP),
               phases=rb.schroeder_phases(rb.FREQS.size))
    cfgs = [dict(geo=geo, p=P_INV, friction=False, cross_flow="full"),
            dict(geo=geo, p=P_INV, friction=False, cross_flow="full", motion=mot)]
    out = ar.BatchSolver(cfgs).run(rb.T_END)
    out.update(p_inf=np.array([P_INV, P_INV]), beta=beta, e0=e0)
    pickle.dump(out, open(os.path.join(SWEEP, f"{tag}_inviscid_dynamic.pkl"), "wb"))
    print(f"{tag}: dynamic done, {out['nstep']} steps", flush=True)


def rom_tables(tag, suffix, i=0):
    """K0/p, K(f)/p, C(f)/p of pressure number i of a ROM sweep file pair (ref/osc and +/- columns in pairs)."""
    import hyperloop_tube_ems.aero_rom as ar
    import hyperloop_tube_ems.run_batches as rb
    import rom_param_sweep as rp
    S = pickle.load(open(os.path.join(SWEEP, f"{tag}{suffix}_static.pkl"), "rb"))
    D = pickle.load(open(os.path.join(SWEEP, f"{tag}{suffix}_dynamic.pkl"), "rb"))
    p = float(S["p_inf"][2 * i])
    m = (S["t"] > rp.T_AVG[0]) & (S["t"] <= rp.T_AVG[1])
    K0 = -(S["Fz"][m, 2 * i].mean() - S["Fz"][m, 2 * i + 1].mean()) / (2 * rb.DELTA) / p
    H = ar.identify(D["t"], D["Fz"][:, 2 * i + 1], D["Fz"][:, 2 * i], D["z"][:, 2 * i + 1], rb.FREQS, rb.T_FIT)
    return p, K0, -H.real / p, -H.imag / (2 * np.pi * rb.FREQS) / p


def analyse(order=None):
    import rom_param_sweep as rp
    import summary_levels as sl
    import stability_levels as stl
    if order is None:
        lv = [l for l in sl.LEVELS if sl.have_dyn(l)]
        if len(lv) >= 3:
            D = [sl.dynamic_level(l) for l in lv[-3:]]
            order = stl.common_order([d[3] for d in D], np.array([d[2] for d in D]))[0]
            print(f"order of the damping from the base levels {lv[-3:]}: {order:.2f}")
        else:
            order = 1.3
            print("order of the damping: 1.3 assumed (fewer than three base levels with long runs)")
    W0 = rp.stable_width()[2]
    rows = []
    for tag in TAGS:
        beta, e0 = rp.GEOS[tag]
        if not os.path.exists(os.path.join(SWEEP, f"{tag}_inviscid_dynamic.pkl")):
            print(f"{tag}: no inviscid ROM run (python code/gpu/beta_sweep.py rom {tag})")
            continue
        _, K0i, Ki, Ci = rom_tables(tag, "_inviscid")
        visc = {rom_tables(tag, "", i)[0]: rom_tables(tag, "", i)[1:] for i in range(3)}
        import hyperloop_tube_ems.run_batches as rb
        f = rb.FREQS
        print(f"\n{tag}: beta = {beta}, e0 = {e0:.3f} m: inviscid ROM K0/p = {K0i:.4f} m; widening of the stable range with the ROM alone: "
              + ", ".join(f"{100 * rp.widening(v[0], f, v[1], v[2], p, W0)[0]:.1f}% at {p:g} Pa" for p, v in visc.items() if p > 100))
        res = {}
        for lvl in levels_of(tag):
            if not os.path.isdir(os.path.join(HERE, "ref", lvl)):
                continue
            if not (sl.have(lvl, "euler_zp5") and sl.have(lvl, "euler_zm5") and sl.have_dyn(lvl)):
                print(f"   {lvl}: runs not finished")
                continue
            s = sl.static_level(lvl)
            f3, K3, C3, h0 = sl.dynamic_level(lvl)
            assert np.allclose(f3, f)
            res[lvl] = (s["K"], K3, C3, h0)
        lv = list(res)
        if len(lv) >= 3:
            # three or more levels: order observed at each frequency from the three finest (as stability_levels.py);
            # where the three values are not monotone, the common order of this geometry is used
            h3 = [res[l][3] for l in lv[-3:]]
            C3l = np.array([res[l][2] for l in lv[-3:]])
            ex = np.array([sl.richardson(h3, C3l[:, i]) for i in range(len(f))])
            p_c, c0 = stl.common_order(h3, C3l)
            Cx = np.where(np.isfinite(ex[:, 1]), ex[:, 1], c0)
            print(f"   observed order of the damping per frequency: {np.round(ex[:, 0], 2).tolist()}; common order {p_c:.2f}")
            res["extrapolated"] = (res[lv[-1]][0], res[lv[-1]][1], Cx, 0.0)
        elif len(lv) == 2:
            a, b = lv
            r = res[a][3] / res[b][3]
            res[f"extrap. (p={order:.2f})"] = (res[b][0], res[b][1], res[b][2] + (res[b][2] - res[a][2]) / (r ** order - 1), 0.0)
        print(f"   {'3D derivatives':14s} {'K0/p':>8s} {'3D/ROM':>7s} {'C/C_ROM (2-40 Hz)':>20s} {'K(10 Hz)/p':>11s} {'C(10 Hz)/p':>11s}   widening at 10 kPa, 1 atm   range at 1 atm")
        for name, (K0, K3, C3, h0) in res.items():
            dK0, dK, rC = K0 - K0i, K3 - Ki, C3 / Ci
            out = []
            for p in (1.0e4, 101325.0):
                v = visc[p]
                w, lo, hi = rp.widening(v[0] + dK0, f, v[1] + dK, v[2] * rC, p, W0)
                out += [100 * w, lo / 1e3, hi / 1e3]
            i10 = int(np.argmin(abs(f - 10.0)))
            print(f"   {name:14s} {K0:8.4f} {K0 / K0i:7.3f} {rC.min():9.2f}-{rC.max():.2f} {'':6s} {K3[i10]:11.4f} {C3[i10]:11.5f}   "
                  f"{out[0]:6.2f}%  {out[3]:6.2f}%   {out[4]:.1f}-{out[5]:.1f} kV/m", flush=True)
            rows.append([tag, beta, e0, name, h0, K0, K0i, rC.min(), rC.max(), K3[i10], C3[i10], Ci[i10], out[0], out[3], out[4], out[5]])
    if rows:
        with open(os.path.join(ROOT, "results_raw", "gpu", "beta_sweep.csv"), "w") as fh:
            fh.write("tag,beta,e0_m,derivatives,h0_m,K0_over_p_3D_m,K0_over_p_ROM_inviscid_m,C_ratio_min,C_ratio_max,K10_over_p_m,"
                     "C10_over_p_ms,C10_over_p_ROM_inviscid_ms,widening_pct_10kPa,widening_pct_1atm,Kp_lo_1atm_kV_m,Kp_hi_1atm_kV_m\n")
            for r in rows:
                fh.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]}," + ",".join(f"{v:.6g}" for v in r[4:]) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "rom":
        run_rom(sys.argv[2])
    else:
        analyse(float(sys.argv[1]) if len(sys.argv) > 1 else None)
