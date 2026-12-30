"""Dynamic air derivatives and the stable gain range at other pod speeds (base geometry).

  python code/gpu/speed_dyn.py rom 200     ROM at this speed: viscous at 100 Pa, 10 kPa and 1 atm and inviscid
                                           at 100 Pa, static pair and forced heave (about 1 h on one core);
                                           results in results_raw/sweep/v200_*.pkl
  python code/gpu/speed_dyn.py             analysis; writes results_raw/gpu/speed_dyn.csv

3D: forced-heave pairs v<V>_ref_long / v<V>_osc_long (make_speed_dyn_cases.sh, make_long_cases.py) of the
levels coarse and medium, static stiffness from the pair that speed_sweep.py uses. 300 m/s is the base case.
Fit windows (start 0.1 s after the end of the ramp, as for the base case):
  200 m/s  0.55-1.55 s. The flow behind the pod is subsonic at this speed, so the pod is open to the outlet:
           on the coarse mesh lift and drag of the pod at rest change from 1.60-1.65 s on (+6 % and +4 % at
           1.95 s). The window is the last whole second before that.
  250 m/s  0.45-2.05 s (supersonic flow behind the pod to the downstream shock at x = 35 m; forces of the
           pod at rest constant to 2.0 s).
Calibration and stability as for the base case (beta_sweep.py, make_figs.calibrated_tables): the viscous
ROM tables of the speed get the stiffness shifted by 3D - inviscid ROM and the damping scaled by
3D / inviscid ROM; the vehicle and magnet model does not depend on the speed.
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))

SWEEP = os.path.join(ROOT, "results_raw", "sweep")
SPEEDS = (200, 250, 300)
T_FIT = {200: (0.55, 1.55)}                 # other speeds: 0.1 s after the ramp to the end of the run
LEVELS = ("coarse", "medium")


def run_rom(V):
    import hyperloop_tube_ems.aero_rom as ar
    import hyperloop_tube_ems.run_batches as rb
    import rom_param_sweep as rp
    tag = f"v{V:.0f}"
    beta, e0 = rp.GEOS["b05"]
    geo = ar.PodTube(beta=beta, e0=e0)
    mot = dict(t0=rb.T0, ramp=rb.RAMP, freqs=rb.FREQS, amps=np.full(rb.FREQS.size, rb.AMP),
               phases=rb.schroeder_phases(rb.FREQS.size))
    for suffix, pressures, friction in (("_inviscid", (100.0,), False), ("", rp.PRESSURES, True)):
        print(f"{tag}{suffix}: V = {V:g} m/s, p = {pressures}", flush=True)
        cfgs = [dict(geo=geo, zs=s * rb.DELTA, p=p, friction=friction, cross_flow="full", V=float(V))
                for p in pressures for s in (+1, -1)]
        out = ar.BatchSolver(cfgs).run(rp.T_STATIC)
        out.update(p_inf=np.array([c["p"] for c in cfgs]), beta=beta, e0=e0, V=float(V))
        pickle.dump(out, open(os.path.join(SWEEP, f"{tag}{suffix}_static.pkl"), "wb"))
        print(f"{tag}{suffix}: static done, {out['nstep']} steps", flush=True)
        cfgs = []
        for p in pressures:
            cfgs += [dict(geo=geo, p=p, friction=friction, cross_flow="full", V=float(V)),
                     dict(geo=geo, p=p, friction=friction, cross_flow="full", V=float(V), motion=mot)]
        out = ar.BatchSolver(cfgs).run(rb.T_END)
        out.update(p_inf=np.array([c["p"] for c in cfgs]), beta=beta, e0=e0, V=float(V))
        pickle.dump(out, open(os.path.join(SWEEP, f"{tag}{suffix}_dynamic.pkl"), "wb"))
        print(f"{tag}{suffix}: dynamic done, {out['nstep']} steps", flush=True)


def cases(V):
    return ("euler_ref_long", "euler_osc_long") if V == 300 else (f"v{V}_ref_long", f"v{V}_osc_long")


def derivatives_3d(level, V):
    """f, K/p, C/p, fit window of the forced-heave pair at speed V, or None if it is not finished."""
    import compare_dynamic as cdyn
    import summary_levels as sl
    ref, osc = cases(V)
    if not (sl.have(level, ref) and sl.have(level, osc)):
        return None
    md = json.load(open(os.path.join(HERE, "ref", level, osc, "case.json")))
    to, Fo = cdyn.gpu_forces(level, osc)
    tr, Fr = cdyn.gpu_forces(level, ref)
    mot = md["motion"]
    t_fit = T_FIT.get(V, (mot["t0"] + mot["ramp"] + sl.T_SKIP, min(to[-1], tr[-1])))
    K, C = cdyn.derivatives(mot, md["p"], to, Fo, tr, Fr, t_fit)
    return np.array(mot["freqs"]), K, C, t_fit


def analyse(order=None):
    import beta_sweep as bs
    import rom_param_sweep as rp
    import speed_sweep as ss
    import stability_levels as stl
    import summary_levels as sl
    import hyperloop_tube_ems.run_batches as rb
    if order is None:
        lv = [l for l in sl.LEVELS if sl.have_dyn(l)]
        D = [sl.dynamic_level(l) for l in lv[-3:]]
        order = stl.common_order([d[3] for d in D], np.array([d[2] for d in D]))[0]
    print(f"order used for the two-level extrapolation of the damping: {order:.2f} (base case, levels {lv[-3:]})")
    W0 = rp.stable_width()[2]
    f = rb.FREQS
    rows = []
    for V in SPEEDS:
        tag = "b05" if V == 300 else f"v{V}"
        have_rom = os.path.exists(os.path.join(SWEEP, f"{tag}_dynamic.pkl")) and \
            os.path.exists(os.path.join(SWEEP, f"{tag}_inviscid_dynamic.pkl"))
        print(f"\nV = {V} m/s")
        if have_rom:
            _, K0i, Ki, Ci = bs.rom_tables(tag, "_inviscid")
            visc = {bs.rom_tables(tag, "", i)[0]: bs.rom_tables(tag, "", i)[1:] for i in range(3)}
            print(f"   ROM: inviscid K0/p = {K0i:.4f} m, C(10 Hz)/p = {Ci[4]:.5f} m s; widening with the ROM alone: "
                  + ", ".join(f"{100 * rp.widening(v[0], f, v[1], v[2], p, W0)[0]:.1f}% at {p:g} Pa" for p, v in visc.items() if p > 100))
        else:
            print(f"   no ROM run at this speed (python code/gpu/speed_dyn.py rom {V}): 3D derivatives only")
        res = {}
        for level in LEVELS:
            d = derivatives_3d(level, V)
            st = ss.pair(level, V)
            if d is None or not ss.done(level, st):
                continue
            K0 = sl.static_level(level, st)["K"]
            h0 = json.load(open(os.path.join(HERE, "ref", level, st[0], "case.json")))["mesh"]["h0"]
            res[level] = (K0, d[1], d[2], h0, d[3])
        if len(res) == 2:
            a, b = list(res)
            r = res[a][3] / res[b][3]
            res["extrapolated"] = (res[b][0], res[b][1], res[b][2] + (res[b][2] - res[a][2]) / (r ** order - 1), 0.0, res[b][4])
        print(f"   {'3D derivatives':14s} {'window (s)':>11s} {'K0/p':>8s} {'K(10 Hz)/p':>11s}   C/p (m s) at 2, 5, 10, 20, 40 Hz" + (
              "              C/C_ROM     widening at 10 kPa, 1 atm   range at 1 atm" if have_rom else ""))
        for name, (K0, K3, C3, h0, tf) in res.items():
            txt = f"   {name:14s} {tf[0]:5.2f}-{tf[1]:.2f} {K0:8.4f} {K3[4]:11.4f}   " + " ".join(f"{C3[i]:.5f}" for i in (0, 2, 4, 6, 8))
            row = [V, name, h0, K0, K3[4]] + [C3[i] for i in (0, 2, 4, 6, 8)]
            if have_rom:
                dK0, dK, rC = K0 - K0i, K3 - Ki, C3 / Ci
                out = []
                for p in (1.0e4, 101325.0):
                    v = visc[p]
                    w, lo, hi = rp.widening(v[0] + dK0, f, v[1] + dK, v[2] * rC, p, W0)
                    out += [100 * w, lo / 1e3, hi / 1e3]
                txt += f"   {rC.min():.2f}-{rC.max():.2f}   {out[0]:6.2f}%  {out[3]:6.2f}%   {out[4]:.1f}-{out[5]:.1f} kV/m"
                row += [K0 / K0i, rC.min(), rC.max(), out[0], out[3], out[4], out[5]]
            else:
                row += [np.nan] * 7
            print(txt, flush=True)
            rows.append(row)
    with open(os.path.join(ROOT, "results_raw", "gpu", "speed_dyn.csv"), "w") as fh:
        fh.write("V_m_s,derivatives,h0_m,K0_over_p_m,K10_over_p_m,C2_over_p_ms,C5_over_p_ms,C10_over_p_ms,C20_over_p_ms,C40_over_p_ms,"
                 "K0_3D_over_ROM,C_ratio_min,C_ratio_max,widening_pct_10kPa,widening_pct_1atm,Kp_lo_1atm_kV_m,Kp_hi_1atm_kV_m\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]}," + ",".join(f"{v:.6g}" for v in r[2:]) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "rom":
        run_rom(float(sys.argv[2]))
    else:
        analyse(float(sys.argv[1]) if len(sys.argv) > 1 else None)
