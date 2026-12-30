"""
ROM sweep over blockage ratio and eccentricity (18 Dec 2026).

Checks that the main conclusion (the identified air forces widen the stable Kp range,
so levitation stability sets no vacuum requirement) is not specific to beta = 0.5,
e0 = 0.138 m.

Geometries: beta = 0.3, 0.4, 0.6 with the top gap kept at 0.2 m (the pod hangs at the
same clearance below the rail), and beta = 0.5 with e0 = 0, 0.069 and 0.20 m. The base
case (beta = 0.5, e0 = 0.138 m) is rerun as a check of the pipeline against Table 6.
Each geometry: static pairs at +/-5 mm and forced heave (nine sines, as in
run_batches.py) at 100 Pa, 10 kPa and 1 atm, friction on, free cross-flow, 300 m/s.

Usage
  python code/rom_param_sweep.py run <tag>     # one geometry, about 50 min on one core
  python code/rom_param_sweep.py analyse       # tables/rom_sweep_beta_e0.csv
"""
import os
import sys
import pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hyperloop_tube_ems.aero_rom as ar          # noqa: E402
import hyperloop_tube_ems.run_batches as rb       # noqa: E402
import hyperloop_tube_ems.ems_coupling as ec      # noqa: E402

R = 1.1554
GAP = 0.2
OUT = os.path.join(ROOT, "results_raw", "sweep")
PRESSURES = (100.0, 1.0e4, 101325.0)
T_STATIC, T_AVG = 0.8, (0.6, 0.8)            # as in the notebook (static_table)


def e0_for_gap(beta, gap=GAP):
    return R - R * np.sqrt(beta) - gap


GEOS = {
    "b03": (0.3, e0_for_gap(0.3)),
    "b04": (0.4, e0_for_gap(0.4)),
    "b05": (0.5, 0.138),                    # base case of the paper
    "b06": (0.6, e0_for_gap(0.6)),
    "e000": (0.5, 0.0),
    "e069": (0.5, 0.069),
    "e200": (0.5, 0.20),
}


def run(tag):
    beta, e0 = GEOS[tag]
    geo = ar.PodTube(beta=beta, e0=e0)
    os.makedirs(OUT, exist_ok=True)
    print(f"{tag}: beta = {beta}, e0 = {e0:.4f} m, top gap = {geo.top_gap:.4f} m", flush=True)
    names, cfgs = [], []
    for p in PRESSURES:
        for s in (+1, -1):
            names.append(f"p={p:g} z={'+' if s > 0 else '-'}d")
            cfgs.append(dict(geo=geo, zs=s * rb.DELTA, p=p, friction=True, cross_flow="full"))
    out = ar.BatchSolver(cfgs).run(T_STATIC)
    out.update(names=names, p_inf=np.array([c["p"] for c in cfgs]), beta=beta, e0=e0)
    pickle.dump(out, open(os.path.join(OUT, f"{tag}_static.pkl"), "wb"))
    print(f"{tag}: static done, {out['nstep']} steps", flush=True)

    mot = dict(t0=rb.T0, ramp=rb.RAMP, freqs=rb.FREQS, amps=np.full(rb.FREQS.size, rb.AMP),
               phases=rb.schroeder_phases(rb.FREQS.size))
    names, cfgs = [], []
    for p in PRESSURES:
        names += [f"p={p:g} ref", f"p={p:g} osc"]
        cfgs += [dict(geo=geo, p=p, friction=True, cross_flow="full"),
                 dict(geo=geo, p=p, friction=True, cross_flow="full", motion=mot)]
    out = ar.BatchSolver(cfgs).run(rb.T_END)
    out.update(names=names, p_inf=np.array([c["p"] for c in cfgs]), beta=beta, e0=e0)
    pickle.dump(out, open(os.path.join(OUT, f"{tag}_dynamic.pkl"), "wb"))
    print(f"{tag}: dynamic done, {out['nstep']} steps", flush=True)


# ---------------------------------------------------------------- stability width
from scipy.interpolate import PchipInterpolator   # noqa: E402

_G = np.load(os.path.join(ROOT, "results_raw", "Gdata.npz"))
OM, S_ARC = _G["Om"], _G["s_arc"]


def stable_width(Hi=None, Ha=None, Kd=20e3, kp=np.linspace(0, 160e3, 1601)):
    """Stable Kp interval on a rigid guideway at Kd (as in the notebook, grid 0.1 kV/m)."""
    Gi = np.zeros_like(OM, complex)
    Ga = np.zeros_like(S_ARC, complex)
    KP, KD = np.meshgrid(kp, [Kd])
    n = ec.count_unstable(KP, KD, OM, Gi, S_ARC, Ga, Hi, Ha)[0]
    st = kp[n == 0]
    return (st.min(), st.max(), st.max() - st.min()) if st.size else (np.nan, np.nan, 0.0)


def H_from_tables(om_t, Kp, Cp, p):
    """As in the notebook: pchip in frequency, added-mass extrapolation above the last point."""
    w_max = om_t[-1]
    ma = -(Kp[-1] - Kp[0]) / w_max ** 2
    fK, fC = PchipInterpolator(om_t, Kp), PchipInterpolator(om_t, Cp)
    Kw = np.where(OM <= w_max, fK(np.minimum(OM, w_max)), Kp[0] - ma * OM ** 2)
    Cw = np.where(OM <= w_max, fC(np.minimum(OM, w_max)), Cp[-1])
    Hi = p * (-Kw - 1j * OM * Cw)
    Ha = p * (-Kp[0] - Cp[-1] * S_ARC - ma * S_ARC ** 2)
    return Hi, Ha


def widening(K0_per_p, f, K_per_p, C_per_p, p, W0):
    om_t = np.r_[0.0, 2 * np.pi * np.asarray(f)]
    Kp = np.r_[K0_per_p, K_per_p]
    Cp = np.r_[C_per_p[0], C_per_p]
    Hi, Ha = H_from_tables(om_t, Kp, Cp, p)
    lo, hi, W = stable_width(Hi, Ha)
    return W / W0 - 1.0, lo, hi


def _read_csv(fn):
    import csv
    with open(fn, newline="") as f:
        return list(csv.DictReader(f))


def analyse():
    import csv
    W0 = stable_width()[2]
    # check of the pipeline with the published base tables (Table 6, ROM column)
    dyn = _read_csv(os.path.join(ROOT, "tables", "aero_dynamic_derivatives.csv"))
    sta = _read_csv(os.path.join(ROOT, "tables", "aero_static_stiffness.csv"))
    for p, case in ((1e4, "viscous full p=10000"), (101325.0, "viscous full p=101325")):
        d = sorted((r for r in dyn if r["case"] == case), key=lambda r: float(r["f_Hz"]))
        K0 = float(next(r for r in sta if r["case"] == case)["K_over_p_m"])
        f = np.array([float(r["f_Hz"]) for r in d])
        w, lo, hi = widening(K0, f, np.array([float(r["K_over_p"]) for r in d]),
                             np.array([float(r["C_over_p"]) for r in d]), p, W0)
        print(f"check, published base tables, p = {p:g} Pa: widening {100 * w:.2f}%  ({lo / 1e3:.1f}-{hi / 1e3:.1f} kV/m)")

    rows = []
    for tag in GEOS:
        fs, fd = (os.path.join(OUT, f"{tag}_{k}.pkl") for k in ("static", "dynamic"))
        if not (os.path.exists(fs) and os.path.exists(fd)):
            print(f"{tag}: missing results")
            continue
        S, D = pickle.load(open(fs, "rb")), pickle.load(open(fd, "rb"))
        beta, e0 = S["beta"], S["e0"]
        t = S["t"]
        m = (t > T_AVG[0]) & (t <= T_AVG[1])
        m2 = (t > 0.4) & (t <= 0.6)
        for i, p in enumerate(PRESSURES):
            b = 2 * i
            K = -(S["Fz"][m, b].mean() - S["Fz"][m, b + 1].mean()) / (2 * rb.DELTA)
            K_early = -(S["Fz"][m2, b].mean() - S["Fz"][m2, b + 1].mean()) / (2 * rb.DELTA)
            H = ar.identify(D["t"], D["Fz"][:, b + 1], D["Fz"][:, b], D["z"][:, b + 1], rb.FREQS, rb.T_FIT)
            om = 2 * np.pi * rb.FREQS
            Kd_p, Cd_p = -H.real / p, -H.imag / om / p
            w, lo, hi = widening(K / p, rb.FREQS, Kd_p, Cd_p, p, W0)
            i9 = np.argmin(abs(rb.FREQS - 10.0))
            rows.append(dict(tag=tag, beta=beta, e0_m=e0, top_gap_m=R - R * np.sqrt(beta) - e0, p_Pa=p,
                             K0_over_p_m=K / p, drift_K=(K - K_early) / abs(K),
                             K10_over_p_m=Kd_p[i9], C10_over_p_ms=Cd_p[i9],
                             C_min_over_p=Cd_p.min(), C_max_over_p=Cd_p.max(),
                             widening_pct=100 * w, Kp_lo_kV=lo / 1e3, Kp_hi_kV=hi / 1e3))
    if not rows:
        return
    fn = os.path.join(ROOT, "tables", "rom_sweep_beta_e0.csv")
    with open(fn, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0]))
        wri.writeheader()
        wri.writerows(rows)
    keys = list(rows[0])
    print("  ".join(f"{k:>12s}" for k in keys))
    for r in rows:
        print("  ".join(f"{v:>12s}" if isinstance(v, str) else f"{v:12.4g}" for v in r.values()))
    print("wrote", fn)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyse()
