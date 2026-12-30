"""Effect of the mesh level of the 3D air derivatives on the stable range of the proportional gain.

Same calibration and stability computation as the manuscript (manuscript/figure_code/make_figs.py:
ROM tables at four pressures, stiffness shifted by the 3D - ROM difference, damping scaled by the
3D / ROM ratio, rigid guideway, Kd = 20 kV s/m), with the 3D derivatives of the GPU runs of every
level present and with the damping extrapolated to zero cell size:
  - with the observed order of each frequency (three finest levels),
  - with one common order for all frequencies (least squares over the three finest levels),
  - with the assumed orders 1 and 2 from the two coarsest levels, as in the manuscript.

  python code/gpu/stability_levels.py        writes results_raw/gpu/stability_levels.csv
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "manuscript", "figure_code"))
import summary_levels as sl                      # noqa: E402
import make_figs as mf                           # noqa: E402

K0ROM = -4.4356                                  # inviscid ROM, same start and window as the 3D runs


def common_order(h, C):
    """One order p for all frequencies: C_i(h) = C0_i + a_i h^p, least squares in (C0_i, a_i) for each p."""
    from scipy.optimize import minimize_scalar
    h = np.asarray(h, float)

    def fit(p):
        X = np.stack([np.ones_like(h), h ** p], 1)
        coef, res = [], 0.0
        for c in C.T:
            b = np.linalg.lstsq(X, c, rcond=None)[0]
            res += np.sum((X @ b - c) ** 2 / c.mean() ** 2)
            coef.append(b)
        return res, np.array(coef)

    r = minimize_scalar(lambda p: fit(p)[0], bounds=(0.3, 4.0), method="bounded")
    return r.x, fit(r.x)[1][:, 0]


def main():
    lv = [l for l in sl.LEVELS if sl.have_dyn(l)]
    print(f"fit of the forced-heave runs: {sl.FIT}")
    D = {l: sl.dynamic_level(l) for l in lv}
    S = {l: sl.static_level(l) for l in sl.LEVELS if sl.have(l, "euler_zp5") and sl.have(l, "euler_zm5")}
    h = np.array([D[l][3] for l in lv])
    f = D[lv[0]][0]
    K = np.array([D[l][1] for l in lv])          # levels x frequencies
    C = np.array([D[l][2] for l in lv])
    T3, _ = mf.res3d()
    KROM, CROM = T3["coarse"]["KROM"], T3["coarse"]["CROM"]
    tab, _ = mf.calibrated_tables()

    damp = {l: C[i] for i, l in enumerate(lv)}
    stat = {l: S[l]["K"] for l in lv}
    kdyn = {l: K[i] for i, l in enumerate(lv)}
    fin = lv[-1]
    if len(lv) >= 3:
        ex = np.array([sl.richardson(h, C[:, i]) for i in range(len(f))])
        damp["extrap. (observed order per frequency)"] = ex[:, 1]
        p_c, c0 = common_order(h[-3:], C[-3:])
        damp[f"extrap. (common order {p_c:.2f})"] = c0
        print("observed order of the damping per frequency:", np.round(ex[:, 0], 2).tolist(), f"; common order {p_c:.2f}")
    if len(lv) >= 2:
        r = h[0] / h[1]
        damp["extrap. from the two coarsest levels, order 2 (manuscript)"] = C[1] + (C[1] - C[0]) / (r ** 2 - 1)
        damp["extrap. from the two coarsest levels, order 1 (manuscript)"] = C[1] + (C[1] - C[0]) / (r - 1)

    lo0, hi0 = mf.stable_range()
    W0 = hi0 - lo0
    pp = [1e3, 1e4, 10 ** 4.5, 10 ** 4.75, mf.PATM]
    rows = []
    print(f"\nstable Kp range without air: {lo0 / 1e3:.1f}-{hi0 / 1e3:.1f} kV/m")
    print(f"{'3D derivatives from':58s} {'C/C_ROM':>11s} " + " ".join(f"{p:>9.0f}" for p in pp) + "   range at 1 atm (kV/m)")
    cases = [("ROM, no 3D correction", np.zeros(10), np.ones(10))]
    for name, Cx in damp.items():
        base = name if name in lv else (lv[1] if "manuscript" in name else fin)   # level of the stiffness
        dK = np.r_[stat[base] - K0ROM, kdyn[base] - KROM]
        rC = Cx / CROM
        cases.append((name, dK, np.r_[rC[0], rC]))
    for name, dK, rC in cases:
        out, rng = [], None
        for p in pp:
            Hi, Ha = mf.H_tables(*mf.tables_at(tab, p, (dK, rC)), p)
            lo, hi = mf.stable_range(None, Hi, Ha)
            out.append(100 * ((hi - lo) / W0 - 1))
            rng = (lo, hi)
        ratio = f"{rC[1:].min():.2f}-{rC[1:].max():.2f}"
        print(f"{name:58s} {ratio:>11s} " + " ".join(f"{v:9.2f}" for v in out) + f"   {rng[0] / 1e3:.1f}-{rng[1] / 1e3:.1f}", flush=True)
        rows.append([name, rC[1:].min(), rC[1:].max()] + out + [rng[0] / 1e3, rng[1] / 1e3])
    with open(os.path.join(ROOT, "results_raw", "gpu", "stability_levels.csv" if sl.FIT == "late" else "stability_levels_paper_fit.csv"), "w") as fh:
        fh.write("derivatives,C_ratio_min,C_ratio_max," + ",".join(f"widening_pct_p{p:.0f}" for p in pp) + ",Kp_lo_1atm_kV_m,Kp_hi_1atm_kV_m\n")
        for r_ in rows:
            fh.write('"' + r_[0] + '",' + ",".join(f"{v:.6g}" for v in r_[1:]) + "\n")


if __name__ == "__main__":
    main()
