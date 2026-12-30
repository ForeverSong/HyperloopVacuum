"""Fig. 5: stability of the EMS vehicle without air (30 Dec 2026, design system of manuscript/polish/design_system.md).

(a) stable gains at 300 m/s, all guideway models on one gain plane; (b) corner of that plane at 500 m/s, above the
n = 2 critical speed; (c) smallest stable K_d at K_p = 40 kV/m against speed.

Data, as in make_figs.fig_maps: results_raw/maps.npz, results_raw/Gdata.npz, results_raw/figcache/maps_kd20.pkl,
maps_v500_zoom.pkl and waves.pkl, tables/min_derivative_gain_vs_speed.csv and ..._spread.csv.
The boundaries are not contours of the stored root counts, which have the steps of their grid, but the curves on which
the characteristic equation has a root s = i Om (ems_coupling.d_curve with the stored receptances). Every run compares
the regions they enclose with the stored counts, point by point, and stops if they differ away from the boundary.

Run:  python manuscript/figure_code/figs_v2/fig5_ems_stability.py     (HL_OUT_DIR: output folder)
"""
import os
import sys

import numpy as np
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import hlstyle as hs                                                       # noqa: E402
import make_figs as mf                                                     # noqa: E402

KP_MAX, KD_MAX = 110.0, 60.0
ZOOM = (8.0, 26.0, 0.0, 4.0)                                               # window of (b), as the former inset


def flutter_curve(key=None, kp_end=KP_MAX):
    """(Kp, Kd) in kV/m, kV s/m on which chi(i Om) = 0, from Kd = 0 up to the first point beyond kp_end."""
    import hyperloop_tube_ems.ems_coupling as ec
    d = mf.gdata()
    Om = d["Om"]
    G = d[key + "_Gi"] if key else np.zeros_like(Om, complex)
    kp, kd = ec.d_curve(Om, G, np.zeros_like(Om))
    kp, kd = kp / 1e3, kd / 1e3
    n = int(np.argmax((kp > kp_end) | (kd > 1.05 * KD_MAX))) + 1
    return kp[:n], kd[:n]


def stable_polygon(kp, kd, top=2 * KD_MAX):
    """Region above the flutter curve and to the right of the divergence boundary (the start of the curve)."""
    return np.r_[[[kp[0], top], [kp[0], 0.0]], np.c_[kp, kd], [[kp[-1], top]]]


def verify(name, poly, kp, kd, stable):
    """Compare a region with the stored root counts; grid points within one cell of the boundary are exempt."""
    KP, KD = np.meshgrid(kp, kd)
    m = KD > 0
    inside = Path(poly).contains_points(np.c_[KP.ravel(), KD.ravel()]).reshape(KP.shape)
    bad = (inside != stable) & m
    s = np.pad(stable, 1, mode="edge")
    flat = np.ones_like(stable)
    for i in (0, 1, 2):
        for j in (0, 1, 2):
            flat &= s[i:i + stable.shape[0], j:j + stable.shape[1]] == stable
    far = int((bad & flat).sum())
    print(f"  {name}: {int(bad.sum())} of {bad.size} grid points differ from the stored counts, {far} of them away "
          f"from the boundary; stable fraction {stable.mean():.3f}")
    if far:
        raise ValueError(f"{name}: the boundary curve does not enclose the stored stable region")


def draw():
    mp = np.load(os.path.join(mf.RAW, "maps.npz"))
    kpg, kdg = mp["kp_ax"] / 1e3, mp["kd_ax"] / 1e3
    keys = dict(rigid=None, beam="beam_V300", atm="shell_V300_1atm", vac="shell_V300", v500="shell_V500")
    cur = {k: flutter_curve(g) for k, g in keys.items()}
    print("boundary curves against the stored maps:")
    for k, g in keys.items():
        verify(g or "rigid", stable_polygon(*cur[k]), kpg, kdg, mp[g or "rigid"] == 0)
    kpf, kdf = np.arange(8.0, 26.001, 0.1) * 1e3, np.arange(0.0, 4.001, 0.05) * 1e3
    nf = mf.cached("maps_v500_zoom", lambda: mf.count_map(kpf, kdf, "shell_V500"))
    verify("shell_V500, window of (b)", stable_polygon(*cur["v500"]), kpf / 1e3, kdf / 1e3, nf == 0)
    rng = mf.cached("maps_kd20", lambda: {k: mf.stable_range(k) for k in (None, "beam_V300", "shell_V300",
                                                                          "shell_V300_1atm", "shell_V500")})
    print("stable Kp range at Kd = 20 kV s/m (kV/m):", {k: np.round(np.array(v) / 1e3, 1) for k, v in rng.items()})
    kp0 = cur["rigid"][0][0]

    fig = hs.figure(88)
    a = hs.axes(fig, 13, 10.5, 62, 71, kind="map")
    b = hs.axes(fig, 92.5, 62.5, 71, 19, kind="map")
    c = hs.axes(fig, 92.5, 10.5, 71, 37)

    # ------------------------------------------------------------- (a) gain plane at 300 m/s
    a.set_xlim(0, KP_MAX); a.set_ylim(0, KD_MAX)
    a.add_patch(Polygon(stable_polygon(*cur["vac"]), closed=True, fc=hs.F_STABLE, ec="none", zorder=0))
    a.plot(*cur["rigid"], **hs.ROLE["noair"])
    a.plot(*cur["beam"], **hs.ROLE["beam"])
    a.plot(*cur["atm"], **hs.ROLE["shell_var"])
    a.plot(*cur["vac"], **hs.ROLE["shell"])
    a.plot([kp0, kp0], [0, KD_MAX], **{**hs.ROLE["theory"], "zorder": 7})
    lo, hi_r = np.array(rng[None]) / 1e3
    hi_b, hi_s = rng["beam_V300"][1] / 1e3, rng["shell_V300"][1] / 1e3
    assert hi_s > 199.9                                                    # stable up to the end of the scan
    hs.range_bar(a, 20, lo, KP_MAX - 3.2, arrow=True)                      # the arrow head stops short of the tick at 20
    a.plot([hi_r, hi_b], [20, 20], ls="none", marker="|", ms=5.0, mec=hs.INK, mew=0.6, zorder=8)
    hs.label(a, hi_r, 20, f"rigid {hi_r:.1f}", fs=8, ha="right", va="bottom", dx=-2, dy=2.5)
    hs.label(a, hi_b, 20, f"beam {hi_b:.1f}", fs=8, va="top", dx=1, dy=-3)
    hs.value(a, 106.5, 20, f"shell >{hi_s:.0f} kV/m", ha="right", va="bottom", dy=2.5)
    hs.label(a, lo, 20, f"{lo:.1f}", fs=8, va="top", dx=2, dy=-3)
    hs.label(a, 34, 51, "stable on every\nguideway", ha="center")
    hs.label(a, 89, 28.6, "stable on\nthe shell only", ha="center")
    hs.label(a, 72, 5, "flutter", c=hs.TXT2, fs=8, ha="center")
    hs.label(a, kp0 / 2, 40, "divergence", c=hs.TXT2, fs=8, ha="center", rotation=90)
    hs.label(a, 88, 55.5, "rigid", ha="right")
    hs.label(a, 92, 40.5, "beam", c=hs.TXT2, ha="right")
    hs.label(a, 106.5, 13.8, "1 atm inside", c=hs.CSH, ha="right", va="center")
    hs.label(a, 106.5, 8.2, "shell, vacuum", c=hs.CSH, ha="right", va="center")
    a.add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0], ZOOM[3], fc="none", ec=hs.INK, lw=0.4, zorder=8,
                          clip_on=False))
    hs.label(a, ZOOM[1], 2.0, r"$(\mathit{b})$", fs=8, dx=2)
    a.xaxis.set_major_locator(MultipleLocator(20)); a.yaxis.set_major_locator(MultipleLocator(20))
    a.set_xlabel(r"Proportional gain $K_p$ (kV/m)"); a.set_ylabel(r"Derivative gain $K_d$ (kV s/m)")
    hs.title(a, "a", "Stable gains at 300 m/s")

    # ------------------------------------------------------------- (b) corner of the gain plane at 500 m/s
    b.set_xlim(*ZOOM[:2]); b.set_ylim(*ZOOM[2:])
    b.add_patch(Polygon(stable_polygon(*cur["v500"]), closed=True, fc=hs.F_STABLE, ec="none", zorder=0))
    b.plot(*cur["vac"], **{**hs.ROLE["shell_var"], "lw": hs.LW_FAM})
    b.plot(*cur["v500"], **hs.ROLE["shell"])
    b.plot([kp0, kp0], ZOOM[2:], **{**hs.ROLE["theory"], "zorder": 5})
    hs.label(b, 19.1, 3.35, "stable", ha="center")
    hs.label(b, 14.6, 3.2, "300 m/s", c=hs.CSH, fs=9, ha="center")
    hs.label(b, 25.4, 2.65, "500 m/s", c=hs.CSH, fs=9, ha="right", va="center")
    hs.label(b, 16.2, 1.1, "unstable at 500 m/s only", leader=(13.55, 1.86))
    hs.label(b, 10.0, 2.0, "divergence", c=hs.TXT2, fs=8, ha="center", rotation=90)
    b.xaxis.set_major_locator(MultipleLocator(4)); b.yaxis.set_major_locator(MultipleLocator(2))
    b.set_xlabel(r"$K_p$ (kV/m)"); b.set_ylabel(r"$K_d$ (kV s/m)")
    hs.title(b, "b", r"Corner of $(\mathit{a})$ at 500 m/s")
    j = np.argmin(np.where(cur["v500"][1] > 1.6, cur["v500"][0], np.inf))
    print(f"(b) pocket reaches Kp = {cur['v500'][0][j]:.2f} kV/m at Kd = {cur['v500'][1][j]:.2f} kV s/m; "
          f"divergence boundary {kp0:.2f} kV/m")

    # ------------------------------------------------------------- (c) smallest stable Kd at Kp = 40 kV/m
    _, col = mf.read_csv("min_derivative_gain_vs_speed.csv")
    _, col2 = mf.read_csv("min_derivative_gain_vs_speed_spread.csv")
    V, V2 = col("V"), col2("V")
    y = {k: col(n) / 1e3 for k, n in (("beam", "beam_Kdmin_Kp40k"), ("atm", "shell_1atm_Kdmin_Kp40k"),
                                      ("vac", "shell_vac_Kdmin_Kp40k"))}
    y20 = col2("shell_vac_local20m_Kdmin_Kp40k") / 1e3
    kd_rigid = (40e3 - 11.9e3) / (9.71 * 0.015 / 0.1) / 1e3                # as in fig_maps
    v_none = V[np.isnan(y["vac"])].min()                                   # first computed speed without a stable gain
    c.set_xlim(100, 700); c.set_ylim(0, 48)
    hs.band(c, 250, 333.3)
    hs.band(c, v_none, 700)
    c.plot([100, 700], [kd_rigid] * 2, **hs.ROLE["noair"])
    c.plot(V, y["beam"], **hs.ROLE["beam"])
    c.plot(V, y["atm"], **{**hs.ROLE["shell_var"], "zorder": 6.5})        # on top of the solid curves, below the discs
    c.plot(V2, y20, **{**hs.ROLE["shell"], "lw": hs.LW_FAM, "zorder": 5})
    c.plot(V, y["vac"], **{**hs.ROLE["shell"], "lw": 1.2})
    hs.dots(c, V2, y20, hs.CSH, ms=3.0, open=True, mew=0.7, zorder=5.5)
    hs.dots(c, V, y["vac"], hs.CSH, ms=3.0, mew=0.4)
    k3 = int(np.argmin(np.abs(V - 300)))
    hs.dots(c, 300, y["vac"][k3], hs.CSH, ms=hs.MS_KEY)
    hs.value(c, 300, y["vac"][k3], f"{y['vac'][k3]:.1f}", ha="right", va="center", dx=-6, dy=-6)
    hs.label(c, 120, kd_rigid, f"rigid {kd_rigid:.1f}", va="bottom", dy=2)
    hs.label(c, 479, y["beam"][V == 500][0], "beam", c=hs.TXT2, va="top", dy=-2)
    hs.label(c, 338, 12.3, "1 atm inside", c=hs.CSH, va="center")
    hs.label(c, 553, 27.5, "shell,\npoint load", c=hs.CSH, ha="right", va="center")
    hs.label(c, 685, 3.7, "20 m magnets", c=hs.CSH, ha="right")
    hs.label(c, 250, 42, "operating\nspeeds", c=hs.TXT2, fs=8, ha="right", va="top", dx=-3, dy=-1)  # wider than the band
    # the shell under the point load only: beam, rigid guideway and magnets over 20 m have stable gains in this band
    assert np.isnan(y["vac"][V >= v_none]).all() and np.isnan(y["atm"][V >= v_none]).all()
    hs.label(c, 0.5 * (v_none + 700) - 4, 32, "point load\nunstable", c=hs.TXT2, fs=8, ha="center", rotation=90)
    # critical speeds of the circumferential orders (Table 3)
    w = mf.cached("waves", mf.waves_data)
    for n in (2, 3, 4, 0):
        vc = float(w[f"n{n}_crit"][0])
        hs.dots(c, vc, 44.2, hs.INK, ms=3.6, marker="v")                  # triangles below the ticks of the frame
        hs.label(c, vc, 42.6, f"$n={n}$" if n == 2 else str(n), c=hs.INK, fs=8, ha="center", va="top", dy=-1)
    hs.label(c, float(w["n2_crit"][0]), 42.6, "critical speeds", c=hs.TXT2, fs=8, ha="center", va="top", dy=-10)
    c.xaxis.set_major_locator(MultipleLocator(100)); c.yaxis.set_major_locator(MultipleLocator(10))
    c.set_xlabel(r"Vehicle speed $V$ (m/s)"); c.set_ylabel(r"$K_d$ (kV s/m)")
    hs.title(c, "c", r"Smallest stable $K_d$")
    print("(c) at 300 m/s:", f"rigid {kd_rigid:.1f}", {k: round(float(v[k3]), 1) for k, v in y.items()},
          "20 m", round(float(y20[V2 == 300][0]), 1), "| no stable gain from", v_none, "m/s | critical speeds",
          {n: round(float(w[f"n{n}_crit"][0]), 1) for n in (2, 3, 4, 0)})
    hs.save(fig, "fig5_ems_stability", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
