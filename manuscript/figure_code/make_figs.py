"""Data figures of the manuscript in the common style of hlstyle.py (19 Dec 2026; four meshes since 24 Dec 2026).

Every plotted quantity is recomputed from the raw results on this machine:
  results_raw/maps.npz, Gdata.npz, static_*.pkl, dynamic_*.pkl, verif_*.pkl, rom_leaky_snaps.pkl,
  coupled/coupled_1atm_analysis.pkl; tables/*.csv; code/cfd3d/results_3d.txt and exports/ (OpenFOAM: surface
  pressures and flow fields on M1 and M2, the ROM columns of the forced-heave comparison);
  results_raw/gpu/levels_static.csv, levels_dynamic.csv, speed_sweep.csv and <level>/coupled_analysis.npz,
  cpl_kp*/coupled.npz (GPU runs of code/gpu on the four meshes M1-M4: Figs 11-13 and Tables 5-7).
Expensive intermediate results (dispersion curves, stable gain ranges, stability maps) are cached in
results_raw/figcache/ and recomputed when the cache file is deleted.

Run:  python manuscript/figure_code/make_figs.py [name ...]
      names: waves maps static dynrom surface origin dyn3d damp stab coupled pitch romver (default: all)
      (damp: origin of the heave damping, from results_raw/gpu/sections_<level>.csv; run
       python code/gpu/sections_levels.py first when a new level has finished)
The figures of the paper are drawn by "python make_figs.py v2" (modules in figs_v2/);
the older drawing functions in this file are kept for reference only.
"""
import os
import re
import sys
import csv
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, LogLocator, MultipleLocator

import hlstyle as hs
from hlstyle import C3D, C3DC, CROM, CQS, CNO, CBAND, PSEQ, PLAB, CSH, CBM, CN, DASH, DOT

ROOT = hs.ROOT
sys.path.insert(0, os.path.join(ROOT, "code"))
RAW = os.path.join(ROOT, "results_raw")
TAB = os.path.join(ROOT, "tables")
EXP = os.path.join(ROOT, "code", "cfd3d", "exports")
CACHE = os.path.join(RAW, "figcache")
os.makedirs(CACHE, exist_ok=True)

R, E0, LP, LN, LT = 1.1554, 0.138, 20.0, 2.5, 3.0
RP = R / np.sqrt(2.0)
PATM = 101325.0


def read_csv(name):
    with open(os.path.join(TAB, name)) as f:
        rows = list(csv.DictReader(f))
    def col(k):
        return np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
    return rows, col


def cached(name, fn):
    path = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    out = fn()
    pickle.dump(out, open(path, "wb"))
    return out


def rpod(x):
    x = np.asarray(x, float)
    r = np.where(x < LN, RP * np.sqrt(np.clip(1 - ((LN - x) / LN) ** 2, 0, 1)),
                 np.where(x > LP - LT, RP * np.sqrt(np.clip(1 - ((x - (LP - LT)) / LT) ** 2, 0, 1)), RP))
    return np.where((x < 0) | (x > LP), 0.0, r)


def log_f_axis(ax, ticks=(2, 5, 10, 20, 40)):
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def p_axis(ax, ticks=(10, 100, 1e3, 1e4, 1e5), labels=("10 Pa", "100 Pa", "1 kPa", "10 kPa", "100 kPa")):
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_formatter(NullFormatter())


_GD = {}


def gdata():
    if not _GD:
        _GD.update(dict(np.load(os.path.join(RAW, "Gdata.npz"))))
    return _GD


def count_map(kp, kd, key=None, Hi=None, Ha=None):
    """Number of unstable roots on the grid kp x kd (N/m...), argument principle of ems_coupling."""
    import hyperloop_tube_ems.ems_coupling as ec
    d = gdata()
    Om, s_arc = d["Om"], d["s_arc"]
    Gi = d[key + "_Gi"] if key else np.zeros_like(Om, complex)
    Ga = d[key + "_Ga"] if key else np.zeros_like(s_arc, complex)
    KP, KD = np.meshgrid(kp, kd)
    return ec.count_unstable(KP, KD, Om, Gi, s_arc, Ga, Hi, Ha)


def stable_range(key=None, Hi=None, Ha=None, Kd=20e3, kp=np.arange(0.0, 200.001e3, 100.0)):
    n = count_map(kp, [Kd], key, Hi, Ha)[0]
    st = kp[n == 0]
    return (st.min(), st.max()) if st.size else (np.nan, np.nan)


# =====================================================================================================
# Wave speeds of the tube
# =====================================================================================================
def waves_data():
    from hyperloop_tube_ems.shell import Tube
    EI, rA, kd, Es, rho_s = 25e9, 1400.0, 28e6, 210e9, 7850.0
    Rt = np.sqrt((EI / (Es * np.pi)) / (rA / (2 * np.pi * rho_s)))      # equivalent tube, as in the paper
    ht = (rA / (2 * np.pi * rho_s)) / Rt
    tube = Tube(Rt, ht)
    pvac = PATM - 100.0
    lam = np.geomspace(0.25, 400, 900)
    kk = 2 * np.pi / lam
    out = dict(lam=lam, R=Rt, h=ht)
    for key, nn, p in (("n0", 0, pvac), ("n2", 2, pvac), ("n2atm", 2, 0.0), ("n3", 3, pvac), ("n4", 4, pvac)):
        w, _ = tube.branches(nn, kk, p)
        c = w / kk[:, None]
        out[key] = c[:, 0] if nn else np.nanmin(c[:, :2], axis=1)
        cc, kc, fc = tube.crit_speed(nn, p)
        out[key + "_crit"] = (cc, 2 * np.pi / kc)
    out["beam"] = np.sqrt(EI * kk ** 2 / rA + kd / (rA * kk ** 2))
    out["beam_crit"] = ((4 * kd * EI / rA ** 2) ** 0.25, 2 * np.pi / (kd / EI) ** 0.25)
    out["c0"] = np.sqrt(1.4 * 287.05 * 293.15)
    print("critical speeds:", {k: round(float(v[0]), 1) for k, v in out.items() if k.endswith("_crit")})
    return out


def fig_waves():
    d = cached("waves", waves_data)
    _, col = read_csv("critical_speed_vs_wall_thickness.csv")
    fig = hs.figure(74)
    a = hs.axes(fig, 14, 10, 66, 48)
    b = hs.axes(fig, 97, 10, 66, 48)
    for ax in (a, b):
        ax.axhspan(250, 333.3, color="#d9dee5", lw=0, zorder=-5)
        ax.axhline(d["c0"], color=C3D, lw=0.9, ls=DASH, zorder=1)
    # (a) phase velocity of the lowest branch
    lam = d["lam"]
    sty = (("beam", CBM, 1.8, "-"), ("n0", CN[0], 1.6, "-"), ("n4", CN[4], 1.6, "-"), ("n3", CN[3], 1.6, "-"),
           ("n2atm", CSH, 1.3, DASH), ("n2", CSH, 2.2, "-"))
    for key, c, lw, ls in sty:
        a.plot(lam, d[key], color=c, lw=lw, ls=ls, zorder=3)
    for key, c in (("beam", CBM), ("n0", CN[0]), ("n4", CN[4]), ("n3", CN[3]), ("n2", CSH)):
        cc, lc = d[key + "_crit"]
        hs.sphere(a, lc, cc, c, ms=6.5)
    a.set_xscale("log"); a.set_xlim(0.25, 400); a.set_ylim(200, 1500)
    a.set_xticks([1, 10, 100]); a.set_xticklabels(["1", "10", "100"])
    a.set_xlabel("Wavelength (m)"); a.set_ylabel("Phase velocity (m/s)")
    for key, c, dx, dy in (("beam", CBM, 13, -7), ("n0", CN[0], -2, -13), ("n4", CN[4], -9, -12),
                           ("n3", CN[3], 8, -11), ("n2", CSH, 2, -13)):
        cc, lc = d[key + "_crit"]
        a.annotate(f"{cc:.0f}", xy=(lc, cc), xytext=(dx, dy), textcoords="offset points", ha="center",
                   va="center", fontsize=9, color=c, fontweight="bold")
    a.text(0.3, 292, "operating speeds", fontsize=9, color="0.3", va="center")
    a.text(0.3, d["c0"] + 14, "speed of sound", fontsize=9, color=C3D, va="bottom")
    hs.title(a, "a", "lowest branch of each order")
    # (b) critical speed against wall thickness
    h = col("h_mm")
    hb = (PATM * 1.1554 ** 3 * 12 * (1 - 0.09) / (3 * 210e9)) ** (1 / 3) * 1e3
    b.axvspan(8, hb, fill=False, hatch="////", lw=0, ec="#c9a29d", zorder=-4)
    b.text(0.5 * (8 + hb), 900, "buckles under 1 atm", fontsize=9, color="0.3", ha="center", va="center",
           rotation=90, bbox=dict(fc="white", ec="none", pad=1.0))
    b.plot(h, col("c_beam_winkler"), color=CBM, lw=1.8)
    b.plot(h, col("c_tang"), color=CN[0], lw=1.6)
    b.plot(h, col("c_n3_vac"), color=CN[3], lw=1.6)
    b.plot(h, col("c_n2_novac"), color=CSH, lw=1.3, ls=DASH)
    b.plot(h, col("c_n2_vac"), color=CSH, lw=2.2)
    qp = col("quarter_power_pred")
    ok = np.isfinite(qp)
    hs.sphere(b, h[ok][::2], qp[ok][::2], "#f2c2b8", ms=5.0)
    b.axvline(24.57, color="0.35", lw=0.7, ls=DOT)
    b.text(25.2, 1480, "equivalent tube", fontsize=9, color="0.3", va="top")
    c2 = col("c_n2_vac")
    ok2 = np.isfinite(c2)
    hx = {cv: np.interp(cv, c2[ok2], h[ok2]) for cv in (333.3, 300.0)}
    for cv, x_ in hx.items():
        b.plot([x_, x_], [100, cv], color=CSH, lw=0.7, ls=DOT, zorder=2)
        hs.sphere(b, x_, cv, CSH, ms=5.5)
    b.annotate(f"333 m/s at {hx[333.3]:.1f} mm\n300 m/s at {hx[300.0]:.1f} mm", xy=(hx[333.3], 333.3),
               xytext=(27.5, 205), fontsize=9, color=CSH, fontweight="bold", va="center", linespacing=1.05,
               arrowprops=dict(arrowstyle="-", lw=0.6, color=CSH, shrinkB=4))
    b.set_xlim(8, 45); b.set_ylim(100, 1500)
    b.xaxis.set_major_locator(MultipleLocator(10)); b.xaxis.set_minor_locator(MultipleLocator(2))
    b.set_xlabel(r"Wall thickness $h$ (mm), $R=1.155$ m"); b.set_ylabel("Critical speed (m/s)")
    hs.title(b, "b", "critical speed against wall thickness")
    hs.finish_axes(a, b)
    hd = [hs.line(CBM, 1.8), hs.line(CN[0], 1.6), hs.line(CN[3], 1.6), hs.line(CN[4], 1.6),
          hs.line(CSH, 2.2), hs.line(CSH, 1.3, DASH), hs.Sphere("#f2c2b8", 5.0)]
    lb = ["beam on supports", r"$n=0$", r"$n=3$", r"$n=4$", r"$n=2$, vacuum", r"$n=2$, 1 atm inside",
          "quarter-power law"]
    hs.legend_top(fig, hd, lb, 74, ncol=4, handlelength=1.9, columnspacing=1.0)
    hs.save(fig, "fig4_tube_wave_speeds")


# =====================================================================================================
# Stability maps without air
# =====================================================================================================
def fig_maps():
    mp = np.load(os.path.join(RAW, "maps.npz"))
    kp, kd = mp["kp_ax"] / 1e3, mp["kd_ax"] / 1e3
    _, col = read_csv("min_derivative_gain_vs_speed.csv")
    fig = hs.figure(115)
    pos = [(14, 69, 66, 40), (97, 69, 66, 40), (14, 10, 66, 40), (97, 10, 66, 40)]
    axs = [hs.axes(fig, *p) for p in pos]

    def region(ax, key, fc="#cfe0f3", ec=C3D, lw=1.8):
        st = (mp[key] == 0).astype(float)
        ax.contourf(kp, kd, st, levels=[0.5, 1.5], colors=[fc], zorder=1)
        ax.contour(kp, kd, st, levels=[0.5], colors=[ec], linewidths=lw, zorder=3)

    wedge = (mp["rigid"] == 0).astype(float)
    for ax, key, ttl in zip(axs[:3], ("beam_V300", "shell_V300", "shell_V500"),
                            ("beam, 300 m/s", "shell, vacuum, 300 m/s", "shell, vacuum, 500 m/s")):
        region(ax, key)
        ax.contour(kp, kd, wedge, levels=[0.5], colors=[CNO], linewidths=1.0, linestyles=[DOT], zorder=4)
        ax.set_xlim(0, 110); ax.set_ylim(0, 60)
        ax.set_xlabel(r"$K_p$ (kV/m)"); ax.set_ylabel(r"$K_d$ (kV s/m)")
        ax.xaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_major_locator(MultipleLocator(20))
        hs.title(ax, "abc"[axs.index(ax)], ttl)
    axs[1].contour(kp, kd, (mp["shell_V300_1atm"] == 0).astype(float), levels=[0.5], colors=[CSH],
                   linewidths=1.3, linestyles=[DASH], zorder=4)
    # stable Kp range at Kd = 20 kV s/m (argument principle on a 0.1 kV/m grid)
    rng = cached("maps_kd20", lambda: {k: stable_range(k) for k in (None, "beam_V300", "shell_V300",
                                                                      "shell_V300_1atm", "shell_V500")})
    print("stable Kp range at Kd = 20 kV s/m (kV/m):", {k: np.round(np.array(v) / 1e3, 1) for k, v in rng.items()})
    for ax, key in zip(axs[:3], ("beam_V300", "shell_V300", "shell_V500")):
        lo, hi = np.array(rng[key]) / 1e3
        top = min(hi, 110.0)
        ax.plot([lo, top], [20, 20], color=C3D, lw=0.9, zorder=5)
        hs.sphere(ax, lo, 20, C3D, ms=5.0)
        if hi <= 110:
            hs.sphere(ax, hi, 20, C3D, ms=5.0)
            s = f"{lo:.1f}\u2013{hi:.1f}"
        else:
            ax.annotate("", xy=(110, 20), xytext=(104, 20), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=C3D),
                        zorder=6)
            s = f"{lo:.1f}\u2013{hi:.0f}" if np.isfinite(hi) and hi < 199 else f"{lo:.1f} to >200"
        ax.text(0.97, 20 / 60 + 0.035, s + " kV/m", transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                color=C3D, fontweight="bold")
    lo0, hi0 = np.array(rng[None]) / 1e3
    axs[0].text(0.97, 0.05, f"rigid: {lo0:.1f}\u2013{hi0:.1f} kV/m", transform=axs[0].transAxes, ha="right",
                va="bottom", fontsize=9, color=CNO)
    axs[0].text(30, 48, "stable", fontsize=10, color=C3D)
    axs[0].text(74, 10, "flutter", fontsize=10, color="0.25", ha="center")
    axs[0].text(5.6, 40, "divergence", rotation=90, fontsize=10, color="0.25", va="center", ha="center")
    axs[0].text(47, 51, "rigid", fontsize=9, color=CNO, rotation=33, ha="center", va="bottom")
    axs[1].text(52, 48, "stable", fontsize=10, color=C3D)
    st1 = (mp["shell_V300_1atm"] == 0)
    j40 = int(np.argmin(np.abs(kp - 40.0)))
    kd40 = kd[int(np.argmax(st1[:, j40]))]           # lowest stable Kd at Kp = 40 kV/m, 1 atm inside
    axs[1].annotate("1 atm inside", xy=(40.0, kd40), xytext=(26, 33), fontsize=9, color=CSH, ha="left",
                    va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=CSH, shrinkA=1, shrinkB=0))
    axs[2].text(52, 48, "stable", fontsize=10, color=C3D)
    # (c) inset: the wave-induced instability next to Kp,min, on a fine grid
    kpf, kdf = np.arange(8.0, 26.001, 0.1) * 1e3, np.arange(0.0, 4.001, 0.05) * 1e3
    nf = cached("maps_v500_zoom", lambda: count_map(kpf, kdf, "shell_V500"))
    ins = axs[2].inset_axes([0.50, 0.05, 0.47, 0.27])
    stf = (nf == 0).astype(float)
    ins.contourf(kpf / 1e3, kdf / 1e3, stf, levels=[-0.5, 0.5, 1.5], colors=["#f3d2cd", "#cfe0f3"])
    ins.contour(kpf / 1e3, kdf / 1e3, stf, levels=[0.5], colors=[C3D], linewidths=1.0)
    ins.set_xlim(8, 26); ins.set_ylim(0, 4)
    ins.tick_params(labelsize=8, length=2, pad=1.5, which="both")
    ins.set_xticks([10, 15, 20, 25]); ins.set_yticks([0, 2, 4])
    ins.text(17, 1.0, "unstable", fontsize=8, color=CSH, va="center", ha="center")
    axs[2].indicate_inset_zoom(ins, edgecolor="0.35", lw=0.6)
    axs[2].text(30, 31, "wave-induced\ninstability (inset)", fontsize=9, color=CSH, ha="center", va="center",
                linespacing=1.0)
    # (d) smallest stable Kd at Kp = 40 kV/m
    ax = axs[3]
    V = col("V")
    hs.band_v(ax, 250, 333.3, c="#d9dee5")
    hs.hatch_v(ax, 587.5, 700)
    kd_rigid = (40e3 - 11.9e3) / (9.71 * 0.015 / 0.1) / 1e3
    ax.axhline(kd_rigid, color=CNO, lw=1.0, ls=DOT)
    for k, c, lw, ls in (("beam_Kdmin_Kp40k", CBM, 1.8, "-"), ("shell_1atm_Kdmin_Kp40k", CSH, 1.3, DASH),
                         ("shell_vac_Kdmin_Kp40k", CSH, 2.2, "-")):
        y = col(k) / 1e3
        ax.plot(V, y, color=c, lw=lw, ls=ls, zorder=3)
    for vv in (100, 300, 350, 550, 575):
        i = np.argmin(np.abs(V - vv))
        hs.sphere(ax, V[i], col("shell_vac_Kdmin_Kp40k")[i] / 1e3, CSH, ms=5.5)
    # magnets spread over 20 m, stations that control their own gaps (code/distributed_load.py scan)
    CSPR = CN[4]
    _, col2 = read_csv("min_derivative_gain_vs_speed_spread.csv")
    ax.plot(col2("V"), col2("shell_vac_local20m_Kdmin_Kp40k") / 1e3, color=CSPR, lw=1.5, zorder=4)
    print("fig5d: shell, vacuum, magnets over 20 m:", dict(zip(col2("V").astype(int).tolist(),
                                                               (col2("shell_vac_local20m_Kdmin_Kp40k") / 1e3).round(1).tolist())))
    ax.axvline(432, color=CSH, lw=0.7, ls=DOT)
    ax.text(438, 47, "$n=2$\ncritical", fontsize=9, color=CSH, va="top", linespacing=1.0)
    ax.text(291, 47, "operating", fontsize=9, color="0.3", ha="center", va="top")
    ax.text(645, 43.2, "point load:\nno stable\n$K_d\\leq 40$", fontsize=9, color=CSH, ha="center", va="center",
            linespacing=1.0, bbox=dict(fc="white", ec="none", pad=0.8))
    ax.legend([hs.line(CNO, 1.0, DOT), hs.line(CBM, 1.8), hs.line(CSH, 2.2), hs.line(CSH, 1.3, DASH),
               hs.line(CSPR, 1.5)],
              ["rigid", "beam", "shell, vacuum", "shell, 1 atm inside", "shell, 20 m magnets"],
              loc="center", bbox_to_anchor=(0.395, 0.615),
              ncol=2, fontsize=9, handlelength=1.5, columnspacing=0.7, handletextpad=0.5, frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.92, borderpad=0.25, labelspacing=0.3)
    ax.annotate("8.2 at 300 m/s", xy=(300, 8.2), xytext=(118, 3.0), fontsize=9, color=CSH, fontweight="bold",
                ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=CSH, shrinkB=4))
    ax.set_xlim(100, 700); ax.set_ylim(0, 50)
    ax.xaxis.set_major_locator(MultipleLocator(100)); ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel(r"Vehicle speed $V$ (m/s)"); ax.set_ylabel(r"Smallest stable $K_d$ (kV s/m)")
    hs.title(ax, "d", r"smallest stable $K_d$ at $K_p=40$ kV/m")
    hs.finish_axes(*axs)
    hs.save(fig, "fig5_ems_stability")


# =====================================================================================================
# Static heave stiffness of the air (ROM)
# =====================================================================================================
CBLK = "#1f8a7a"          # blocked cross-flow (restoring), teal
KDELTA = 2 * 7650 * 9.81 / 0.015
QS_KP = 0.5 * 300.0 ** 2 / (287.05 * 293.15) * 200.0      # |K_QS|/p = q/p * L W C'/H_g = 107 m


def static_data():
    rows, col = read_csv("aero_static_stiffness.csv")
    K = {r["case"]: float(r["K_over_p_m"]) for r in rows}
    d = pickle.load(open(os.path.join(RAW, "static_1.pkl"), "rb"))
    t, F = d["t"], d["Fz"]
    blk = {}
    for b in range(0, 8, 2):
        p = float(d["p_inf"][b])
        w = [-(F[(t > a) & (t <= a + 0.1), b].mean() - F[(t > a) & (t <= a + 0.1), b + 1].mean()) / 0.01 / p
             for a in (0.4, 0.5, 0.6, 0.7)]
        blk[p] = np.array(w)
    return K, blk


def fig_static():
    K, blk = static_data()
    P = np.array([10.0, 100.0, 1000.0, 10000.0, PATM])
    free = np.array([K["viscous full p=10"], K["viscous full p=100"], K["viscous full p=1000"],
                     K["viscous full p=10000"], K["viscous full p=101325"]])
    fig = hs.figure(76)
    a = hs.axes(fig, 14, 10, 57, 52)
    b = hs.axes(fig, 84, 10, 79, 52, minor=False)
    # (a) magnitude against pressure
    pp = np.geomspace(5, 2e5, 50)
    a.loglog(pp, QS_KP * pp, color=CQS, lw=1.6, ls=DASH, zorder=2)
    a.loglog(P, -free * P, color=CROM, lw=1.8, zorder=3)
    hs.sphere(a, P, -free * P, CROM, ms=6.5)
    Pb = np.array(sorted(blk))
    mb = np.array([blk[p].mean() for p in Pb])
    a.loglog(Pb, mb * Pb, color=CBLK, lw=1.8, zorder=3)
    for p in Pb:
        a.plot([p, p], [blk[p].min() * p, blk[p].max() * p], color=CBLK, lw=1.0, zorder=3)
        for v in (blk[p].min(), blk[p].max()):
            a.plot(p, v * p, marker="_", ms=6, mew=1.0, color=CBLK, zorder=3)
    hs.sphere(a, Pb, mb * Pb, CBLK, ms=6.5, marker="D")
    for v, s in ((KDELTA, r"$k_\Delta$ (magnet)"), (0.01 * KDELTA, r"$0.01\,k_\Delta$")):
        a.axhline(v, color=CNO, lw=0.9, ls=DOT, zorder=1)
        a.text(7, v * 1.35, s, fontsize=9, color=CNO, va="bottom")
    a.annotate("", xy=(PATM, -free[-1] * PATM * 1.15), xytext=(PATM, QS_KP * PATM / 1.15),
               arrowprops=dict(arrowstyle="-|>", lw=1.0, color=CROM))
    hs.note(a, 0.85 * PATM, 1.6e6, r"$\div$25", color=CROM, ha="right", coords="data", fs=10)
    hs.note(a, 140, 160, r"$4.4\times10^{-5}\,k_\Delta$", color=CROM, coords="data", fs=9, va="top")
    a.set_xlim(5, 2e5); a.set_ylim(10, 5e7)
    p_axis(a, ticks=(10, 100, 1e3, 1e4, 1e5), labels=("10", "$10^2$", "$10^3$", "$10^4$", "$10^5$"))
    a.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    a.set_xlabel("Tube pressure $p$ (Pa)"); a.set_ylabel("$|K|$ (N/m)")
    hs.title(a, "a", "magnitude against tube pressure")
    # (b) K/p as gradient bars
    groups = [("10 Pa", free[0], None), ("100 Pa", free[1], blk[100.0]), ("1 kPa", free[2], blk[1000.0]),
              ("10 kPa", free[3], blk[10000.0]), ("1 atm", free[4], blk[PATM])]
    w = 0.36
    b.axhline(0, color="0.25", lw=0.8, zorder=2)
    for i, (lab, kf, kb) in enumerate(groups):
        hs.gbar(b, i - w / 2, kf, w, CROM, fmt="{:.2f}", fs=9)
        if kb is not None:
            hs.gbar(b, i + w / 2, kb.mean(), w, CBLK, label=False)
            b.plot([i + w / 2] * 2, [kb.min(), kb.max()], color=shade_dark(CBLK), lw=0.9, zorder=5)
            for v in (kb.min(), kb.max()):
                b.plot(i + w / 2, v, marker="_", ms=5, mew=0.9, color=shade_dark(CBLK), zorder=5)
            b.text(i + w / 2, kb.max() + 0.8, f"+{kb.mean():.1f}", ha="center", va="bottom", fontsize=9)
    xi = len(groups) + 0.45
    b.axvline(len(groups) - 0.32, color="0.6", lw=0.6, ls=DOT)
    for k, (lab, v, c) in enumerate((("inviscid", K["inviscid full"], hs.shade(CROM, 0.35)),
                                     ("concentric", K["concentric inviscid full"], hs.shade(CROM, 0.6)))):
        hs.gbar(b, xi + k * 1.2, v, 0.5, c, fmt="{:.2f}", fs=9)
    b.text(xi + 0.6, 29.5, "100 Pa,\ninviscid", ha="center", va="top", fontsize=9, color="0.3", linespacing=1.0)
    b.set_xticks(list(range(len(groups))) + [xi, xi + 1.2])
    b.set_xticklabels([g[0] for g in groups] + ["offset", "centred"], fontsize=9)
    b.tick_params(axis="x", which="both", top=False, length=0)
    b.set_xlim(-0.95, xi + 1.75); b.set_ylim(-17, 31)
    b.yaxis.set_major_locator(MultipleLocator(10)); b.yaxis.set_minor_locator(MultipleLocator(2))
    b.set_ylabel("$K/p$ (m)")
    b.text(2.6, -14.6, "quasi-steady: $-107$ m (off scale)", fontsize=9, color="0.3", ha="center",
           va="center")
    b.text(-0.85, 22.0, r"$\uparrow$ restoring", fontsize=9, color=CBLK, ha="left", va="center")
    b.text(-0.85, -10.2, r"$\downarrow$ destabilising", fontsize=9, color=CROM, ha="left", va="center")
    hs.title(b, "b", "stiffness per unit tube pressure")
    hs.finish_axes(a, b)
    hd = [hs.Sphere(CROM, 6.0, line=CROM), hs.Sphere(CBLK, 6.0, line=CBLK, marker="D"), hs.line(CQS, 1.6, DASH)]
    lb = ["free cross-flow", "blocked cross-flow (bars: four time windows)", "quasi-steady estimate"]
    hs.legend_top(fig, hd, lb, 76, ncol=3)
    hs.save(fig, "fig6_static_aero_stiffness")


def shade_dark(c):
    return hs.shade(c, -0.45)


# =====================================================================================================
# Frequency-dependent derivatives (ROM)
# =====================================================================================================
def dyn_tables():
    rows, _ = read_csv("aero_dynamic_derivatives.csv")
    Ks, _ = static_data()
    out = {}
    stat = {"viscous full p=100": Ks["viscous full p=100"], "viscous full p=1000": Ks["viscous full p=1000"],
            "viscous full p=10000": Ks["viscous full p=10000"], "viscous full p=101325": Ks["viscous full p=101325"],
            "inviscid full": Ks["inviscid full"]}
    for case, k0 in stat.items():
        r = [x for x in rows if x["case"] == case]
        f = np.array([float(x["f_Hz"]) for x in r])
        o = np.argsort(f)
        out[case] = dict(f=f[o], K=np.array([float(x["K_over_p"]) for x in r])[o],
                         C=np.array([float(x["C_over_p"]) for x in r])[o], K0=k0)
    return out


def potential_added_mass_per_p():
    from hyperloop_tube_ems.aero_rom import PodTube
    g = PodTube(beta=0.5)
    xx = np.linspace(0, g.L, 4001)
    rr = g.radius(xx)
    return 1.0 / (287.05 * 293.15) * np.trapezoid(np.pi * rr ** 2 * (g.R ** 2 + rr ** 2) / (g.R ** 2 - rr ** 2), xx)


def fig_dynrom():
    T = dyn_tables()
    ma_pot = potential_added_mass_per_p()
    cases = (("viscous full p=100", 100.0), ("viscous full p=1000", 1000.0), ("viscous full p=10000", 10000.0),
             ("viscous full p=101325", PATM))
    ma_id = [-(T[c]["K"][2] - T[c]["K0"]) / (2 * np.pi * 5.0) ** 2 for c, _ in cases]
    print(f"added mass per Pa: potential {ma_pot:.3e}, identified at 5 Hz {min(ma_id):.3e}-{max(ma_id):.3e}")
    fig = hs.figure(76)
    a = hs.axes(fig, 14, 10, 66, 52)
    b = hs.axes(fig, 97, 10, 66, 52)
    ff = np.linspace(0, 40, 200)
    a.plot(ff, T["viscous full p=100"]["K0"] - ma_pot * (2 * np.pi * ff) ** 2, color=CNO, lw=1.0, ls=DOT, zorder=2)
    for c, p in cases:
        d = T[c]
        f, Kk = np.r_[0.0, d["f"]], np.r_[d["K0"], d["K"]]
        a.plot(f, Kk, color=PSEQ[p], lw=1.3, zorder=3)
        hs.sphere(a, f, Kk, PSEQ[p], ms=5.5)
        b.plot(d["f"], d["C"], color=PSEQ[p], lw=1.3, zorder=3)
        hs.sphere(b, d["f"], d["C"], PSEQ[p], ms=5.5)
    di = T["inviscid full"]
    a.plot(np.r_[0.0, di["f"]], np.r_[di["K0"], di["K"]], color=CQS, lw=1.3, ls=DASH, zorder=4)
    b.plot(di["f"], di["C"], color=CQS, lw=1.3, ls=DASH, zorder=4)
    a.set_xlim(-1, 41); a.set_ylim(-180, 5)
    a.xaxis.set_major_locator(MultipleLocator(10)); a.yaxis.set_major_locator(MultipleLocator(40))
    a.set_xlabel("Frequency (Hz)"); a.set_ylabel("$K/p$ (m)")
    a.text(35, -42, "potential\nflow", fontsize=9, color=CNO, ha="center", va="bottom", linespacing=1.0)
    hs.note(a, 0.04, 0.36, "added mass at 5 Hz:", fs=9, va="center")
    hs.note(a, 0.04, 0.27, rf"${min(ma_id) * 1e3:.2f}$" + "\u2013" + rf"${max(ma_id) * 1e3:.2f}\times10^{{-3}}$ kg/Pa",
            fs=9, va="center", bold=False)
    hs.note(a, 0.04, 0.18, rf"potential flow ${ma_pot * 1e3:.2f}\times10^{{-3}}$", color=CNO, fs=9, va="center",
            bold=False)
    hs.title(a, "a", "stiffness")
    # (b) damping
    b.axhspan(-0.08, 0, color="#f6dcd6", lw=0, zorder=-5)
    b.axhline(0, color="0.25", lw=0.8, zorder=2)
    Cqs = -0.5 / (287.05 * 293.15) * 300.0 * (2 * 4000.0 / (1.204 * 300.0))
    b.axhline(Cqs, color=CQS, lw=1.6, ls=DASH, zorder=2)
    b.text(20, Cqs - 0.006, "quasi-steady (galloping) estimate", fontsize=9, color="0.3", ha="center", va="top")
    b.text(39.5, -0.003, "energy fed into the heave", fontsize=9, color=CSH, ha="right", va="top")
    b.text(39.5, 0.004, "energy removed", fontsize=9, color=C3D, ha="right", va="bottom")
    lo = min(T[c]["C"][T[c]["f"] <= 14].min() for c, _ in cases)
    hi = max(T[c]["C"][T[c]["f"] <= 14].max() for c, _ in cases)
    hs.note(b, 0.04, 0.62, f"{lo:.3f}\u2013{hi:.3f} m s\nat 2\u201314 Hz", fs=9, linespacing=1.1)
    b.set_xlim(-1, 41); b.set_ylim(-0.065, 0.23)
    b.xaxis.set_major_locator(MultipleLocator(10)); b.yaxis.set_major_locator(MultipleLocator(0.05))
    b.set_xlabel("Frequency (Hz)"); b.set_ylabel("$C_a/p$ (m s)")
    hs.title(b, "b", "damping")
    hs.finish_axes(a, b)
    hd = [hs.Sphere(PSEQ[p], 5.5, line=PSEQ[p], lw=1.3) for _, p in cases] + [hs.line(CQS, 1.3, DASH),
                                                                              hs.line(CNO, 1.0, DOT)]
    lb = [PLAB[p] for _, p in cases] + ["inviscid, 100 Pa", "potential flow"]
    hs.legend_top(fig, hd, lb, 76, ncol=6, handlelength=1.7, columnspacing=0.9)
    hs.save(fig, "fig7_rom_dynamic_derivatives")


# =====================================================================================================
# 3D surface pressure and the origin of the heave stiffness
# =====================================================================================================
from matplotlib.colors import LinearSegmentedColormap
DMAP = LinearSegmentedColormap.from_list("dev", ["#123a66", "#4f81b8", "#a9bfd6", "#e6e6e6", "#e8b98c", "#cf7a2a",
                                                 "#7a3e0a"])
DZ3, PT3 = 0.005, 100.0
REGIONS = (("nose", 0.0, 2.5), ("throat", 2.5, 6.0), ("parallel", 6.0, 17.0), ("tail", 17.0, 20.5))


def surf_pair(level):
    sp = dict(np.load(os.path.join(EXP, f"surface_{level}_euler_zp5.npz")))
    sm = dict(np.load(os.path.join(EXP, f"surface_{level}_euler_zm5.npz")))
    x = 0.5 * (sp["centres"][:, 0] + sm["centres"][:, 0])
    psi = np.arctan2(sp["centres"][:, 1], sp["centres"][:, 2] - (E0 + DZ3))
    pt = float(sp["p_tube"])
    s = (sp["p"] - sm["p"]) / (2 * DZ3) / pt                       # d(p/p_tube)/dz per face
    pbar = 0.5 * (sp["p"] + sm["p"]) / pt
    kf = -2.0 * (sp["p"] * sp["area"][:, 2] - sm["p"] * sm["area"][:, 2]) / (2 * DZ3) / pt   # K/p per face, whole pod
    A = np.linalg.norm(sp["area"], axis=1)
    return dict(x=x, psi=psi, s=s, pbar=pbar, kf=kf, A=A)


def rom_snap():
    r = pickle.load(open(os.path.join(RAW, "rom_leaky_snaps.pkl"), "rb"))
    p = np.mean([sn["p"] for sn in r["snaps"]], axis=0)            # (2 runs, 8 sectors, nx), 0.5-0.6 s
    pt = 100.0
    kR = -(2.0 * (p[0] - pt) * r["fz"][0] - 2.0 * (p[1] - pt) * r["fz"][1]) / (2 * DZ3) / pt   # per unit length
    return dict(xc=r["xc"], dx=r["dx"], phi_e=r["phi_e"], pbar=0.5 * (p[0] + p[1]) / pt,
                s=(p[0] - p[1]) / (2 * DZ3) / pt, kx=kR.sum(0))


def binned(x, w, edges, sel=None, wt=None):
    sel = np.ones_like(x, bool) if sel is None else sel
    if wt is None:
        return np.histogram(x[sel], edges, weights=w[sel])[0]
    num = np.histogram(x[sel], edges, weights=(w * wt)[sel])[0]
    den = np.histogram(x[sel], edges, weights=wt[sel])[0]
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def pod_strip(ax, y0, y1, c="0.82"):
    """Pod silhouette (side view) between y0 and y1 in data units of ax, x in metres."""
    xx = np.linspace(0, LP, 300)
    r = rpod(xx) / RP
    ym = 0.5 * (y0 + y1)
    hh = 0.5 * (y1 - y0)
    ax.fill_between(xx, ym - hh * r, ym + hh * r, color=c, ec="0.35", lw=0.5, zorder=6, clip_on=False)


def sensitivity_grid(m, nx=1601, npsi=361):
    """Heave sensitivity of the surface pressure of surf_pair() on a regular grid x = 0..20 m, psi = 0..180 deg,
    S[ix, ipsi]: linear interpolation between the face centres in (x, arc length around the pod), so that the
    faces near the two tips, where the section shrinks to a point, are neighbours of each other at every angle;
    nearest face outside the hull of the face centres."""
    from scipy.interpolate import griddata
    Xg, Pg = np.meshgrid(np.linspace(0, 20, nx), np.linspace(0, 180, npsi), indexing="ij")
    pts_ = np.c_[m["x"], m["psi"] * rpod(m["x"])]
    qry_ = (Xg, np.radians(Pg) * rpod(Xg))
    S = griddata(pts_, m["s"], qry_, method="linear")
    return np.where(np.isfinite(S), S, griddata(pts_, m["s"], qry_, method="nearest"))


def sensitivity_norm():
    """Colour scale of the sensitivity maps: linear within about +-0.25 1/m, logarithmic beyond, to +-15 1/m."""
    from matplotlib.colors import AsinhNorm
    return AsinhNorm(linear_width=0.25, vmin=-15, vmax=15)


def fig_surface():
    m, c = surf_pair("medium"), surf_pair("coarse")
    R_ = rom_snap()
    fig = hs.figure(114)
    a = hs.axes(fig, 14, 64, 128, 36, bg=False)
    cax = hs.axes(fig, 145, 64, 3.0, 36, minor=False, bg=False)
    b = hs.axes(fig, 14, 10, 66, 37)
    cc = hs.axes(fig, 97, 10, 66, 37)
    # (a) unrolled sensitivity to heave. The face values (faces of about 0.037 m on M2) are interpolated linearly
    # between the face centres onto a grid of 0.0125 m by 0.5 degrees; until 25 Dec 2026 they were averaged in bins
    # of 0.1 m by 3 degrees and drawn as flat blocks with the colour scale clipped at +-1, which made the oblique
    # shock behind the throat a staircase and saturated 29% of the throat faces. The colour scale is now an
    # inverse hyperbolic sine (linear within about +-0.25 1/m, logarithmic beyond) over the whole range of values.
    S = sensitivity_grid(m)
    print(f"heave sensitivity of the surface pressure on M2 (1/m): min {m['s'].min():.2f}, max {m['s'].max():.2f}; "
          f"parallel section {m['s'][(m['x'] > 6) & (m['x'] < 17)].min():.2f} to {m['s'][(m['x'] > 6) & (m['x'] < 17)].max():.2f}; "
          f"|s| > 1 on {100 * (np.abs(m['s'][(m['x'] >= 2.5) & (m['x'] < 6)]) > 1).mean():.0f}% of the throat faces")
    pcm = a.imshow(S.T, extent=(0, 20, 180, 0), aspect="auto", cmap=DMAP, interpolation="bilinear",
                   norm=sensitivity_norm(), rasterized=True)
    for xb in (2.5, 6.0, 17.0):
        a.axvline(xb, color="k", lw=0.6, ls=(0, (3, 2)))
    for xt, t in ((1.25, "nose"), (4.25, "throat"), (11.5, "parallel section"), (18.5, "tail")):
        a.text(xt, 8, t, ha="center", va="top", fontsize=9,
               bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
    a.set_xlim(0, 20); a.set_ylim(180, 0); a.set_yticks([0, 90, 180])
    a.xaxis.set_major_locator(MultipleLocator(2.5)); a.xaxis.set_minor_locator(MultipleLocator(0.5))
    a.yaxis.set_minor_locator(MultipleLocator(30))
    a.set_xlabel("Axial position on the pod $x$ (m)"); a.set_ylabel(r"Angle from top $\psi$ ($^\circ$)")
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label(r"$\partial(p/p_{\mathrm{tube}})/\partial z$ (m$^{-1}$)", labelpad=2)
    cb.outline.set_linewidth(0.6); cax.tick_params(direction="in", length=2.5)
    tk = [-10, -3, -1, -0.3, 0, 0.3, 1, 3, 10]
    cb.set_ticks(tk); cb.set_ticklabels([f"{v:g}".replace("-", "\u2212") for v in tk]); cb.minorticks_off()
    hs.title(a, "a", "sensitivity of the surface pressure to heave, mesh M2")
    # (b), (c) sector-averaged pressure, top and bottom
    xb_ = np.arange(-0.25, 20.26, 0.1)
    xm_ = 0.5 * (xb_[1:] + xb_[:-1])
    mR = (R_["xc"] >= -0.25) & (R_["xc"] <= 20.25)
    for ax, j, ang, ttl in ((b, 0, (0, 22.5), r"top sector, $\psi=0$" + "\u2013" + r"$22.5^\circ$"),
                            (cc, 7, (157.5, 180), r"bottom sector, $\psi=157.5$" + "\u2013" + r"$180^\circ$")):
        for d_, col_, lw in ((c, C3DC, 1.0), (m, C3D, 1.9)):
            sel = (d_["psi"] >= np.radians(ang[0])) & (d_["psi"] < np.radians(ang[1]))
            ax.plot(xm_, binned(d_["x"], d_["pbar"], xb_, sel, d_["A"]), color=col_, lw=lw, zorder=3)
        ax.plot(R_["xc"][mR], R_["pbar"][j, mR], color=CROM, lw=1.5, ls=DASH, zorder=4)
        ax.axhline(1.0, color="0.55", lw=0.6, ls=DOT, zorder=1)
        ax.set_xlim(-0.25, 20.25); ax.set_ylim(0, 2.4)
        ax.xaxis.set_major_locator(MultipleLocator(5)); ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.set_xlabel("$x$ (m)")
        hs.title(ax, "bc"[j > 0], ttl)
    b.set_ylabel(r"$p/p_{\mathrm{tube}}$")
    b.annotate("stagnation", xy=(0.1, 2.05), xytext=(3.0, 2.2), fontsize=9, color="0.25", va="center",
               arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
    b.annotate("sonic throat,\nweak shock", xy=(3.0, 0.95), xytext=(6.5, 0.45), fontsize=9, color="0.25",
               va="center", linespacing=1.0, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
    sel = (m["x"] > 6) & (m["x"] < 17)
    par = np.average(m["pbar"][sel], weights=m["A"][sel])
    print(f"parallel section, mean p/p_tube (3D fine, 6-17 m): {par:.3f}")
    hs.note(b, 11.5, par + 0.14, f"{par:.2f}", coords="data", ha="center", va="bottom", fs=9)
    cc.annotate("tail expansion", xy=(19.0, 0.3), xytext=(12.5, 0.42), fontsize=9, color="0.25", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
    j19 = np.argmin(np.abs(R_["xc"] - 19.7))
    print(f"ROM p/p_tube at x = {R_['xc'][j19]:.2f} m: top {R_['pbar'][0, j19]:.3f}, bottom {R_['pbar'][7, j19]:.3f}")
    hs.finish_axes(b, cc)
    hd = [hs.line(C3D, 1.9), hs.line(C3DC, 1.0), hs.line(CROM, 1.5, DASH)]
    hs.legend_top(fig, hd, ["3D Euler, mesh M2", "3D Euler, mesh M1", "reduced-order model"], 114, ncol=3)
    hs.save(fig, "fig9_pod_surface_pressure")


def section_sensitivity(xc="18.5"):
    from mesh_vtk import read_raw_cut
    from scipy.interpolate import griddata
    sp, su = [], []
    for t in ("0.5", "0.55", "0.6"):
        def rd(case, f):
            return read_raw_cut(os.path.join(EXP, "fields", case, "cuts", t, f"{f}_x{xc}.raw"))
        Xa, Ua = rd("medium_euler_zp5", "U"); _, pa = rd("medium_euler_zp5", "p")
        Xb, Ub = rd("medium_euler_zm5", "U"); _, pb = rd("medium_euler_zm5", "p")

        def interp(v):
            lin = griddata(Xb[:, 1:], v, Xa[:, 1:], method="linear")
            near = griddata(Xb[:, 1:], v, Xa[:, 1:], method="nearest")
            return np.where(np.isfinite(lin), lin, near)
        sp.append((pa - interp(pb)) / (2 * DZ3) / PT3)
        su.append((Ua[:, 1:] - np.stack([interp(Ub[:, k]) for k in (1, 2)], 1)) / (2 * DZ3))
    return Xa, np.nanmean(sp, 0), np.nanmean(su, 0)


def fig_origin():
    import matplotlib.tri as mtri
    from mesh_vtk import pad_section
    m, c = surf_pair("medium"), surf_pair("coarse")
    R_ = rom_snap()
    xc, dx = R_["xc"], R_["dx"]
    vals = {"coarse": [], "fine": [], "ROM": []}
    for _, x0, x1 in REGIONS + (("whole pod", -1.0, 21.0),):
        vals["coarse"].append(c["kf"][(c["x"] >= x0) & (c["x"] < x1)].sum())
        vals["fine"].append(m["kf"][(m["x"] >= x0) & (m["x"] < x1)].sum())
        mm = (xc >= x0) & (xc < x1)
        vals["ROM"].append(np.sum(R_["kx"][mm] * dx[mm]))
    print("regional K/p:", {k: np.round(v, 3).tolist() for k, v in vals.items()})
    fig = hs.figure(121)
    a = hs.axes(fig, 14, 69, 66, 38)
    b = hs.axes(fig, 97, 69, 66, 38, minor=False)
    cS = hs.axes(fig, 6, 3, 50, 50, minor=False, bg=False)
    cax = hs.axes(fig, 60, 10, 3.0, 36, minor=False, bg=False)
    d = hs.axes(fig, 97, 10, 66, 38)
    # (a) accumulated stiffness
    xb2 = np.arange(-0.25, 20.26, 0.25)
    for x0, x1 in ((-0.25, 2.5), (17.0, 20.25)):
        a.axvspan(x0, x1, color="#e3e7ec", lw=0, zorder=-5)
    a.axhline(0, color="0.55", lw=0.6)
    c3c, c3m = np.cumsum(binned(c["x"], c["kf"], xb2)), np.cumsum(binned(m["x"], m["kf"], xb2))
    mR = (xc >= -0.25) & (xc <= 20.25)
    cR = np.cumsum(R_["kx"] * dx)
    a.plot(xb2[1:], c3c, color=C3DC, lw=1.0)
    a.plot(xb2[1:], c3m, color=C3D, lw=1.9)
    a.plot(xc[mR], cR[mR], color=CROM, lw=1.5, ls=DASH)
    hs.sphere(a, 20.25, c3m[-1], C3D, ms=5.5, clip_on=False)
    hs.sphere(a, 20.25, cR[mR][-1], CROM, ms=5.5, clip_on=False)
    hs.note(a, 16.3, -2.75, "total " + hs.mtext(c3m[-1]), coords="data", ha="right", fs=9)
    hs.note(a, 16.3, -4.45, "total " + hs.mtext(cR[mR][-1]), color=CROM, coords="data", ha="right", fs=9)
    a.text(1.25, 1.35, "nose", ha="center", fontsize=9, color="0.3")
    a.text(18.6, 1.35, "tail", ha="center", fontsize=9, color="0.3")
    a.set_xlim(-0.25, 20.25); a.set_ylim(-5.0, 1.8)
    a.xaxis.set_major_locator(MultipleLocator(5)); a.yaxis.set_major_locator(MultipleLocator(1))
    a.set_xlabel("$x$ (m)"); a.set_ylabel("Accumulated $K/p$ (m)")
    hs.title(a, "a", "stiffness accumulated from the nose")
    # (b) regional contributions as gradient bars
    labs = ["nose", "throat", "parallel", "tail", "whole"]
    w = 0.27
    b.axhline(0, color="0.25", lw=0.8, zorder=2)
    for k, (key, col_) in enumerate((("coarse", C3DC), ("fine", C3D), ("ROM", CROM))):
        for i, v in enumerate(vals[key]):
            hs.gbar(b, i + (k - 1) * w, v, w * 0.92, col_, fmt="{:.2f}", fs=8, rot=90, pad=1.5,
                    label=v if abs(v) > 0.05 else False)
    b.set_xticks(range(len(labs))); b.set_xticklabels(labs, fontsize=9)
    b.tick_params(axis="x", which="both", top=False, length=0)
    b.set_xlim(-0.55, len(labs) - 0.45); b.set_ylim(-6.6, 2.3)
    b.yaxis.set_major_locator(MultipleLocator(2)); b.yaxis.set_minor_locator(MultipleLocator(0.5))
    b.set_ylabel("Contribution to $K/p$ (m)")
    share = vals["fine"][3] / vals["fine"][4]
    hs.note(b, 0.64, 0.86, f"tail: {100 * share:.0f}% of the 3D stiffness", fs=9, ha="center")
    hs.title(b, "b", "contributions of the regions")
    # (c) cross-section x = 18.5 m
    X, sp, su = section_sensitivity()
    ok = np.isfinite(sp) & np.all(np.isfinite(su), 1)
    X, sp, su = X[ok], sp[ok], su[ok]
    rp = float(rpod(18.5))
    y, z, (vv, vy_, vz_) = pad_section(np.r_[X[:, 1], -X[:, 1]], np.r_[X[:, 2], X[:, 2]],
                                       [np.r_[sp, sp], np.r_[su[:, 0], -su[:, 0]], np.r_[su[:, 1], su[:, 1]]],
                                       R, E0, rp)
    tri = mtri.Triangulation(y, z)
    t_ = tri.triangles
    py, pz = y[t_], z[t_]
    edge = np.max(np.hypot(np.diff(np.c_[py, py[:, :1]], axis=1), np.diff(np.c_[pz, pz[:, :1]], axis=1)), axis=1)
    my, mz = py.mean(1), pz.mean(1)
    tri.set_mask((edge > 0.16) | (np.hypot(my, mz - E0) < rp) | (np.hypot(my, mz) > R))
    tp = cS.tripcolor(tri, vv, cmap=DMAP, vmin=-1, vmax=1, shading="gouraud", rasterized=True)
    fy, fz = mtri.LinearTriInterpolator(tri, vy_), mtri.LinearTriInterpolator(tri, vz_)
    qy, qz = [], []
    for ang in np.radians(np.arange(0, 360, 15) + 7.5):
        dd = np.array([np.sin(ang), np.cos(ang)])
        s_out = np.roots([1, 2 * E0 * dd[1], E0 ** 2 - R ** 2]).real.max()
        s_ = rp + 0.5 * (s_out - rp)
        qy.append(s_ * dd[0]); qz.append(E0 + s_ * dd[1])
    qy, qz = np.array(qy), np.array(qz)
    uy, uz = np.ma.filled(fy(qy, qz), 0.0), np.ma.filled(fz(qy, qz), 0.0)
    cS.quiver(qy, qz, uy, uz, angles="xy", scale_units="xy", scale=300.0 / 0.30, width=0.007, headwidth=3.5,
              headlength=4, headaxislength=3.5, color="k", zorder=4)
    cS.add_patch(Circle((0, E0), rp, fc="0.82", ec="k", lw=0.6, zorder=3))
    cS.add_patch(Circle((0, 0), R, fc="none", ec="0.25", lw=0.9, zorder=3))
    cS.set_xlim(-R - 0.03, R + 0.03); cS.set_ylim(-R - 0.03, R + 0.03); cS.set_aspect("equal"); cS.axis("off")
    cS.text(0, E0, "pod", ha="center", va="center", fontsize=9, zorder=5)
    cS.annotate("", xy=(0.95, -1.12), xytext=(0.65, -1.12), arrowprops=dict(arrowstyle="-|>", lw=0.7))
    cS.text(1.0, -1.12, "300 s$^{-1}$", ha="left", va="center", fontsize=9)
    cb = fig.colorbar(tp, cax=cax, extend="both")
    cb.set_label(r"$\partial(p/p_{\mathrm{tube}})/\partial z$ (m$^{-1}$)", labelpad=2)
    cb.outline.set_linewidth(0.6); cax.tick_params(direction="in", length=2.5)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    hs.letter(cS, 0.0, 1.0, "c", "section $x=18.5$ m", transform=cS.transAxes)
    ang = np.degrees(np.arctan2(X[:, 1], X[:, 2] - E0))
    th = np.radians(ang)
    ut = su[:, 0] * np.cos(th) - su[:, 1] * np.sin(th)
    print(f"section: circumferential du/dz at 60-120 deg {ut[(ang > 60) & (ang < 120)].mean():.0f} 1/s")
    # (d) around the pod at x = 18.5 m
    x0 = 18.5
    band = np.abs(m["x"] - x0) < 0.25
    pb4 = np.radians(np.arange(0, 180.1, 7.5))
    pm4 = 0.5 * (pb4[1:] + pb4[:-1])
    w0 = np.abs(xc - x0) < 0.25
    stepv = (R_["s"][:, w0] * dx[w0]).sum(1) / dx[w0].sum()
    d.axhline(0, color="0.55", lw=0.6)
    s3 = binned(m["psi"], m["s"], pb4, band, m["A"])
    d.plot(np.degrees(pm4), s3, color=C3D, lw=1.6, zorder=3)
    hs.sphere(d, np.degrees(pm4), s3, C3D, ms=5.0)
    d.stairs(stepv, np.degrees(R_["phi_e"]), color=CROM, lw=1.6, ls=DASH, baseline=None, zorder=4)
    top3 = np.average(m["s"][band & (m["psi"] < np.radians(22.5))], weights=m["A"][band & (m["psi"] < np.radians(22.5))])
    bot3 = np.average(m["s"][band & (m["psi"] >= np.radians(157.5))],
                      weights=m["A"][band & (m["psi"] >= np.radians(157.5))])
    print(f"x = 18.5 m: top {top3:.2f} (ROM {stepv[0]:.2f}), bottom {bot3:.2f} (ROM {stepv[-1]:.2f})")
    hs.note(d, 0.04, 0.89, f"top: {top3:.2f} (ROM {stepv[0]:.2f})".replace("-", "\u2212"), fs=9)
    hs.note(d, 0.04, 0.77, f"bottom: +{bot3:.2f} (ROM +{stepv[-1]:.2f})", fs=9)
    d.set_xlim(0, 180); d.set_xticks([0, 45, 90, 135, 180]); d.set_ylim(-1.1, 0.6)
    d.xaxis.set_minor_locator(MultipleLocator(15)); d.yaxis.set_major_locator(MultipleLocator(0.5))
    d.set_xlabel(r"Angle from top $\psi$ ($^\circ$)")
    d.set_ylabel(r"$\partial(p/p_{\mathrm{tube}})/\partial z$ (m$^{-1}$)")
    hs.title(d, "d", "around the pod at $x=18.5$ m")
    hs.finish_axes(a, b, d)
    hd = [hs.line(C3D, 1.9), hs.line(C3DC, 1.0), hs.line(CROM, 1.5, DASH)]
    hs.legend_top(fig, hd, ["3D Euler, mesh M2", "3D Euler, mesh M1", "reduced-order model"], 121, ncol=3)
    hs.save(fig, "fig10_heave_stiffness_origin")


# =====================================================================================================
# 3D dynamic derivatives and the effect of speed
# =====================================================================================================
def res3d():
    txt = open(os.path.join(ROOT, "code", "cfd3d", "results_3d.txt")).read()
    fh = txt.split("== forced heave")[1].split("==")[0]
    T = {}
    for lvl in ("coarse", "medium"):
        seg = fh.split(f"{lvl} euler Minmod")[1]
        rows = []
        for l in seg.splitlines()[2:]:
            if not re.match(r"^\s+\d+\.\d\s", l):
                break
            rows.append(list(map(float, l.split())))
        a_ = np.array(rows)
        T[lvl] = dict(f=a_[:, 0], K3D=a_[:, 1], KROM=a_[:, 2], C3D=a_[:, 3], CROM=a_[:, 4])
    st = {}
    for mt in re.finditer(r"(coarse|medium) euler p=100 Minmod maxCo 0\.2(?: V=(\d+) m/s, t_end ([\d.]+) s)?: "
                          r"K/p = (-?[\d.]+) m", txt):
        st[(mt.group(1), float(mt.group(2) or 300), float(mt.group(3) or 0.6))] = float(mt.group(4))
    return T, st


# Four meshes of the 3D convergence study (24 Dec 2026). M1 and M2 are the OpenFOAM meshes 'coarse' and
# 'medium' of code/cfd3d; all four were run with the GPU implementation of the same scheme (code/gpu), whose
# analysis scripts write the csv files read here: summary_levels.py (levels_static.csv, levels_dynamic.csv),
# speed_sweep.py (speed_sweep.csv), compare_coupled.py (<level>/coupled_analysis.npz).
GPU = os.path.join(RAW, "gpu")
MESH = ("M1", "M2", "M3", "M4")
MESH_LEVEL = dict(M1="coarse", M2="medium", M3="h05", M4="h035")
CMESH = dict(M1="#aab4c2", M2="#6f9bd6", M3="#3f78c5", M4=C3D)     # one hue, light to dark with refinement
CEXT = "#0b2d5c"                                                    # damping extrapolated to zero cell size


def gpu_levels():
    """3D derivatives of the four meshes: K0/p from the +5/-5 mm pair, K(f)/p and C(f)/p from the forced-heave
    pair run to 2.15 s and fitted over 0.45-2.15 s, and the damping extrapolated to zero cell size with the
    order observed at each frequency on the three finest meshes (Celik et al. 2008)."""
    with open(os.path.join(GPU, "levels_static.csv")) as fh:
        st = {r["level"]: r for r in csv.DictReader(fh)}
    with open(os.path.join(GPU, "levels_dynamic.csv")) as fh:
        rows = list(csv.DictReader(fh))
    col = lambda k: np.array([float(r[k]) for r in rows])
    out = dict(f=col("f_Hz"), order=col("C_order"), Cext=col("C_extrap"))
    for m, l in MESH_LEVEL.items():
        s = st[l]
        out[m] = dict(K0=float(s["K"]), K=col("K_" + l), C=col("C_" + l), h0=float(s["h0"]), cells=int(s["cells"]),
                      F0=float(s["F0"]), drag=float(s["drag"]), p21=float(s["p21"]), shock=float(s["shock"]))
    return out


def gpu_speeds():
    """Static stiffness against speed: {mesh: (V, K/q)} from the +5/-5 mm pairs of speed_sweep.py."""
    with open(os.path.join(GPU, "speed_sweep.csv")) as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for m, l in MESH_LEVEL.items():
        r = sorted((float(x["V_m_s"]), float(x["K_over_q_m"])) for x in rows if x["level"] == l)
        if r:
            out[m] = np.array(r).T
    return out


def fig_dyn3d():
    T, _ = res3d()
    L = gpu_levels()
    f, KROM, CROMt = L["f"], T["coarse"]["KROM"], T["coarse"]["CROM"]
    _, col = read_csv("aero_stiffness_vs_speed.csv")
    fig = hs.figure(79)
    axs = [hs.axes(fig, 13 + k * 54.0, 10, 40, 50) for k in range(3)]
    a, b, cc = axs
    # (a) dynamic stiffness: the four meshes coincide at this scale, the finest one is drawn
    m4 = L["M4"]
    a.loglog(f, -m4["K"], color=C3D, lw=1.9)
    a.loglog(f, -KROM, color=CROM, lw=1.5, ls=DASH)
    hs.sphere(a, f, -m4["K"], C3D, ms=5.0)
    hs.sphere(a, f, -KROM, CROM, ms=4.5, marker="s")
    log_f_axis(a); a.set_xlim(1.7, 47); a.set_ylim(2.5, 250)
    a.set_yticks([3, 10, 30, 100]); a.set_yticklabels(["3", "10", "30", "100"]); a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("Frequency (Hz)"); a.set_ylabel(r"$-K/p$ (m)")
    dKm, dKr = m4["K"][-1] - m4["K"][0], KROM[-1] - KROM[0]
    spread = max(np.abs(L[m]["K"] / m4["K"] - 1).max() for m in MESH[:-1])
    hs.note(a, 0.05, 0.92, r"$\Delta K/p$, 2$\to$40 Hz:", fs=9, va="top", bold=False, color="0.2")
    hs.note(a, 0.05, 0.80, hs.mtext(dKm, "{:.1f}") + " m (3D)", fs=9, va="top")
    hs.note(a, 0.05, 0.68, hs.mtext(dKr, "{:.1f}") + " m (ROM)", fs=9, va="top", color=CROM)
    hs.note(a, 0.96, 0.05, f"M1\u2013M3 within\n{100 * spread:.1f}% of M4", fs=9, ha="right", va="bottom", bold=False,
            color="0.2", linespacing=1.0)
    hs.title(a, "a", "stiffness")
    # (b) damping on the four meshes and extrapolated to zero cell size
    for m in MESH:
        b.semilogx(f, L[m]["C"], color=CMESH[m], lw=1.9 if m == "M4" else 1.2, zorder=3)
    b.semilogx(f, L["Cext"], color=CEXT, lw=1.2, ls=(0, (2.2, 1.4)), zorder=4)
    b.semilogx(f, CROMt, color=CROM, lw=1.5, ls=DASH, zorder=3)
    hs.sphere(b, f, m4["C"], C3D, ms=5.0)
    hs.sphere(b, f, CROMt, CROM, ms=4.5, marker="s")
    log_f_axis(b); b.set_xlim(1.7, 47); b.set_ylim(0, 0.19)
    b.yaxis.set_major_locator(MultipleLocator(0.05))
    b.set_xlabel("Frequency (Hz)"); b.set_ylabel(r"$C_a/p$ (m s)")
    rat, rex = m4["C"] / CROMt, L["Cext"] / CROMt
    hs.note(b, 0.05, 0.92, f"M4/ROM: {100 * rat.min():.0f}\u2013{100 * rat.max():.0f}%", fs=9, va="top")
    hs.note(b, 0.05, 0.80, f"extrap./ROM: {100 * rex.min():.0f}\u2013{100 * rex.max():.0f}%", fs=9, va="top", color=CEXT)
    hs.note(b, 0.05, 0.68, f"order {L['order'].min():.1f}\u2013{L['order'].max():.1f}", fs=9, va="top", bold=False,
            color="0.2")
    hs.title(b, "b", "damping")
    print("3D damping, M4/ROM:", np.round(rat, 3), " extrapolated/ROM:", np.round(rex, 3), " order:", np.round(L["order"], 2))
    # (c) effect of speed
    V = col("V")
    S = gpu_speeds()
    hs.band_v(cc, 105, 150, c="#e3e7ec")
    cc.text(115, -0.6, "choking onset", fontsize=9, color="0.3", ha="center", va="top", rotation=90)
    cc.plot(V, col("K_over_q_m"), color=CROM, lw=1.5, ls=DASH, zorder=3)
    hs.sphere(cc, V, col("K_over_q_m"), CROM, ms=4.5, marker="s")
    cc.plot(*S["M1"], color=CMESH["M1"], lw=1.2, zorder=3)
    hs.sphere(cc, *S["M1"], CMESH["M1"], ms=4.5)
    cc.plot(*S["M2"], color=CMESH["M2"], lw=1.6, zorder=4)
    hs.sphere(cc, *S["M2"], CMESH["M2"], ms=5.5, marker="D")
    # (M3 was run at 150 and 300 m/s: -5.36 and -6.24 m; its markers would lie under those of M2, so the
    #  values are given in the text of Section 4.6 only)
    place = {150: ((6, 3), "left"), 300: ((-1, 7), "right"), 333: ((-5, 7), "left")}
    for v, k in zip(*S["M2"]):
        off, ha = place.get(int(round(v)), ((0, 7), "center"))
        cc.annotate(hs.mtext(k, "{:.1f}"), xy=(v, k), xytext=off, textcoords="offset points", ha=ha,
                    fontsize=9, color="0.2", fontweight="bold")
    print("3D K/q: M1", np.round(S["M1"], 2).tolist(), " M2", np.round(S["M2"], 2).tolist())
    cc.set_xlim(40, 380); cc.set_ylim(-22, 0)
    cc.xaxis.set_major_locator(MultipleLocator(100)); cc.yaxis.set_major_locator(MultipleLocator(5))
    cc.set_xlabel("Speed $V$ (m/s)"); cc.set_ylabel("$K/q$ (m)")
    hs.title(cc, "c", "effect of speed, static")
    hs.finish_axes(*axs)
    hd = [hs.line(CMESH["M1"], 1.2), hs.Sphere(C3D, 5.0, line=C3D, lw=1.9), hs.line(CMESH["M2"], 1.2),
          hs.line(CEXT, 1.2, (0, (2.2, 1.4))), hs.line(CMESH["M3"], 1.2),
          hs.Sphere(CROM, 4.5, line=CROM, lw=1.5, ls=DASH, marker="s")]
    hs.legend_top(fig, hd, ["3D Euler, mesh M1", "mesh M4 (finest)", "mesh M2", "extrapolated to zero cell size",
                            "mesh M3", "ROM"], 79, ncol=3, handlelength=2.0, columnspacing=1.6)
    hs.save(fig, "fig11_3d_dynamic_and_speed")


def damp_sections():
    """Damping and stiffness at 8.86 Hz in the 40 strips of the pod (0.5 m each), per unit tube pressure, from the
    forced-heave runs with the force recorded in strips (code/gpu/sections_levels.py writes sections_<level>.csv):
    {mesh: (x of the strip centres, C/p per strip, K/p per strip)} for the meshes that have been run."""
    out = {}
    for m, l in MESH_LEVEL.items():
        fn = os.path.join(GPU, f"sections_{l}.csv")
        if os.path.exists(fn):
            with open(fn) as fh:
                rows = list(csv.DictReader(fh))
            out[m] = tuple(np.array([float(r[k]) for r in rows]) for k in ("x_m", "C_cell", "K_cell"))
    return out


def fig_damp_origin():
    S = damp_sections()
    ms = [m for m in MESH if m in S]
    lw = dict(zip(ms, np.linspace(1.0, 1.9, len(ms))))
    fig = hs.figure(61)
    a = hs.axes(fig, 14, 10, 66, 38)
    b = hs.axes(fig, 97, 10, 66, 38, minor=False)
    # (a) damping accumulated from the nose
    for x0, x1 in ((0.0, 2.5), (17.0, 20.0)):
        a.axvspan(x0, x1, color="#e3e7ec", lw=0, zorder=-5)
    a.axhline(0, color="0.55", lw=0.6)
    vals, nose = {}, []
    for m in ms:
        x, C, _ = S[m]
        xe = np.r_[x - 0.25, x[-1] + 0.25]
        cum = 1e3 * np.r_[0.0, np.cumsum(C)]
        a.plot(xe, cum, color=CMESH[m], lw=lw[m], zorder=3 + ms.index(m))
        hs.sphere(a, 20.0, cum[-1], CMESH[m], ms=5.0, clip_on=False)
        vals[m] = [1e3 * C[(x > x0) & (x < x1)].sum() for _, x0, x1 in REGIONS] + [1e3 * C.sum()]
        nose.append(vals[m][0])
        plateau = 1e3 * C[(x > 10.0) & (x < 17.0)].sum() / 7.0
        print(f"damping origin, {m}: regions (1e-3 m s) {np.round(vals[m], 2).tolist()}, share of the nose "
              f"{100 * vals[m][0] / vals[m][4]:.1f}%, per metre over 10-17 m {plateau:.3f}")
    a.text(1.25, 51.5, "nose", ha="center", fontsize=9, color="0.3")
    a.text(18.5, 51.5, "tail", ha="center", fontsize=9, color="0.3")
    a.text(4.6, 23.0, "weak\nshocks", ha="center", va="top", fontsize=9, color="0.3", linespacing=1.0)
    hs.note(a, 0.40, 0.20, f"nose: {np.mean(nose):.1f} on all meshes", fs=9)
    hs.note(a, 0.40, 0.08, f"(within {100 * np.abs(np.array(nose) / np.mean(nose) - 1).max():.1f}%)", fs=9, bold=False, color="0.2")
    a.set_xlim(0, 20.0); a.set_ylim(-3, 57)
    a.xaxis.set_major_locator(MultipleLocator(5)); a.yaxis.set_major_locator(MultipleLocator(10))
    a.set_xlabel("$x$ (m)"); a.set_ylabel(r"Accumulated $C_a/p$ ($10^{-3}$ m s)")
    hs.title(a, "a", "damping accumulated from the nose")
    # (b) contributions of the regions
    labs = ["nose", "throat", "parallel", "tail", "whole"]
    w = 0.8 / len(ms)
    b.axhline(0, color="0.25", lw=0.8, zorder=2)
    for k, m in enumerate(ms):
        for i, v in enumerate(vals[m]):
            hs.gbar(b, i + (k - 0.5 * (len(ms) - 1)) * w, v, w * 0.92, CMESH[m], fmt="{:.1f}", fs=8, rot=90, pad=1.5,
                    label=None if abs(v) >= 0.5 else False)          # the tail (below 0.5) carries no label
    b.set_xticks(range(len(labs))); b.set_xticklabels(labs, fontsize=9)
    b.tick_params(axis="x", which="both", top=False, length=0)
    b.set_xlim(-0.55, len(labs) - 0.45); b.set_ylim(-4, 57)
    b.yaxis.set_major_locator(MultipleLocator(10)); b.yaxis.set_minor_locator(MultipleLocator(5))
    b.set_ylabel(r"Contribution to $C_a/p$ ($10^{-3}$ m s)")
    share = [vals[m][0] / vals[m][4] for m in ms]
    hs.note(b, 0.47, 0.90, f"nose: {100 * min(share):.0f}\u2013{100 * max(share):.0f}% of the damping", fs=9, ha="center")
    hs.title(b, "b", "contributions of the regions")
    hs.finish_axes(a, b)
    hd = [hs.line(CMESH[m], lw[m]) for m in ms]
    hs.legend_top(fig, hd, ["3D Euler, mesh " + ms[0]] + ["mesh " + m for m in ms[1:]], 61, ncol=len(ms))
    hs.save(fig, "fig11b_heave_damping_origin")


# =====================================================================================================
# Levitation stability with residual air
# =====================================================================================================
RHO_P = 1.0 / (287.05 * 293.15)
S_EFF = 2 * 4000.0 / (1.204 * 300.0)


def H_tables(om_t, Kp, Cp, p):
    """H on the imaginary axis and on the arc: pchip in frequency, added mass above the last frequency."""
    from scipy.interpolate import PchipInterpolator
    d = gdata()
    Om, s_arc = d["Om"], d["s_arc"]
    w_max = om_t[-1]
    ma = -(Kp[-1] - Kp[0]) / w_max ** 2
    fK, fC = PchipInterpolator(om_t, Kp), PchipInterpolator(om_t, Cp)
    Kw = np.where(Om <= w_max, fK(np.minimum(Om, w_max)), Kp[0] - ma * Om ** 2)
    Cw = np.where(Om <= w_max, fC(np.minimum(Om, w_max)), Cp[-1])
    return p * (-Kw - 1j * Om * Cw), p * (-Kp[0] - Cp[-1] * s_arc - ma * s_arc ** 2)


def H_qs(p):
    d = gdata()
    q = 0.5 * p * RHO_P * 300.0 ** 2
    mu = 0.5 * p * RHO_P * 300.0 * S_EFF
    return mu * 1j * d["Om"] + q * 200.0, mu * d["s_arc"] + q * 200.0


STAB_KEYS = ("rom",) + MESH + ("ext",)


def calibrated_tables():
    """ROM tables per pressure and the 3D corrections: one per mesh (M1-M4) and 'ext', the stiffness of the
    finest mesh with the damping extrapolated to zero cell size. The stiffness is shifted by 3D - inviscid ROM
    and the damping scaled by 3D / inviscid ROM, frequency by frequency."""
    T = dyn_tables()
    T3, _ = res3d()
    L = gpu_levels()
    cases = (("viscous full p=100", 100.0), ("viscous full p=1000", 1000.0), ("viscous full p=10000", 10000.0),
             ("viscous full p=101325", PATM))
    tab = {}
    for c, p in cases:
        d = T[c]
        tab[p] = (np.r_[0.0, 2 * np.pi * d["f"]], np.r_[d["K0"], d["K"]], np.r_[d["C"][0], d["C"]])
    KROM, CROMt = T3["coarse"]["KROM"], T3["coarse"]["CROM"]        # inviscid ROM at 100 Pa
    K0rom = -4.4356                                                 # inviscid ROM, same start and window as 3D
    corr = {}
    for name, lvl, C3 in [(m, m, L[m]["C"]) for m in MESH] + [("ext", "M4", L["Cext"])]:
        dK = np.r_[L[lvl]["K0"] - K0rom, L[lvl]["K"] - KROM]
        rC = C3 / CROMt
        corr[name] = (dK, np.r_[rC[0], rC])
    corr["rom"] = (np.zeros(10), np.ones(10))
    return tab, corr


def tables_at(tab, p, corr=None):
    ps = sorted(tab)
    lp = np.log10(ps)
    x = np.clip(np.log10(p), lp[0], lp[-1])
    om = tab[ps[0]][0]
    Kp = np.array([np.interp(x, lp, [tab[q][1][i] for q in ps]) for i in range(len(om))])
    Cp = np.array([np.interp(x, lp, [tab[q][2][i] for q in ps]) for i in range(len(om))])
    if corr is not None:
        Kp, Cp = Kp + corr[0], Cp * corr[1]
    return om, Kp, Cp


def stab_data():
    tab, corr = calibrated_tables()
    pp = np.geomspace(10, PATM, 17)
    lo0, hi0 = stable_range()
    W0 = hi0 - lo0
    out = dict(p=pp, W0=W0, range0=(lo0, hi0), ranges={})
    for key in STAB_KEYS:
        rr = []
        for p in pp:
            Hi, Ha = H_tables(*tables_at(tab, p, corr[key]), p)
            rr.append(stable_range(None, Hi, Ha))
        out[key] = np.array([(h - l) / W0 - 1 for l, h in rr]) * 100
        out["ranges"][key] = rr[-1]
    # robustness of the result on the finest mesh at 1 atm (Section 5.2): stiffness correction only, friction
    # part of the ROM damping removed, damping -/+ 10 %
    # (as code/gpu/stability_checks.py; 'friction removed': the inviscid ROM damping in place of the viscous one
    # at 1 atm, times the 3D / inviscid ROM ratio, i.e. the 3D damping itself)
    dK4, rC4 = corr["M4"]
    om, Kv, Cv = tables_at(tab, PATM)
    Cinv = res3d()[0]["coarse"]["CROM"]
    Cinv = np.r_[Cinv[0], Cinv]
    chk = {"stiffness only": (Kv + dK4, Cv), "damping only": (Kv, Cv * rC4), "friction removed": (Kv + dK4, Cinv * rC4),
           "damping -10%": (Kv + dK4, 0.9 * Cv * rC4), "damping +10%": (Kv + dK4, 1.1 * Cv * rC4)}
    out["checks"] = {}
    for name, (Kc, Cc) in chk.items():
        lo, hi = stable_range(None, *H_tables(om, Kc, Cc, PATM))
        out["checks"][name] = ((hi - lo) / W0 - 1) * 100
    qs = []
    for p in pp:
        lo, hi = stable_range(None, *H_qs(p))
        qs.append((hi - lo) / W0 - 1 if np.isfinite(hi) else -1.0)
    out["qs"] = np.array(qs) * 100
    out["ranges"]["qs"] = stable_range(None, *H_qs(PATM))
    # shell guideway, 300 m/s, 1 atm in the tube (grid of the paper, 111 x 61, for the stable shares)
    kp, kd = np.arange(0, 110.001e3, 1e3), np.arange(0, 60.001e3, 1e3)
    out["kp"], out["kd"] = kp, kd
    key = "shell_V300_1atm"
    out["map_none"] = count_map(kp, kd, key)
    out["map_qs"] = count_map(kp, kd, key, *H_qs(PATM))
    out["map_rom"] = count_map(kp, kd, key, *H_tables(*tables_at(tab, PATM, corr["rom"]), PATM))
    out["map_3d"] = count_map(kp, kd, key, *H_tables(*tables_at(tab, PATM, corr["M4"]), PATM))
    out["map_ext"] = count_map(kp, kd, key, *H_tables(*tables_at(tab, PATM, corr["ext"]), PATM))
    return out


def stab_maps_fine():
    """The same maps on a finer grid (0.5 kV/m x 0.25 kV s/m), only for drawing the boundaries."""
    tab, corr = calibrated_tables()
    kp, kd = np.arange(0, 110.001e3, 0.5e3), np.arange(0, 60.001e3, 0.25e3)
    key = "shell_V300_1atm"
    out = dict(kp=kp, kd=kd)
    out["map_none"] = count_map(kp, kd, key)
    out["map_qs"] = count_map(kp, kd, key, *H_qs(PATM))
    out["map_rom"] = count_map(kp, kd, key, *H_tables(*tables_at(tab, PATM, corr["rom"]), PATM))
    out["map_3d"] = count_map(kp, kd, key, *H_tables(*tables_at(tab, PATM, corr["M4"]), PATM))
    return out


def hbar(ax, y, x0, x1, h, c, zorder=3):
    g = np.linspace(0, 1, 128)[None, :]
    from matplotlib.colors import LinearSegmentedColormap as LSC
    cm = LSC.from_list("h", [hs.shade(c, 0.55), c, hs.shade(c, -0.2)])
    im = ax.imshow(g, extent=(x0, x1, y - h / 2, y + h / 2), cmap=cm, aspect="auto", zorder=zorder,
                   interpolation="bicubic")
    rect = Rectangle((x0, y - h / 2), x1 - x0, h, fc="none", ec=hs.shade(c, -0.5), lw=0.6, zorder=zorder + 0.1)
    ax.add_patch(rect)
    im.set_clip_path(rect)


def fig_stab():
    d = cached("stab_levels", stab_data)
    pp = d["p"]
    print("change of stable range (%) at", [f"{p:.0f}" for p in pp[[8, 12, 14, 15, 16]]], "Pa (rows of Table 6)")
    for k in ("qs",) + STAB_KEYS:
        print(f"  {k:6s}", np.round(d[k][[8, 12, 14, 15, 16]], 2))
    print("checks at 1 atm with the M4 calibration (%):", {k: round(float(v), 2) for k, v in d["checks"].items()})
    print("stable maps, share stable:", {k: round(float(np.mean(d[k] == 0)), 3)
                                         for k in ("map_none", "map_qs", "map_rom", "map_3d", "map_ext")})
    print("ranges at 1 atm (kV/m):", {k: np.round(np.array(v) / 1e3, 1) for k, v in d["ranges"].items()})
    _, cw = read_csv("stable_gain_width_vs_pressure.csv")            # quasi-steady: closed form, as in Table 6
    p_qs, qs = cw("p_Pa"), 100 * (cw("width_ratio_old") - 1)
    mf = cached("stab_maps_levels", stab_maps_fine)
    fig = hs.figure(83)
    a = hs.axes(fig, 13, 10, 46, 52)
    b = hs.axes(fig, 71, 10, 40, 52)
    c = hs.axes(fig, 133, 10, 31, 52, minor=False)
    # (a) change of the stable range against pressure
    hs.band_v(a, 70, 1000, c="#e3e7ec")
    a.text(265, 46, "near\nvacuum", fontsize=9, color="0.3", ha="center", va="top", linespacing=1.0)
    a.axhline(0, color="0.25", lw=0.8)
    a.semilogx(p_qs, qs, color=CQS, lw=1.6, ls=DASH, zorder=2)
    a.semilogx(pp, d["rom"], color=CROM, lw=1.5, ls=DASH, zorder=3)
    for m in MESH:
        a.semilogx(pp, d[m], color=CMESH[m], lw=1.9 if m == "M4" else 1.1, zorder=4 if m == "M4" else 3)
    a.semilogx(pp, d["ext"], color=CEXT, lw=1.2, ls=(0, (2.2, 1.4)), zorder=5)
    sel = pp >= 900
    hs.sphere(a, pp[sel], d["M4"][sel], C3D, ms=5.0)
    sq = p_qs >= 900
    hs.sphere(a, p_qs[sq][::2], qs[sq][::2], "#a9a9a9", ms=5.0)
    a.set_xlim(70, 1.3e5); a.set_ylim(-70, 50)
    p_axis(a, ticks=(100, 1e3, 1e4, 1e5), labels=("$10^2$", "$10^3$", "$10^4$", "$10^5$"))
    a.yaxis.set_major_locator(MultipleLocator(20))
    a.set_xlabel("Tube pressure $p$ (Pa)"); a.set_ylabel(r"Change of stable $K_p$ range (%)")
    a.annotate(f"+{d['M4'][-1]:.0f}% (M4)\n+{d['ext'][-1]:.0f}% (extrap.)", xy=(PATM, d["M4"][-1]), xytext=(2.6e4, 35),
               fontsize=9, color=C3D, fontweight="bold", ha="right", va="center", linespacing=1.05,
               arrowprops=dict(arrowstyle="-", lw=0.6, color=C3D))
    a.annotate(f"{qs[-1]:.0f}%".replace("-", "\u2212"), xy=(PATM, qs[-1]), xytext=(2.0e4, -60), fontsize=10,
               color="0.3", fontweight="bold", ha="right", va="center",
               arrowprops=dict(arrowstyle="-", lw=0.6, color="0.4"))
    hs.title(a, "a", r"rigid guideway, $K_d=20$ kV s/m")
    # (b) shell guideway, stability boundaries at 1 atm
    kp, kd = mf["kp"] / 1e3, mf["kd"] / 1e3
    b.contourf(kp, kd, (mf["map_3d"] == 0).astype(float), levels=[0.5, 1.5], colors=["#cfe0f3"], zorder=1)
    import matplotlib as mpl
    with mpl.rc_context({"hatch.color": "0.62", "hatch.linewidth": 0.5}):
        b.contourf(kp, kd, (mf["map_qs"] == 0).astype(float), levels=[0.5, 1.5], colors=["none"], hatches=["////"],
                   zorder=1.5)
    for key, col_, ls, lw in (("map_none", CNO, DOT, 1.1), ("map_qs", CQS, DASH, 1.4), ("map_rom", CROM, DASH, 1.4),
                              ("map_3d", C3D, "-", 1.9)):
        b.contour(kp, kd, (mf[key] == 0).astype(float), levels=[0.5], colors=[col_], linestyles=[ls],
                  linewidths=lw, zorder=3)
    b.set_xlim(0, 110); b.set_ylim(0, 60)
    b.xaxis.set_major_locator(MultipleLocator(25)); b.yaxis.set_major_locator(MultipleLocator(20))
    b.set_xlabel(r"$K_p$ (kV/m)"); b.set_ylabel(r"$K_d$ (kV s/m)")
    b.text(72, 24, "stable", fontsize=10, color=C3D, ha="center", va="center")
    b.text(84, 55.5, "QS: stable", fontsize=9, color="0.25", ha="center", va="center",
           bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
    hs.title(b, "b", "shell, 300 m/s, 1 atm")
    # (c) stable Kp interval at 1 atm, rigid guideway, Kd = 20 kV s/m
    rows = [("no air", d["range0"], CNO, None), ("QS", d["ranges"]["qs"], CQS, qs[-1]),
            ("ROM", d["ranges"]["rom"], CROM, d["rom"][-1])]
    rows += [(f"3D, {m}", d["ranges"][m], CMESH[m], d[m][-1]) for m in MESH]
    rows += [("extrap.", d["ranges"]["ext"], CEXT, d["ext"][-1])]
    lo0, hi0 = np.array(d["range0"]) / 1e3
    c.axvspan(lo0, hi0, color="#e6e9ee", lw=0, zorder=0)
    for i, (lab, (lo, hi), col_, chg) in enumerate(rows):
        y = len(rows) - 1 - i
        hbar(c, y, lo / 1e3, hi / 1e3, 0.62, col_)
        s = f"{lo / 1e3:.1f}\u2013{hi / 1e3:.1f}" if chg is None else f"{chg:+.0f}%".replace("-", "\u2212")
        c.text(hi / 1e3 + 1.2, y, s, fontsize=9, va="center", ha="left")
    c.set_yticks(range(len(rows))); c.set_yticklabels([r[0] for r in rows][::-1], fontsize=9)
    c.tick_params(axis="y", which="both", right=False, length=0)
    c.set_ylim(-0.6, len(rows) - 0.4); c.set_xlim(0, 75)
    c.xaxis.set_major_locator(MultipleLocator(25)); c.xaxis.set_minor_locator(MultipleLocator(5))
    c.set_xlabel(r"Stable $K_p$ (kV/m)")
    hs.title(c, "c", "rigid, 1 atm")
    hs.finish_axes(a, b, c)
    hd = [hs.line(CMESH["M1"], 1.1), hs.line(CMESH["M2"], 1.1), hs.line(CMESH["M3"], 1.1),
          hs.Sphere(C3D, 5.0, line=C3D, lw=1.9), hs.line(CEXT, 1.2, (0, (2.2, 1.4))), hs.line(CROM, 1.5, DASH),
          hs.Sphere("#a9a9a9", 5.0, line=CQS, lw=1.6, ls=DASH), hs.line(CNO, 1.1, DOT)]
    hs.legend_top(fig, hd, ["3D-calibrated, M1", "M2", "M3", "M4 (finest)", "damping extrapolated", "ROM",
                            "quasi-steady (QS)", "no air"], 83, ncol=4, handlelength=2.0, columnspacing=1.3)
    hs.save(fig, "fig12_stability_with_air")


# =====================================================================================================
# Coupled time-domain check
# =====================================================================================================
def coupled_data(level="medium"):
    """Coupled time-domain checks: the ROM run of code/coupled_check.py and the two-way coupled 3D runs of
    code/gpu/run_coupled.py on one mesh, each with the linear response of chi(s) for the H(s) of the same air
    model and with the oscillatory root of chi(s), H continued to first order off the imaginary axis."""
    sys.path.insert(0, os.path.join(ROOT, "code", "gpu"))
    import compare_coupled as cpl
    import coupled_check as cck
    rom = pickle.load(open(os.path.join(RAW, "coupled", "coupled_1atm_analysis.pkl"), "rb"))
    K0, om, H = cck.identified_H()
    for r in rom:
        s_pk, _ = cpl.pk(r["Kp"], K0, om, H)
        s_c = cpl.continued(r["Kp"], K0, om, H, s_pk)
        r["sigma_root"], r["f_root"] = s_c.real, s_c.imag / 2 / np.pi
    K0, om, H = cpl.level_H(level)
    coef, _ = cck.rational_fit(K0, om, H)
    an = np.load(os.path.join(GPU, level, "coupled_analysis.npz"))
    r3 = []
    for i, Kp in enumerate(an["Kp"]):
        if round(Kp / 1e3) not in (30, 48, 60):
            continue
        d = np.load(os.path.join(GPU, level, f"cpl_kp{Kp / 1e3:g}", "coupled.npz"))
        t, tk = d["t"], float(d["t_kick"])
        m_ = (t >= tk) & (t <= cpl.T_VALID + 1e-9)
        step = max(1, int(m_.sum() // 4000))
        tt, z = (t[m_] - tk)[::step], d["z"][m_][::step]
        tt[0] = 0.0
        r3.append(dict(Kp=float(Kp), t=tt, z=z, z_lin=cck.linear_response(Kp, cpl.KD, coef, tt),
                       z_noair=cck.linear_response(Kp, cpl.KD, np.zeros(len(coef)), tt),
                       sigma_cpl=float(an["sigma_cpl"][i]), sigma_root=float(an["sigma_cont"][i]),
                       sigma_noair=float(an["sigma_noair"][i]), f_cpl=float(an["f_cpl"][i]), f_root=float(an["f_cont"][i])))
    return rom, r3


def fig_coupled():
    rom, r3 = cached("coupled_rows", coupled_data)
    for name, res in (("ROM", rom), ("3D, M2", r3)):
        print(f"coupled check, {name}: Kp, sigma coupled, root (continued), no air, f coupled, f root")
        for r in res:
            print(f"   {r['Kp'] / 1e3:.0f}  {r['sigma_cpl']:+.4f}  {r['sigma_root']:+.4f}  {r['sigma_noair']:+.4f}  "
                  f"{r['f_cpl']:.4f}  {r['f_root']:.4f}")
    fig = hs.figure(131)
    rows = [[hs.axes(fig, 14 + k * 51.5, y0, 46, 44) for k in range(3)] for y0 in (71, 10)]
    for row, (axs, res, tag, t_max) in enumerate(zip(rows, (rom, r3), ("ROM", "3D, M2"), (2.0, 1.65))):
        lim = 1.15 * max(np.abs(1e3 * r["z_noair"][r["t"] <= t_max]).max() for r in res)
        lim = max(lim, 1.05 * max(np.abs(1e3 * r["z"]).max() for r in res))
        for k, (ax, r) in enumerate(zip(axs, res)):
            t = r["t"]
            ax.axhline(0, color="0.6", lw=0.5, zorder=0)
            ax.plot(t, 1e3 * r["z_noair"], color="0.55", lw=0.8, ls=DOT, zorder=2)
            ax.plot(t, 1e3 * r["z"], color=C3D, lw=1.3, zorder=3)
            ax.plot(t, 1e3 * r["z_lin"], color=CROM, lw=1.0, ls=DASH, zorder=4)
            # growth envelope of the coupled response, from the fitted growth rate
            A0 = np.abs(1e3 * r["z"][(t > 0.1) & (t < 0.25)]).max()
            env = A0 * np.exp(r["sigma_cpl"] * (t - 0.12))
            m_ = t > 0.1
            for sgn in (1, -1):
                ax.plot(t[m_], sgn * env[m_], color=C3D, lw=0.7, ls=(0, (2, 1.5)), alpha=0.8, zorder=2)
            ax.set_xlim(0, 2.0 if row == 0 else 1.7); ax.set_ylim(-lim, lim)
            ax.xaxis.set_major_locator(MultipleLocator(0.5)); ax.xaxis.set_minor_locator(MultipleLocator(0.1))
            ax.set_xlabel("Time after kick (s)")
            stab = r["sigma_cpl"] < 0
            hs.title(ax, "abcdef"[3 * row + k], rf"{tag}, $K_p={r['Kp'] / 1e3:.0f}$ kV/m")
            bx = dict(fc="white", ec="none", alpha=0.85, pad=0.6)
            hs.note(ax, 0.04, 0.94, rf"$\sigma$ = {r['sigma_cpl']:+.3f} s$^{{-1}}$".replace("-", "\u2212"), fs=9, va="top",
                    bbox=bx, zorder=8)
            hs.note(ax, 0.04, 0.83, rf"root of $\chi(s)$: {r['sigma_root']:+.3f}".replace("-", "\u2212"), fs=9, va="top",
                    color=CROM, bbox=bx, zorder=8)
            hs.note(ax, 0.04, 0.06, rf"no air: {r['sigma_noair']:+.3f}".replace("-", "\u2212"), fs=9, va="bottom",
                    color="0.4", bold=False, bbox=bx, zorder=8)
            hs.note(ax, 0.96, 0.06, "decays" if stab else "grows", fs=9, ha="right", va="bottom",
                    color=C3D if stab else CSH, bbox=bx, zorder=8)
        axs[0].set_ylabel("Heave $u$ (mm)")
        for ax in axs[1:]:
            ax.set_yticklabels([])
        hs.finish_axes(*axs)
    hd = [hs.line(C3D, 1.3), hs.line(CROM, 1.0, DASH), hs.line("0.55", 0.8, DOT), hs.line(C3D, 0.7, (0, (2, 1.5)))]
    hs.legend_top(fig, hd, ["air model and vehicle, coupled", r"linear model with $H(s)$", "no air",
                            r"envelope $e^{\sigma t}$"], 131, ncol=4, handlelength=2.0, columnspacing=1.2)
    hs.save(fig, "fig13_coupled_check")


# =====================================================================================================
# Heave and pitch
# =====================================================================================================
def pitch_data(level="medium"):
    """Vehicle with heave and pitch (code/gpu/pitch_levels.py) on one mesh, 1 atm, Kd = 20 kV s/m: stable Kp range
    against the frequency ratio (pitch_fscan_<level>.csv), growth rate of the least damped oscillatory root against
    Kp for heave alone and for heave and pitch, and the growth rates fitted to the coupled 3D runs (heave alone:
    <level>/coupled_analysis.npz; heave and pitch: coupled2_<level>.csv, when the runs exist)."""
    sys.path.insert(0, os.path.join(ROOT, "code", "gpu"))
    import pitch_levels as pl
    f, K, C, K0, p, mot = pl.identify_level(level, verbose=False)
    J0 = pl.M * pl.L_POD ** 2 / 12
    sc = np.loadtxt(os.path.join(GPU, f"pitch_fscan_{level}.csv"), delimiter=",")
    kp = np.arange(40e3, 56.01e3, 1e3)
    zero = np.zeros_like(K)
    out = dict(level=level, scan=sc, kp=kp,
               s_heave=np.array([pl.single_mode(f, K, C, K0, PATM, k, "heave").real for k in kp]),
               s_noair=np.array([pl.single_mode(f, zero, zero, np.zeros((2, 2)), 0.0, k, "heave").real for k in kp]),
               s_cpl={jr: np.array([max(s.real for s, _ in pl.modes(f, K, C, K0, PATM, k, J=jr * J0)) for k in kp])
                      for jr in (1.0, 1.5)},
               rng={m: pl.exact_range(f, K, C, K0, PATM, mode=m) for m in ("heave", "pitch", "coupled")},
               rng0=pl.exact_range(f, K, C, K0, 0.0, mode="heave"),
               rng_trim=pl.exact_range(f, K, C, K0, PATM, mode="heave",
                                       trim=1.0 - pl.static_lift(level, p) * PATM / (pl.M * 9.81)))
    an = np.load(os.path.join(GPU, level, "coupled_analysis.npz"))
    out["run_heave"] = np.stack((an["Kp"], an["sigma_cpl"]), 1)
    fn = os.path.join(GPU, f"coupled2_{level}.csv")
    out["run_cpl"] = np.atleast_2d(np.loadtxt(fn, delimiter=",")) if os.path.exists(fn) else np.zeros((0, 11))
    return out


def fig_pitch():
    d = cached("pitch_rows", pitch_data)
    sc, kp = d["scan"], d["kp"] / 1e3
    lo0, hi0 = (v / 1e3 for v in d["rng0"])
    print("heave and pitch, 1 atm (exact boundaries, kV/m): no air %.2f-%.2f; " % (lo0, hi0)
          + "; ".join(f"{m} {d['rng'][m][0] / 1e3:.2f}-{d['rng'][m][1] / 1e3:.2f}" for m in ("heave", "pitch", "coupled")))
    i1 = int(np.argmin(np.abs(sc[:, 0] - 1.0)))
    print("  frequency ratio 1: %.1f-%.1f, re-trimmed %.1f-%.1f; smallest upper bound of the scan %.1f (re-trimmed %.1f)"
          % (sc[i1, 2], sc[i1, 3], sc[i1, 4], sc[i1, 5], sc[:, 3].min(), sc[:, 5].min()))
    fig = hs.figure(73)
    a, b = hs.axes(fig, 14, 13, 66, 44), hs.axes(fig, 97, 13, 66, 44)
    CT, CDET = "#e08e0b", "#2a8c82"                  # re-trimmed magnets (a); frequencies apart (b)
    # (a) stable range against the frequency ratio
    a.axhspan(lo0, hi0, color="0.88", lw=0, zorder=0)
    for y in (lo0, hi0):
        a.axhline(y, color=CNO, lw=0.9, ls=DOT, zorder=2)
    a.axhline(d["rng"]["heave"][1] / 1e3, color="0.45", lw=0.9, ls=DASH, zorder=2)
    a.fill_between(sc[:, 0], sc[:, 2], sc[:, 3], color=CBAND, alpha=0.55, lw=0, zorder=1)
    a.plot(sc[:, 0], sc[:, 3], color=C3D, lw=1.6, zorder=4)
    a.plot(sc[:, 0], sc[:, 2], color=C3D, lw=1.6, zorder=4)
    a.plot(sc[:, 0], sc[:, 5], color=CT, lw=1.3, ls=(0, (5, 1.5, 1.2, 1.5)), zorder=5)
    a.plot(sc[:, 0], sc[:, 4], color=CT, lw=1.3, ls=(0, (5, 1.5, 1.2, 1.5)), zorder=5)
    a.set_xscale("log")
    a.set_xlim(0.5, 2.0); a.set_ylim(0, 60)
    a.xaxis.set_major_locator(FixedLocator([0.5, 0.7, 1.0, 1.4, 2.0])); a.xaxis.set_minor_locator(FixedLocator([0.6, 0.8, 0.9, 1.2, 1.7]))
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); a.xaxis.set_minor_formatter(NullFormatter())
    a.yaxis.set_major_locator(MultipleLocator(10)); a.yaxis.set_minor_locator(MultipleLocator(5))
    a.set_xlabel(r"Frequency ratio of pitch and heave, $\sqrt{M r_m^2/J}$"); a.set_ylabel(r"$K_p$ (kV/m)")
    hs.title(a, "a", "stable range")
    hs.note(a, 0.03, (0.5 * (lo0 + hi0)) / 60, "stable without air", fs=9, color="0.35", bold=False)
    # (b) growth rate of the least damped mode
    b.axhline(0, color="0.6", lw=0.5, zorder=0)
    b.plot(kp, d["s_noair"], color=CNO, lw=0.9, ls=DOT, zorder=2)
    b.plot(kp, d["s_heave"], color="0.45", lw=1.1, ls=DASH, zorder=3)
    b.plot(kp, d["s_cpl"][1.0], color=C3D, lw=1.6, zorder=4)
    b.plot(kp, d["s_cpl"][1.5], color=CDET, lw=1.3, ls=(0, (7, 1.6)), zorder=4)
    rh = d["run_heave"]
    m_ = (rh[:, 0] >= 40e3) & (rh[:, 0] <= 56e3)
    b.plot(rh[m_, 0] / 1e3, rh[m_, 1], "s", ms=5.0, mfc="white", mec="0.3", mew=1.0, zorder=6)
    rc = d["run_cpl"]
    for jr, c in ((1.0, C3D), (1.5, CDET)):
        r = rc[np.isclose(rc[:, 0], jr)]
        if r.size:
            kps = np.unique(r[:, 1])
            hs.sphere(b, kps / 1e3, [r[r[:, 1] == k, 3].max() for k in kps], c, ms=6.0)
    b.set_xlim(40, 56); b.set_ylim(-0.25, 0.4)
    b.xaxis.set_major_locator(MultipleLocator(4)); b.xaxis.set_minor_locator(MultipleLocator(1))
    b.yaxis.set_major_locator(MultipleLocator(0.1)); b.yaxis.set_minor_locator(MultipleLocator(0.05))
    b.set_xlabel(r"$K_p$ (kV/m)"); b.set_ylabel(r"Growth rate $\sigma$ (s$^{-1}$)")
    hs.title(b, "b", "least damped mode")
    hs.finish_axes(a, b)
    hd = [hs.line(CNO, 0.9, DOT), hs.line("0.45", 1.1, DASH), hs.line(C3D, 1.6), hs.line(CT, 1.3, (0, (5, 1.5, 1.2, 1.5))),
          hs.line(CDET, 1.3, (0, (7, 1.6))), hs.Sphere(C3D, 6.0),
          Line2D([], [], ls="none", marker="s", ms=5, mfc="white", mec="0.3", mew=1.0)]
    # two rows, filled column by column
    order = [0, 4, 1, 5, 2, 6, 3]
    labels = ["no air", "heave alone", "heave and pitch", "magnets re-trimmed", "frequency ratio 0.82",
              "coupled 3D runs", "coupled 3D, heave alone"]
    hs.legend_top(fig, [hd[i] for i in order], [labels[i] for i in order], 73, ncol=4, handlelength=2.0,
                  columnspacing=1.0)
    hs.save(fig, "fig14_heave_pitch")


# =====================================================================================================
# Appendix B: ROM against 1D gas dynamics
# =====================================================================================================
def fig_romver():
    import hyperloop_tube_ems.gasdyn as gd
    from hyperloop_tube_ems.aero_rom import PodTube
    pts = []
    snapsB = None
    for fn in ("verif_A", "verif_B"):
        o = pickle.load(open(os.path.join(RAW, fn + ".pkl"), "rb"))
        t = o["t"]
        for bi, name in enumerate(o["names"]):
            if not name.startswith("beta"):
                snapsB = (o, bi)
                continue
            m_ = (t > 0.6) & (t <= 0.8)
            pf = o["p_front"][m_, bi].mean() / float(np.atleast_1d(o["p_inf"])[0] if np.ndim(o["p_inf"]) == 0
                                                       else o["p_inf"][bi])
            xs = o["x_shock"][:, bi]
            ok = (t > 0.4) & np.isfinite(xs)
            us = -np.polyfit(t[ok], xs[ok], 1)[0] if ok.sum() > 10 and np.ptp(xs[ok]) > 5 else np.nan
            pts.append((float(name.split("=")[1]), pf, us))
    pts = np.array(sorted(pts))
    print("ROM verification points (beta, p21, Us):", np.round(pts, 3).tolist())
    b_ch = gd.choking_blockage(300.0 / np.sqrt(1.4 * 287.05 * 293.15))
    pts = pts[pts[:, 0] > b_ch]                                     # choked cases only (Table 2 and the text)
    bb = np.linspace(b_ch, 0.8, 300)
    an = [gd.leaky_piston(b, 300.0) for b in bb]
    p21 = np.array([x["p21"] for x in an])
    Us = np.array([x["Us_rel"] for x in an])
    fig = hs.figure(70)
    axs = [hs.axes(fig, 13 + k * 56.0, 10, 38, 46) for k in range(3)]
    a, b, c = axs
    settled = pts[:, 0] != 0.03
    for ax, y_an, y_pt, ttl, ylab in ((a, p21, pts[:, 1], "pressure ahead of the pod",
                                       r"$p_{\mathrm{front}}/p_{\mathrm{tube}}$"),
                                      (b, Us, pts[:, 2], "precursor shock", "Shock speed, pod frame (m/s)")):
        ax.axvline(b_ch, color="0.5", lw=0.7, ls=DOT)
        ax.plot(bb, y_an, color=CNO, lw=1.6, zorder=2)
        hs.sphere(ax, pts[settled, 0], y_pt[settled], CROM, ms=6.0)
        ax.plot(pts[~settled, 0], y_pt[~settled], "o", ms=6.0, mfc="white", mec=CROM, mew=1.0, zorder=5)
        ax.set_xlim(0, 0.8); ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.set_xlabel(r"Blockage ratio $\beta$"); ax.set_ylabel(ylab)
        hs.title(ax, "ab"[ax is b], ttl)
    a.set_ylim(0.9, 2.6); b.set_ylim(30, 230)
    a.text(b_ch + 0.02, 2.5, "isentropic\nchoking limit", fontsize=9, color="0.35", va="top", linespacing=1.0)
    # (c) Mach number in the gap against the Fanno line
    o, bi = snapsB
    sn = o["snaps"][-1]
    xc = o["xc"]
    rho, u, w, p, A = (sn[k][bi] for k in ("rho", "u", "w", "p", "A"))
    Mx = ((np.sqrt(u ** 2 + w ** 2) / np.sqrt(1.4 * p / rho)) * A).sum(0) / A.sum(0)
    geo = PodTube(beta=0.5)
    Dh = 2 * (geo.R - geo.r_p)
    x_end = geo.L - geo.Lt
    xf = np.linspace(geo.Ln, x_end - 1e-3, 200)
    Mf = np.array([gd.mach_subsonic_from_fanno(4 * 0.005 * (x_end - x) / Dh) for x in xf])
    sel = (xc >= geo.Ln) & (xc <= x_end)
    c.plot(xf, Mf, color=CNO, lw=1.6, zorder=2)
    hs.sphere(c, xc[sel][::4], Mx[sel][::4], CROM, ms=5.0)
    c.set_xlim(2, 18); c.set_ylim(0.5, 1.05)
    c.xaxis.set_major_locator(MultipleLocator(5)); c.yaxis.set_major_locator(MultipleLocator(0.1))
    c.set_xlabel("Distance from the nose (m)"); c.set_ylabel("Mach number in the gap")
    hs.note(c, 0.05, 0.92, f"inlet: {np.interp(geo.Ln + 0.25, xc, Mx):.3f}\n(Fanno {Mf[0]:.3f})", fs=9, va="top")
    hs.title(c, "c", r"friction, $c_f=0.005$")
    hs.finish_axes(*axs)
    hd = [hs.line(CNO, 1.6), hs.Sphere(CROM, 6.0), hs.Sphere("white", 6.0)]
    hs.legend_top(fig, [hd[0], hd[1], Line2D([], [], ls="none", marker="o", ms=6, mfc="white", mec=CROM)],
                  ["1D theory (leaky piston; Fanno line)", "reduced-order model", "transient not yet decayed"],
                  70, ncol=3, columnspacing=1.5)
    hs.save(fig, "figB1_rom_verification")


FIGS = dict(waves=fig_waves, maps=fig_maps, static=fig_static, dynrom=fig_dynrom, surface=fig_surface,
            origin=fig_origin, dyn3d=fig_dyn3d, damp=fig_damp_origin, stab=fig_stab, coupled=fig_coupled,
            pitch=fig_pitch, romver=fig_romver)


def draw_v2(bases):
    """Current figures (30 Dec 2026): make_figs.py v2 [base ...] calls draw() of the modules in figs_v2/."""
    import importlib
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs_v2")
    sys.path.insert(0, d)
    for b in bases or sorted(f[:-3] for f in os.listdir(d) if f.startswith("fig") and f.endswith(".py")):
        importlib.import_module(b).draw()


if __name__ == "__main__":
    hs.setup()
    if sys.argv[1:2] == ["v2"]:
        draw_v2(sys.argv[2:])
        sys.exit()
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
