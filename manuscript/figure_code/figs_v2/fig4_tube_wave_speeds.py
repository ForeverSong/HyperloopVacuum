"""Fig. 4: wave speeds of the tube (redesign of make_figs.fig_waves, 30 Dec 2026).

Message: the ovalising shell wave (n = 2) is the slowest wave of the tube, 432 m/s against 1093 m/s for the beam, and
a thinner wall brings its critical speed into the operating range before the tube buckles.

Data, as in make_figs.fig_waves: results_raw/figcache/waves.pkl (make_figs.waves_data) and
tables/critical_speed_vs_wall_thickness.csv (1 mm grid). The wall thickness at which the n = 2 critical speed under vacuum
equals 333.3 and 300 m/s comes from a root search on the shell model that made the table (Tube.crit_speed); the same
function refines the n = 2 vacuum curve between 14 and 20 mm, where the 1 mm grid shows kinks.
Run:  python manuscript/figure_code/figs_v2/fig4_tube_wave_speeds.py     (output folder: HL_OUT_DIR)
"""
import os
import sys

import numpy as np
from matplotlib.ticker import FixedLocator, MultipleLocator, NullFormatter
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hlstyle as hs
import make_figs as mf
from hyperloop_tube_ems.shell import Tube

OPERATING = (250.0, 333.3)                       # operating speeds, m/s (as in make_figs.fig_waves)
QP_AT = (14, 15, 20, 22, 28, 33, 38, 43)         # wall thicknesses (mm) at which the quarter-power law is marked


def c2_vacuum(R, h_mm):
    """n = 2 critical speed (m/s) of the shell model with 100 Pa inside, as in the table and in make_figs.waves_data."""
    return float(Tube(R, h_mm * 1e-3).crit_speed(2, mf.PATM - 100.0)[0])


def draw():
    d = mf.cached("waves", mf.waves_data)
    _, col = mf.read_csv("critical_speed_vs_wall_thickness.csv")
    crit = {k: d[k + "_crit"] for k in ("beam", "n0", "n4", "n3", "n2", "n2atm")}      # (speed, wavelength)
    heq = d["h"] * 1e3

    fig = hs.figure(68)
    a = hs.axes(fig, 13, 10.5, 68, 50.5)
    b = hs.axes(fig, 86, 10.5, 68, 50.5)
    a.set_xscale("log"); a.set_xlim(0.3, 300)
    b.set_xlim(12, 45)
    for ax in (a, b):
        ax.set_ylim(0, 1400)
        ax.yaxis.set_major_locator(MultipleLocator(250))
    hs.band(a, *OPERATING, f"operating speeds, {OPERATING[0]:.0f}\u2013{OPERATING[1]:.0f} m/s", axis="y")
    b.tick_params(labelleft=False)

    # ---------------------------------------------------------------- (a) phase velocity against wavelength
    lam = d["lam"]
    for key in ("n0", "n4", "n3"):
        a.plot(lam, d[key], **hs.ROLE["shell_other"])
    a.plot(lam, d["beam"], **hs.ROLE["beam"])
    a.plot(lam, d["n2atm"], **hs.ROLE["shell_var"])
    a.plot(lam, d["n2"], **hs.ROLE["shell"])
    colour = dict(beam=hs.CLIT, n0=hs.CSH2, n4=hs.CSH2, n3=hs.CSH2, n2=hs.CSH)
    for key, c in colour.items():
        hs.dots(a, crit[key][1], crit[key][0], c, ms=hs.MS_KEY if key == "n2" else hs.MS)
    a.set_xticks([1, 10, 100]); a.set_xticklabels(["1", "10", "100"])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("Wavelength (m)"); a.set_ylabel("Speed (m/s)", labelpad=0.5)

    def hump(key):
        """Local maximum of a branch between the short-wave minimum and its critical wavelength."""
        ok = (lam > crit["n0"][1]) & (lam < crit[key][1])
        i = np.where(ok)[0][np.argmax(d[key][ok])]
        return lam[i], d[key][i]
    hs.label(a, *hump("n2"), "$n=2$, ovalising", c=hs.CSH, ha="center", va="bottom", dx=17, dy=2.5)
    for key, dx in (("n3", 3), ("n4", 9)):
        hs.label(a, *hump(key), f"$n={key[1]}$", c=hs.TXT2, ha="center", va="bottom", dx=dx, dy=1)
    i0 = np.argmin(np.abs(np.where(lam > crit["n0"][1], d["n0"], np.inf) - 1000.0))
    hs.label(a, lam[i0], d["n0"][i0], "$n=0$", c=hs.TXT2, ha="right", dx=-4)
    cc, lc = crit["beam"]
    hs.label(a, lc, cc, f"beam\n{cc:.0f}", c=hs.TXT2, fs=hs.FS_N, ha="left", va="top", dx=3, dy=-5)
    cc, lc = crit["n2"]
    hs.value(a, lc, cc, f"{cc:.0f} m/s", ha="left", va="baseline", dx=7, dy=-5.5)
    hs.key(fig, [hs.line(hs.CSH, hs.LW_LEAD), hs.line(hs.CSH, hs.LW_MODEL, hs.DASH)],
           ["100 Pa inside", "1 atm inside"], 16.0, 13.5)
    hs.title(a, "a", "Phase velocity")

    # ---------------------------------------------------------------- (b) critical speed against wall thickness
    h, c2 = col("h_mm"), col("c_n2_vac")
    hb = (mf.PATM * 1.1554 ** 3 * 12 * (1 - 0.09) / (3 * 210e9)) ** (1 / 3) * 1e3       # as in make_figs.fig_waves
    b.fill_between([hb, b.get_xlim()[1]], *OPERATING, color=hs.F_CONTEXT, lw=0, zorder=-5)     # operating speeds, unbuckled tube
    b.plot([hb, hb], [0, b.get_ylim()[1]], color=hs.INK, lw=hs.LW_RULE, zorder=1)          # buckling limit
    hs.label(b, hb, 860, f"tube buckles\nbelow {hb:.1f} mm", c=hs.TXT2, fs=hs.FS_N, dx=2.5)
    ends = [(b.plot(h, col("c_beam_winkler"), **hs.ROLE["beam"])[0], "beam", hs.TXT2),
            (b.plot(h, col("c_tang"), **hs.ROLE["shell_other"])[0], "$n=0$", hs.TXT2),
            (b.plot(h, col("c_n3_vac"), **hs.ROLE["shell_other"])[0], "$n=3$", hs.TXT2)]
    ok = np.isfinite(c2)
    fine = np.arange(14.0, 20.0, 0.25)
    hf = np.r_[fine, h[h > 19.9]]
    cf = np.r_[[c2_vacuum(d["R"], x) for x in fine], c2[h > 19.9]]
    b.plot(h, col("c_n2_novac"), **hs.ROLE["shell_var"])
    ends.append((b.plot(hf, cf, **hs.ROLE["shell"])[0], "$n=2$", hs.CSH))
    for ln, s, c in ends:
        hs.end_label(b, ln, s, c=c)
    qp = col("quarter_power_pred")
    sel = np.isin(np.round(h), QP_AT) & np.isfinite(qp)
    b.plot(h[sel], qp[sel], ls="none", marker="o", ms=hs.MS_REF, mfc="white", mec=hs.INK, mew=hs.LW_BODY, zorder=7)
    k = np.where(sel)[0][QP_AT.index(33)]
    hs.label(b, h[k], qp[k], "quarter-power law", fs=hs.FS_N, ha="center", va="top", dy=-10, leader=(h[k], qp[k] - 22))
    # the equivalent tube: the cut of this panel shown in (a), with the minima of (a) as dots
    b.plot([heq, heq], [crit["n2"][0], b.get_ylim()[1]], color=hs.RULE, lw=hs.LW_RULE, zorder=1)
    hs.label(b, heq, b.get_ylim()[1], f"equivalent tube,\n{heq:.1f} mm", c=hs.TXT2, fs=hs.FS_N, va="top", dx=3, dy=-6)
    for key, c in colour.items():
        if key != "n4":
            hs.dots(b, heq, crit[key][0], c)
    # where the ovalising wave enters the operating range
    hx = {cv: brentq(lambda x: c2_vacuum(d["R"], x) - cv, 15.0, 20.0, xtol=1e-4) for cv in (333.3, 300.0)}
    for cv, x in hx.items():
        b.plot([x, x], [0, cv], color=hs.RULE, lw=hs.LW_RULE, zorder=1)
        hs.dots(b, x, cv, hs.CSH, ms=hs.MS_KEY if cv > 320 else hs.MS)
    hs.value(b, hx[333.3], 185, f"333 m/s at {hx[333.3]:.1f} mm", dx=4)
    hs.label(b, hx[333.3], 75, f"300 m/s at {hx[300.0]:.1f} mm", c=hs.TXT2, fs=hs.FS_N, dx=4)
    b.xaxis.set_major_locator(FixedLocator([15, 25, 35, 45]))
    b.set_xlabel("Wall thickness $h$ (mm)")
    hs.title(b, "b", "Critical speed")

    print("critical speeds (m/s) at wavelength (m):", {k: (round(float(v[0]), 1), round(float(v[1]), 1)) for k, v in crit.items()})
    print("R %.4f m, h_eq %.3f mm, buckling %.2f mm" % (d["R"], heq, hb), "| thickness at speed:",
          {k: round(v, 3) for k, v in hx.items()})
    print("shell model against table at 14-19 mm:", [(int(round(x)), round(c2_vacuum(d["R"], x) - y, 3))
          for x, y in zip(h[ok], c2[ok]) if x < 19.5], "| 1200 km/h at %.3f mm" %
          brentq(lambda x: c2_vacuum(d["R"], x) - 1200 / 3.6, 15.0, 20.0, xtol=1e-4))
    at = {k: round(float(np.interp(heq, h[np.isfinite(col(c))], col(c)[np.isfinite(col(c))])), 1) for k, c in
          dict(beam="c_beam_winkler", n0="c_tang", n3="c_n3_vac", n2="c_n2_vac").items()}
    print("table at h_eq:", at, "| quarter-power law / shell:", np.round(qp[sel] / c2[sel], 4))
    return hs.save(fig, "fig4_tube_wave_speeds", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
