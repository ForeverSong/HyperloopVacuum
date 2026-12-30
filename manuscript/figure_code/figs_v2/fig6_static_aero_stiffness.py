"""Fig. 6: static heave stiffness of the air from the reduced-order model (design system of 30 Dec 2026).

(a) destabilising stiffness -K against tube pressure, ROM with free cross-flow and quasi-steady estimate, with the
    magnet stiffness as yardstick; (b) K/p with free and with blocked cross-flow.
All data come from make_figs.static_data() and the constants KDELTA, QS_KP; every printed number is computed here.
Run:  python figs_v2/fig6_static_aero_stiffness.py   (HL_OUT_DIR selects the output folder)
"""
import os
import sys

import numpy as np
from matplotlib import transforms
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import hlstyle as hs          # noqa: E402
import make_figs as mf        # noqa: E402

XLIM = (5.5, 1.85e5)                              # the end markers stand clear of the side ticks


def sci(v, nd=1):
    """v as mathtext 'a x 10^b'."""
    e = int(np.floor(np.log10(abs(v))))
    return rf"{v / 10.0 ** e:.{nd}f}\times10^{{{e}}}"


def vbracket(ax, x, lo, hi, dx, s):
    """Vertical range with end ticks, dx points to the right of x (data), and its value to the right of it."""
    tr = transforms.offset_copy(ax.transData, fig=ax.figure, x=dx, y=0, units="points")
    kw = dict(transform=tr, clip_on=False, zorder=hs.Z["mark"], scalex=False, scaley=False)
    ax.plot([x, x], [lo, hi], color=hs.INK, lw=hs.LW_BODY, **kw)
    ax.plot([x, x], [lo, hi], ls="none", marker="_", ms=4.0, mec=hs.INK, mew=hs.LW_BODY, **kw)
    hs.value(ax, x, np.sqrt(lo * hi), s, dx=dx + 4)


def draw():
    K, blk = mf.static_data()
    P = np.array([10.0, 100.0, 1000.0, 10000.0, mf.PATM])
    free = np.array([K[f"viscous full p={p:g}"] for p in P[:-1]] + [K["viscous full p=101325"]])
    Pb = np.array(sorted(blk))
    mb = np.array([blk[p].mean() for p in Pb])
    ratio = -mf.QS_KP / free
    share = -free * P / mf.KDELTA
    print("free K/p (m):", np.round(free, 3))
    print("share of k_Delta:", share, "| quasi-steady at 1 atm:", mf.QS_KP * mf.PATM / mf.KDELTA)
    print("quasi-steady / ROM:", np.round(ratio, 2))
    for p in Pb:
        print(f"blocked, {p:g} Pa: windows", np.round(blk[p], 2), "mean", round(blk[p].mean(), 2))

    fig = hs.figure(68)
    a = hs.axes(fig, 13, 10.5, 74, 51)
    b = hs.axes(fig, 114, 10.5, 46, 51)

    # (a) destabilising stiffness against pressure
    OUT = 74 * hs.MM * 72 * np.log10(XLIM[1] / P[-1]) / np.log10(XLIM[1] / XLIM[0]) + 4   # points: 4 pt outside the frame
    a.set_yscale("log")
    a.set_ylim(10, 4e7)
    hs.p_axis(a, lim=XLIM)
    pp = np.array([P[0], P[-1]])
    a.plot(pp, mf.QS_KP * pp, **hs.ROLE["qs"])
    a.plot(P, -free * P, **hs.ROLE["rom"])
    hs.dots(a, P, -free * P, hs.CROM, marker="s")
    hs.ref_line(a, y=mf.KDELTA, text=r"magnet stiffness $k_\Delta$", side="left")
    hs.label(a, 3.0e3, mf.QS_KP * 3.0e3, "quasi-steady estimate", c=hs.TXT2, ha="right", va="bottom", dx=-3, dy=3)
    hs.label(a, 2.2e3, -free[2] * 2.2e3, "ROM, free cross-flow", c=hs.T_ROM, va="top", dx=5, dy=-3)
    hs.label(a, P[1], -free[1] * P[1], rf"${sci(share[1])}\,k_\Delta$", fs=hs.FS_N, va="top", dx=4, dy=-4)
    hs.label(a, P[-1], -free[-1] * P[-1], rf"{100 * share[-1]:.1f}% of $k_\Delta$", fs=hs.FS_N, va="top", dx=OUT, dy=-4)
    hs.label(a, P[-1], mf.QS_KP * P[-1], rf"{100 * mf.QS_KP * P[-1] / mf.KDELTA:.0f}% of $k_\Delta$", fs=hs.FS_N,
             va="bottom", dx=OUT, dy=4)
    vbracket(a, P[-1], -free[-1] * P[-1], mf.QS_KP * P[-1], OUT + 3, f"{ratio[-1]:.0f} times\nweaker")
    a.yaxis.set_major_locator(FixedLocator([10.0 ** k for k in range(1, 8)]))
    a.yaxis.set_minor_locator(LogLocator(subs=range(2, 10), numticks=99))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("Tube pressure $p$")
    a.set_ylabel(r"Destabilising stiffness $-K$ (N/m)")
    hs.title(a, "a", "Air stiffness")

    # (b) sign: free against blocked cross-flow
    hs.p_axis(b, lim=XLIM)
    b.set_xticks(10.0 ** np.arange(1, 6), ["", "100 Pa", "", "10 kPa", ""])     # name the operating pressure
    b.set_ylim(-10, 30)
    b.yaxis.set_major_locator(FixedLocator([-10, 0, 10, 20, 30]))
    hs.zero_line(b)
    hs.halfplanes(b, "restoring", "destabilising", x=0.01, ha="left")
    b.plot(P, free, **hs.ROLE["rom"])
    hs.dots(b, P, free, hs.CROM, marker="s")
    for p in Pb:
        hs.vrange(b, p, blk[p].min(), blk[p].max(), hs.CROM)
    hs.dots(b, Pb, mb, hs.CROM, marker="s", open=True)
    hs.label(b, Pb[0], blk[Pb[0]].max(), "blocked cross-flow", c=hs.T_ROM, va="top", dx=5)
    hs.label(b, P[2], free[2], "free cross-flow", c=hs.T_ROM, va="top", dx=0, dy=-4)
    hs.label(b, Pb[0], mb[0], f"+{mb[0]:.1f} m", dx=7)
    hs.value(b, P[1], free[1], hs.mtext(free[1]) + " m", ha="center", va="top", dy=-4)
    b.set_xlabel("Tube pressure $p$")
    b.set_ylabel("$K/p$ (m)")
    hs.title(b, "b", "Stiffness per unit pressure")
    return hs.save(fig, "fig6_static_aero_stiffness", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
