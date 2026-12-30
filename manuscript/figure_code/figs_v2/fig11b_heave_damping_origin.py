"""Fig. 12: where the heave damping arises, and what depends on the cell size.

(a) damping accumulated from the nose tip on M1-M4 (cumulative sum of the 40 strips of the pod);
(b) the whole pod and the nose against the background cell size, with the Richardson extrapolation of Eq. (12);
(c) throat, parallel section and tail against the cell size, on the same scale per millimetre as (b).
Data: make_figs.damp_sections() (results_raw/gpu/sections_<level>.csv) and the cell sizes of make_figs.gpu_levels().
"""
import os
import sys

import numpy as np
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hlstyle as hs
import make_figs as mf

UNIT = r"$C_a/p$ ($10^{-3}$ m s)"


def richardson(h, f):
    """Observed order and value at zero cell size from the three finest meshes (h decreasing): the procedure of
    Celik et al. (2008) for unequal refinement ratios, as code/gpu/summary_levels.richardson (Eq. (12))."""
    e21, e32 = f[-2] - f[-1], f[-3] - f[-2]
    r21, r32 = h[-2] / h[-1], h[-3] / h[-2]
    if e21 == 0 or e32 / e21 <= 0:
        raise ValueError("the three finest meshes do not converge monotonically")
    p = np.log(e32 / e21) / np.log(r21)
    for _ in range(200):
        q = abs(np.log(e32 / e21) + np.log((r21 ** p - 1) / (r32 ** p - 1))) / np.log(r21)
        if abs(q - p) < 1e-12:
            break
        p = q
    return p, f[-1] - e21 / (r21 ** p - 1)


def draw():
    S, L = mf.damp_sections(), mf.gpu_levels()
    ms = [m for m in mf.MESH if m in S]
    h0 = np.array([L[m]["h0"] for m in ms])
    reg = {m: [1e3 * S[m][1][(S[m][0] > x0) & (S[m][0] < x1)].sum() for _, x0, x1 in hs.REGIONS] for m in ms}
    nose, throat, par, tail = np.array([reg[m] for m in ms]).T
    whole = np.array([1e3 * S[m][1].sum() for m in ms])
    order, ext = richardson(h0, whole)
    for m, t in zip(ms, whole):
        x, C, _ = S[m]
        print(f"{m}: nose, throat, parallel, tail {np.round(reg[m], 2).tolist()}, whole {t:.2f}, share of the nose "
              f"{100 * reg[m][0] / t:.1f}%, per metre over 10-17 m {1e3 * C[(x > 10) & (x < 17)].sum() / 7:.3f}")
    print(f"nose {nose.min():.2f}-{nose.max():.2f}, mean {nose.mean():.2f}, within "
          f"{100 * np.abs(nose / nose.mean() - 1).max():.2f}%; zero cell size {ext:.2f} at order {order:.2f}, "
          f"{100 * (ext / nose.mean() - 1):+.1f}% from the mean of the nose, {100 * (ext / nose[-1] - 1):+.1f}% from M4")

    H = 66.0
    fig = hs.figure(H)
    y0, top = 10.5, H - 6.5
    a = hs.axes(fig, 13, y0, 86, top - 5.5 - y0)                          # 5.5 mm: pod ruler
    yb, yc, gap = (26.0, 44.0), (-1.5, 8.0), 8.0
    k = (top - y0 - gap) / (np.ptp(yb) + np.ptp(yc))                      # one scale (mm per unit) for (b) and (c)
    x0, w = 116.5, 33.0
    c = hs.axes(fig, x0, y0, w, k * np.ptp(yc))
    b = hs.axes(fig, x0, top - k * np.ptp(yb), w, k * np.ptp(yb))

    # (a) accumulated from the nose tip
    a.set_ylim(-2, 54)
    hs.pod_ruler(a)
    hs.zero_line(a)
    hs.band(a, 0, hs.LN)
    hs.ref_line(a, y=nose.mean())                                         # mean of the nose over the meshes
    for m in ms:
        x, C, _ = S[m]
        ln, = a.plot(np.r_[x - 0.25, x[-1] + 0.25], 1e3 * np.r_[0.0, np.cumsum(C)], **hs.mesh_role(m))
        if m in (ms[0], ms[-1]):
            hs.end_label(a, ln, m, dx=4)
    hs.dots(a, hs.LN, nose.mean(), hs.C3D, ms=hs.MS_KEY)
    hs.value(a, 6.15, 13.5, f"\u2009nose: {nose.min():.1f}\u2013{nose.max():.1f} on all meshes", leader=(hs.LN, nose.mean()))
    hs.label(a, 7.0, 49.0, "\u2009two weak shocks", c=hs.TXT2, fs=hs.FS_N, leader=(3.75, 47.0))
    a.xaxis.set_major_locator(MultipleLocator(5)); a.yaxis.set_major_locator(MultipleLocator(10))
    a.set_xlabel("Distance from the nose tip $x$ (m)"); a.set_ylabel("Accumulated " + UNIT)
    hs.title(a, "a", "Accumulated damping")

    # (b) whole pod and nose, (c) the regions behind the nose, against the cell size
    def series(ax, v, name, dy=0.0, size=None, lead=False):
        ax.plot(h0, v, color=hs.C3D, lw=hs.LW_MODEL, zorder=3)
        for hh, vv, m in zip(h0, v, ms):
            hs.dots(ax, hh, vv, hs.mesh_colour(m), ms=size)
        hs.label(ax, h0[0], v[0], name, dx=17.5 if lead else 14.5, dy=dy)
        if lead:                                                          # thin leader through the frame to the last point
            ax.annotate("", (h0[0], v[0]), xytext=(16.0, dy), textcoords="offset points", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=hs.RULE, lw=hs.LW_RULE, shrinkA=0, shrinkB=3.2), zorder=6.6)

    for ax in (b, c):
        ax.set_xlim(0, 0.112)
        ax.set_xticks([0, 0.05, 0.10])
    b.set_ylim(*yb); c.set_ylim(*yc)
    b.set_xticklabels([]); c.set_xticklabels(["0", "0.05", "0.10"])
    b.yaxis.set_major_locator(MultipleLocator(5)); c.yaxis.set_major_locator(MultipleLocator(5))
    hh = np.linspace(0, h0[-1], 60)
    b.plot(hh, ext + (whole[-1] - ext) * (hh / h0[-1]) ** order, **hs.ROLE["ext"])
    hs.ref_line(b, y=nose.mean())                                         # the level drawn in (a)
    series(b, nose, "nose")
    series(b, whole, "whole pod")
    hs.dots(b, 0, ext, hs.C3D, open=True, ms=hs.MS_KEY)
    hs.value(b, 0.0105, 37.2, f"{ext:.1f}", ha="left")
    b.plot([0.0025, 0.0095], [ext + 1.1, 36.3], color=hs.RULE, lw=hs.LW_RULE, zorder=hs.Z["rule"])
    for x, v, m in zip(h0, whole, ms):
        hs.label(b, x, v, m, c=hs.TXT2, fs=hs.FS_N, ha="center", va="top", dx=-0.5 if m == ms[0] else 4, dy=-7 if m == ms[0] else -4)
    hs.title(b, "b", "Whole pod, nose")
    hs.zero_line(c)
    series(c, throat, "throat", dy=5, lead=True)
    series(c, par, "parallel\nsection", dy=-3.5, lead=True)
    series(c, tail, "tail", dy=-7, lead=True, size=hs.MS_DENSE)                              # smaller, on top: it meets the parallel section on M4
    c.set_xlabel("Cell size $h_0$ (m)")
    hs.title(c, "c", "Behind the nose")
    fig.text((x0 - 8.8) / 166.0, 0.5 * (y0 + top) / H, "Contribution to " + UNIT, rotation=90, ha="center", va="center",
             fontsize=hs.FS)
    hs.save(fig, "fig11b_heave_damping_origin", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
