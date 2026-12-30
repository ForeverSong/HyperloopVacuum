"""Fig. 15 (fig14_heave_pitch): vehicle with heave and pitch, 1 atm, Kd = 20 kV s/m, 3D air forces of mesh M2.

(a) stable Kp range against the ratio of the pitch and heave frequencies, (b) close view of its upper limit where the
two frequencies coincide, (c) growth rate of the least damped mode: roots (lines) and two-way coupled 3D runs (discs).
Data: make_figs.pitch_data through its cache results_raw/figcache/pitch_rows.pkl, as in fig_pitch. The boundaries of
(a) and (b) are the roots of the same characteristic equation (pitch_levels.exact_range, identified forces of M2) on a
fine grid of frequency ratios, cache pitch_fscan_exact.pkl; they are checked against the stored scan
results_raw/gpu/pitch_fscan_medium.csv (gain step 0.1 kV/m)."""
import os
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullFormatter

import hlstyle as hs
import make_figs as mf

ZOOM = (0.94, 1.08, 39.0, 57.0)                          # close view (b): frequency ratio, Kp in kV/m
M2 = hs.CMESH["M2"]                                      # "heave alone": the lighter blue of the 3D model


def crossing(x, y):
    """Zero of a sampled increasing curve by linear interpolation."""
    i = int(np.where((y[:-1] < 0) & (y[1:] >= 0))[0][0])
    return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])


def exact_scan(level="medium"):
    """Columns of pitch_fscan_<level>.csv, with each limit from the root instead of the gain grid. About 3 min."""
    sys.path.insert(0, os.path.join(mf.ROOT, "code", "gpu"))
    import pitch_levels as pl
    from hyperloop_tube_ems.ems_coupling import g
    f, K, C, K0, p, _ = pl.identify_level(level, verbose=False)
    J0 = pl.M * pl.L_POD ** 2 / 12
    trim = 1.0 - pl.static_lift(level, p) * pl.PATM / (pl.M * g)
    ratios = np.unique(np.round(np.r_[np.arange(0.5, 0.94, 0.02), np.arange(0.94, 1.0801, 0.0025),
                                      np.arange(1.09, 1.2, 0.01), np.arange(1.2, 2.001, 0.05)], 5))
    rows = []
    for fr in ratios:
        a = pl.exact_range(f, K, C, K0, pl.PATM, J=J0 / fr ** 2)
        b = pl.exact_range(f, K, C, K0, pl.PATM, J=J0 / fr ** 2, trim=trim)
        rows.append((fr, 1 / fr ** 2, *(v / 1e3 for v in (*a, *b))))
    return np.array(rows)


def range_curves(ax, sc, lo0, hi0, hi_heave):
    """The marks shared by (a) and (b): stable tint, limits with air, re-trimmed limits, heave alone, no air."""
    r = sc[:, 0]
    ax.fill_between(r, sc[:, 2], sc[:, 3], color=hs.F_STABLE, lw=0, zorder=0)
    ax.axhline(hi_heave, color=M2, lw=hs.LW_MODEL, zorder=3)
    for y in (lo0, hi0):
        ax.axhline(y, **hs.ROLE["noair"])
    for lo_hi in (4, 5):
        ax.plot(r, sc[:, lo_hi], **hs.ROLE["3d_var"])
    for lo_hi in (2, 3):
        ax.plot(r, sc[:, lo_hi], **hs.ROLE["3d"])


def draw():
    d = mf.cached("pitch_rows", mf.pitch_data)
    kp, sc = d["kp"] / 1e3, mf.cached("pitch_fscan_exact", exact_scan)
    old = d["scan"]
    i, j = np.where(np.isclose(old[:, 0][:, None], sc[:, 0][None, :]))
    dev = np.abs(old[i, 2:] - sc[j, 2:]).max()
    print(f"boundaries from the roots against the stored scan at {i.size} common ratios: within {dev:.2f} kV/m")
    assert dev < 0.11
    lo0, hi0 = (v / 1e3 for v in d["rng0"])
    lo_h, hi_h = (v / 1e3 for v in d["rng"]["heave"])
    lo_c, hi_c = (v / 1e3 for v in d["rng"]["coupled"])
    w0 = hi0 - lo0
    print(f"exact limits (kV/m): no air {lo0:.2f}-{hi0:.2f}; heave alone {lo_h:.2f}-{hi_h:.2f} "
          f"({100 * ((hi_h - lo_h) / w0 - 1):+.1f}%); heave and pitch, ratio 1 {lo_c:.2f}-{hi_c:.2f} "
          f"({100 * ((hi_c - lo_c) / w0 - 1):+.1f}%)")
    wid = 100 * ((sc[:, 3] - sc[:, 2]) / w0 - 1)
    print(f"widening over the scan: {wid.min():+.1f}% (ratio {sc[wid.argmin(), 0]:g}) to {wid.max():+.1f}%")

    fig = hs.figure(66)
    a, b, c = hs.panels(fig, 3, bottom=12.5, kind=["map", "map", "plot"])

    # ---------------------------------------------------------------- (a) the whole range
    a.set_xscale("log")
    a.set_xlim(0.5, 2.0); a.set_ylim(0, 60)
    range_curves(a, sc, lo0, hi0, hi_h)
    a.xaxis.set_major_locator(FixedLocator([0.5, 0.7, 1.0, 1.4, 2.0]))
    a.xaxis.set_minor_locator(FixedLocator([0.6, 0.8, 0.9, 1.1, 1.2, 1.3, 1.5, 1.6, 1.7, 1.8, 1.9]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a.xaxis.set_minor_formatter(NullFormatter())
    a.yaxis.set_major_locator(MultipleLocator(20))
    a.set_ylabel(r"$K_p$ (kV/m)")
    hs.state(a, 0.535, 33.5, "stable with air", ha="left")
    # range without air, as a dimension line between the two dotted limits
    a.add_patch(hs._head((1.66, lo0), (1.66, hi0), hs.INK, a.transData, hs.LW_RULE, "<|-|>"))
    hs.label(a, 1.66, 24.0, f"no air:\n{lo0:.1f}\u2013{hi0:.1f}", c=hs.TXT2, fs=hs.FS_N, ha="right", dx=-3)
    hs.label(a, 0.5, hi_h, "heave alone", fs=hs.FS_N, va="bottom", dx=6, dy=1.5)
    x0, x1, y0, y1 = ZOOM
    a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=hs.INK, lw=hs.LW_RULE, zorder=7))
    hs.label(a, x1, y0, r"$(\mathit{b})$", fs=hs.FS_N, va="top", ha="left", dx=1.5, dy=-1.5)
    hs.title(a, "a", "Stable range")

    # ---------------------------------------------------------------- (b) close view of the upper limit
    range_curves(b, sc, lo0, hi0, hi_h)
    b.set_xlim(x0, x1); b.set_ylim(y0, y1)
    b.xaxis.set_major_locator(FixedLocator([0.95, 1.0, 1.05]))
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    b.yaxis.set_major_locator(MultipleLocator(5))
    b.set_ylabel(r"$K_p$ (kV/m)")
    hs.label(b, x0, hi_h, f"heave alone: {hi_h:.1f}", fs=hs.FS_N, va="bottom", dx=7, dy=1.5)
    hs.value(b, 1.0, hi_c, f"{hi_c:.1f}", ha="center", va="top", dy=-3.5)
    hs.label(b, 1.0365, 55.3, "heave and pitch", c=hs.C3D, ha="right")
    hs.label(b, x1, 42.6, "magnets\nre-trimmed", c=hs.C3D, fs=hs.FS_N, ha="right", dx=-6)
    hs.label(b, x1, hi0, f"no air: {hi0:.1f}", ha="right", va="top", dx=-7, dy=-2)
    hs.state(b, 0.947, 46.2, "stable", ha="left")
    hs.title(b, "b", "Upper limit")

    # ---------------------------------------------------------------- (c) growth rate of the least damped mode
    c.set_xlim(40, 56); c.set_ylim(-0.12, 0.22)
    hs.zero_line(c)
    c.plot(kp, d["s_noair"], **hs.ROLE["noair"])
    c.plot(kp, d["s_heave"], color=M2, lw=hs.LW_MODEL, zorder=3)
    c.plot(kp, d["s_cpl"][1.5], **hs.ROLE["3d_var"])
    c.plot(kp, d["s_cpl"][1.0], **hs.ROLE["3d"])
    rh, rc = d["run_heave"], d["run_cpl"]
    m_ = (rh[:, 0] >= 40e3) & (rh[:, 0] <= 56e3)
    hs.dots(c, rh[m_, 0] / 1e3, rh[m_, 1], hs.C3D, ms=hs.MS_REF)            # as M2 in Fig. 14b
    print("coupled runs, heave alone (Kp, sigma):", [(k / 1e3, round(s, 3)) for k, s in rh[m_]])
    for jr in (1.0, 1.5):
        r = rc[np.isclose(rc[:, 0], jr)]
        kps = np.unique(r[:, 1])
        s = [r[r[:, 1] == k, 3].max() for k in kps]                       # least damped of the two modes
        hs.dots(c, kps / 1e3, s, hs.C3D, ms=hs.MS_REF)
        print(f"coupled runs, ratio {1 / np.sqrt(jr):.2f}:", [(k / 1e3, round(v, 3)) for k, v in zip(kps, s)])
    zc = [crossing(kp, d[k]) for k in ("s_noair", "s_heave")] + [crossing(kp, d["s_cpl"][j]) for j in (1.0, 1.5)]
    print("zero crossings of the lines (kV/m): no air %.2f, heave alone %.2f, ratio 1 %.2f, ratio 0.82 %.2f" % tuple(zc))
    for x in zc[:3]:
        hs.label(c, x, 0, f"{x:.1f}", c=hs.TXT2, fs=hs.FS_N, va="top", dx=2.5, dy=-2)
    c.xaxis.set_major_locator(MultipleLocator(5)); c.yaxis.set_major_locator(MultipleLocator(0.1))
    c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: hs.mtext(v + 0.0 if abs(v) > 1e-9 else 0.0, "{:.1f}")))
    c.set_ylabel(r"Growth rate $\sigma$ (s$^{-1}$)")
    hs.label(c, 45.4, 0.13, "no air", ha="right", dx=-1)
    hs.label(c, 49.5, 0.155, "ratio 1", c=hs.C3D, ha="center")
    hs.label(c, 53.25, 0.137, f"ratio\n{1 / np.sqrt(1.5):.2f}", c=hs.C3D, ha="center")
    hs.label(c, 47.9, -0.100, "heave alone")
    hs.label(c, 40, 0.22, "discs: coupled\n3D runs", c=hs.TXT2, fs=hs.FS_N, va="top", dx=7, dy=-6)
    hs.label(c, 56, 0, "grows", c=hs.TXT2, fs=hs.FS_N, ha="right", va="bottom", dx=-7, dy=2)
    hs.label(c, 56, 0, "decays", c=hs.TXT2, fs=hs.FS_N, ha="right", va="top", dx=-7, dy=-12)      # below "50.7"
    hs.title(c, "c", "Least damped mode")

    # abscissa titles on one baseline; (a) and (b) share theirs
    ra, rb, rc_ = hs.rect_mm(a), hs.rect_mm(b), hs.rect_mm(c)
    H = hs.size_mm(fig)[1]
    for x, t in ((0.5 * (ra[0] + rb[0] + rb[2]), r"Ratio of pitch and heave frequencies, $\sqrt{Mr_m^2/J}$"),
                 (rc_[0] + 0.5 * rc_[2], r"$K_p$ (kV/m)")):
        fig.text(x / 166.0, 2.6 / H, t, ha="center", va="baseline", fontsize=hs.FS)
    hs.save(fig, "fig14_heave_pitch", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
