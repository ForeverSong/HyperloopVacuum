"""Fig. 13 (fig12_stability_with_air): residual air widens the stable gain range.

(a) change of the stable Kp range against tube pressure, rigid guideway; (b) stable Kp interval at 1 atm for every air
model and mesh; (c) stable region on the shell guideway, 300 m/s, 1 atm. Against the figure of make_figs.fig_stab the
panels (b) and (c) are exchanged. All data come from the data functions and caches of make_figs.py."""
import os
import sys

import numpy as np
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import offset_copy

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import hlstyle as hs            # noqa: E402
import make_figs as mf          # noqa: E402

PATM = mf.PATM


def data():
    """The data of make_figs.fig_stab, and the console print of every number shown."""
    d = mf.cached("stab_levels", mf.stab_data)
    fine = mf.cached("stab_maps_levels", mf.stab_maps_fine)
    _, cw = mf.read_csv("stable_gain_width_vs_pressure.csv")          # quasi-steady: closed form, as in Table 6
    p_qs, qs = cw("p_Pa"), 100 * (cw("width_ratio_old") - 1)
    share = {k: float(np.mean(d[k] == 0)) for k in ("map_none", "map_qs", "map_rom", "map_3d", "map_ext")}
    print("change at 1 atm (%): quasi-steady", round(float(qs[-1]), 2), {k: round(float(d[k][-1]), 2) for k in mf.STAB_KEYS})
    print("largest change up to 1 kPa (%):", round(small(d), 2))
    print("ranges at 1 atm (kV/m): no air", np.round(np.array(d["range0"]) / 1e3, 1),
          {k: np.round(np.array(v) / 1e3, 1).tolist() for k, v in d["ranges"].items()})
    print("stable share of the window:", {k: round(v, 3) for k, v in share.items()})
    return d, fine, p_qs, qs, share


def small(d):
    """Largest change (%) of the identified models (ROM, M1-M4, extrapolated) up to 1 kPa."""
    ok = d["p"] <= 1.01e3
    return max(float(np.abs(d[k][ok]).max()) for k in mf.STAB_KEYS)


def pct(v):
    return hs.mtext(v, "{:+.0f}") + "%"


def panel_a(a, d, p_qs, qs):
    pp = d["p"]
    a.set_ylim(-70, 50)
    hs.p_axis(a, lim=(70, 1.4e5))
    a.set_xticklabels(["100 Pa", "1 kPa", "10 kPa", "100 kPa"])
    a.yaxis.set_major_locator(MultipleLocator(20))
    hs.zero_line(a)
    hs.label(a, PATM, 0, "no air", c=hs.TXT2, fs=hs.FS_N, ha="right", va="top", dx=-2, dy=-2)
    hs.ref_line(a, x=100)
    hs.label(a, 100, -70, "operating\npressure", c=hs.TXT2, fs=hs.FS_N, va="bottom", dx=3, dy=5.5)
    a.plot(p_qs, qs, **hs.ROLE["qs"])
    a.plot(pp, d["rom"], **hs.ROLE["rom_cmp"])
    a.plot(pp, d["ext"], **hs.ROLE["ext"])
    a.plot(pp, d["M4"], **hs.ROLE["3d"])
    hs.dots(a, pp, d["M4"], hs.C3D, ms=hs.MS_DENSE, clip_on=True)
    hs.dots(a, pp[-1], d["M4"][-1], hs.C3D)
    hs.dots(a, pp[-1], d["ext"][-1], hs.C3D, open=True, ms=hs.MS_REF, zorder=6.5)
    hs.dots(a, pp[-1], d["rom"][-1], hs.CROM, marker="s")
    # names and values in the margin at the ends of the curves
    e = dict(clip_on=False, dx=9.5)
    hs.label(a, PATM, d["rom"][-1], "ROM", c=hs.T_ROM, **e)
    lo, hi = d["ext"][-1], d["M4"][-1]
    hs.key_value(a, PATM, 0.5 * (lo + hi), f"{lo:+.0f} to\n{hi:+.0f}%", **e)
    # which end of the range is which: the two end markers, each with its name and value
    hs.label(a, PATM, 14.5, "3D model", c=hs.C3D, fs=hs.FS_N, **e)
    for y, open_, s in ((3, False, f"finest\nmesh: {hi:.0f}%"), (-13.5, True, f"zero cell\nsize: {lo:.0f}%")):
        t = hs.label(a, PATM, y, s, c=hs.C3D, fs=hs.FS_N, clip_on=False, dx=17.5)
        key = offset_copy(a.transData, fig=a.figure, x=12.5, y=4.4, units="points")          # height of the first line
        a.plot([PATM], [y], ls="none", marker="o", ms=hs.MS_REF, mfc="white" if open_ else hs.C3D, mec=hs.C3D,
               mew=1.0, transform=key, clip_on=False, zorder=t.get_zorder())
    hs.label(a, PATM, qs[-1], pct(qs[-1]), **e)
    hs.label(a, 2.4e4, -38, "quasi-steady", c=hs.TXT2, ha="right")
    lim = np.ceil(10 * small(d)) / 10
    hs.label(a, 130, 0, f"< {lim:.1f}% up to 1 kPa", c=hs.TXT2, fs=hs.FS_N, va="bottom", dy=4)
    a.set_xlabel("Tube pressure $p$")
    a.set_ylabel(r"Change of stable $K_p$ range (%)")
    hs.title(a, "a", "Rigid guideway")


def panel_b(b, d, qs):
    rows = [("no air", None, None), ("quasi-steady", "qs", hs.CLIT), ("ROM", "rom", hs.CROM)]
    rows += [("3D, " + m, m, hs.CMESH[m]) for m in mf.MESH] + [("zero cell size", "ext", hs.C3D)]
    y = np.array([8.3, 7.1, 6.1, 4.9, 3.9, 2.9, 1.9, 0.9])            # a wider gap where the kind of model changes
    b.set_ylim(0.3, 9.1); b.set_xlim(0, 60)
    lo0, hi0 = np.array(d["range0"]) / 1e3
    hs.band(b, lo0, hi0)
    for (name, k, c), yi in zip(rows, y):
        if k is None:
            hs.range_bar(b, yi, lo0, hi0)
            hs.label(b, 60, yi, f"{lo0:.1f}\u2013{hi0:.1f}\nkV/m", fs=hs.FS_N, dx=5, clip_on=False)
            continue
        lo, hi = np.array(d["ranges"][k]) / 1e3
        hs.interval(b, yi, lo, hi, c, outline=k == "ext")
        hs.label(b, 60, yi, pct(qs[-1] if k == "qs" else d[k][-1]), dx=5, clip_on=False)
    b.set_yticks(y); b.set_yticklabels([r[0] for r in rows], fontsize=hs.FS_S)
    b.tick_params(axis="y", which="major", pad=4.5)                 # names clear of the frame by more than 1 mm
    b.xaxis.set_major_locator(MultipleLocator(20))
    b.set_xlabel(r"Stable $K_p$ (kV/m)")
    # at the left spine like every title; hs.letter, because the narrow panel is allowed a header wider than itself
    W, H = hs.size_mm(b.figure)
    bx, by, _, bh = hs.rect_mm(b)
    hs.letter(b.figure, bx / W, (by + bh + 4.5 / 72 * 25.4) / H, "b", "Rigid, 1 atm").set_va("baseline")


def panel_c(c, fine, share):
    kp, kd = fine["kp"] / 1e3, fine["kd"] / 1e3
    st = {k: fine[k] == 0 for k in ("map_none", "map_qs", "map_3d")}
    hs.stable_fill(c, kp, kd, st["map_3d"])
    hs.boundary(c, kp, kd, st["map_qs"], **hs.ROLE["qs"])
    # coincident boundaries: both thin, the dots of 'no air' on top of the blue line
    hs.boundary(c, kp, kd, st["map_3d"], **{**hs.ROLE["3d"], "lw": hs.LW_MODEL})
    hs.boundary(c, kp, kd, st["map_none"], **{**hs.ROLE["noair"], "zorder": 7})
    c.set_xlim(0, 110); c.set_ylim(0, 60)
    c.xaxis.set_major_locator(MultipleLocator(20)); c.yaxis.set_major_locator(MultipleLocator(20))
    c.set_xlabel(r"$K_p$ (kV/m)"); c.set_ylabel(r"$K_d$ (kV s/m)")
    hs.label(c, 52, 26.6, "stable fraction", c=hs.C3D, fs=hs.FS_N)
    hs.label(c, 52, 23.0, f"3D: {share['map_3d']:.3f}", c=hs.C3D, fs=hs.FS_N)
    hs.label(c, 52, 19.4, f"no air: {share['map_none']:.3f}", fs=hs.FS_N)
    hs.label(c, 40, 57.4, f"quasi-steady:\nstable fraction\n{share['map_qs']:.3f}", c=hs.TXT2, fs=hs.FS_N, va="top")
    hs.state(c, 103.5, 6, "unstable", ha="right")
    hs.title(c, "c", "Shell, 1 atm")


def draw():
    d, fine, p_qs, qs, share = data()
    fig = hs.figure(66.5)
    a = hs.axes(fig, 13, 10.5, 43.5, 49)
    b = hs.axes(fig, 94.9, 10.5, 15, 49, kind="rows")
    c = hs.axes(fig, 130.6, 10.5, 34.4, 49, kind="map")
    panel_a(a, d, p_qs, qs)
    panel_b(b, d, qs)
    panel_c(c, fine, share)
    return hs.save(fig, "fig12_stability_with_air", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
