"""Fig. 9: pressure on the pod surface and its change per unit heave, as one stack on the pod coordinate.

(a) top-sector pressure, 3D (M2) and ROM; (b) heave sensitivity over the unrolled surface, 3D (M2); (c) bottom-sector
pressure. The top sector lies against the psi = 0 edge of the map and the bottom sector against the psi = 180 edge.
All data come from make_figs.surf_pair(), rom_snap(), binned(), sensitivity_grid(); every number written in the figure
is computed here and printed. M1 is not drawn (it lies within the line width of M2); its difference is printed.

    $env:HL_OUT_DIR = "<folder>";  python figs_v2/fig9_pod_surface_pressure.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import hlstyle as hs
import make_figs as mf

W_COL, X_COL = 131.0, 13.0                                     # the pod column of the design system, mm
MM_PER_M = W_COL / (hs.POD_X[1] - hs.POD_X[0])
EDGES = np.arange(-0.25, 20.26, 0.1)                           # bins of the sector means, as in make_figs.fig_surface
XM = 0.5 * (EDGES[1:] + EDGES[:-1])
SECTORS = dict(a=(0, (0.0, 22.5)), c=(7, (157.5, 180.0)))      # panel -> (ROM sector, angles in degrees)


def sector_mean(d, ang):
    """Area-weighted mean of p/p_tube over the faces of a sector, in bins of x."""
    sel = (d["psi"] >= np.radians(ang[0])) & (d["psi"] < np.radians(ang[1]))
    return mf.binned(d["x"], d["pbar"], EDGES, sel, d["A"])


def steepest_rise(p, lo, hi):
    """Position of the steepest pressure rise of a sector mean between lo and hi (m)."""
    k = np.where((XM > lo) & (XM < hi))[0]
    return XM[k[np.nanargmax(np.gradient(p, XM)[k])]]


def sensitivity_map(m, edge=1.5):
    """mf.sensitivity_grid(m) with clean edge rows. The first and last face centres lie about 1.2 deg inside the two
    edges of the map; along that border of the point cloud the triangulation joins faces that are far apart, which
    gave one false row at psi = 1 deg. The flow is symmetric about the plane y = 0, so the rows within `edge` deg of
    psi = 0 and 180 are interpolated with the faces mirrored across that plane; all other rows are unchanged."""
    S = mf.sensitivity_grid(m)
    t, b = m["psi"] < np.radians(20), m["psi"] > np.radians(160)
    M = mf.sensitivity_grid(dict(x=np.r_[m["x"], m["x"][t], m["x"][b]], s=np.r_[m["s"], m["s"][t], m["s"][b]],
                                 psi=np.r_[m["psi"], -m["psi"][t], 2 * np.pi - m["psi"][b]]))
    psi = np.linspace(0, 180, S.shape[1])
    out = (psi <= edge) | (psi >= 180 - edge)
    S[:, out] = M[:, out]
    return S


def draw():
    m, m1, rom = mf.surf_pair("medium"), mf.surf_pair("coarse"), mf.rom_snap()
    p3 = {k: sector_mean(m, ang) for k, (_, ang) in SECTORS.items()}
    p1 = {k: sector_mean(m1, ang) for k, (_, ang) in SECTORS.items()}
    xr = rom["xc"]
    inx = (xr >= -0.25) & (xr <= 20.25)

    # numbers of the figure
    shock = {k: (steepest_rise(p, 3.0, 4.6), steepest_rise(p, 4.6, 6.0)) for k, p in p3.items()}
    sel = (m["x"] > 6) & (m["x"] < 17)
    par3 = np.average(m["pbar"][sel], weights=m["A"][sel])
    sr = (xr > 6) & (xr < 17)
    wr = np.diff(rom["phi_e"])[:, None] * rom["dx"][None, sr]
    parR = np.sum(rom["pbar"][:, sr] * wr) / wr.sum()
    kmin = np.argmin(m["s"])
    smin, xmin, psimin = m["s"][kmin], m["x"][kmin], np.degrees(m["psi"][kmin])
    print(f"parallel section, mean p/p_tube, 6-17 m: 3D M2 {par3:.3f}, ROM {parR:.3f}")
    for k in p3:
        print(f"({k}) steepest rises of the M2 sector mean: x = {shock[k][0]:.2f} and {shock[k][1]:.2f} m; "
              f"M1 - M2 up to x = 19.95 m: rms {np.sqrt(np.nanmean((p1[k] - p3[k])[XM < 19.95] ** 2)):.4f}, "
              f"max {np.nanmax(np.abs(p1[k] - p3[k])[XM < 19.95]):.3f}, last bin {np.nanmax(np.abs(p1[k] - p3[k])[XM > 19.95]):.3f}; "
              f"ROM - M2: rms {np.sqrt(np.nanmean((np.interp(XM, xr, rom['pbar'][SECTORS[k][0]]) - p3[k]) ** 2)):.4f}")
    print(f"heave sensitivity on M2 (1/m): min {smin:.2f} at x = {xmin:.2f} m, psi = {psimin:.0f} deg; max {m['s'].max():.2f}; "
          f"parallel section {m['s'][sel].min():.2f} to {m['s'][sel].max():.2f}")

    # canvas
    fig = hs.figure(124)
    a = hs.axes(fig, X_COL, 86.0, W_COL, 26.5)
    b = hs.axes(fig, X_COL, 45.0, W_COL, 33.0, kind="image")      # same frame as (a) and (c); the field covers 0-20 m
    c = hs.axes(fig, X_COL, 10.5, W_COL, 26.5)

    # (a), (c) sector pressures
    heads = dict(a="Pressure, top sector", c="Pressure, bottom sector")
    for ax, k in ((a, "a"), (c, "c")):
        ax.plot(XM, p3[k], color=hs.C3D, lw=1.0, zorder=hs.Z["rom"])
        ax.plot(xr[inx], rom["pbar"][SECTORS[k][0], inx], color=hs.CROM, lw=0.8, ls=hs.DASH, zorder=hs.Z["lead"])
        ax.set_xlim(*hs.POD_X); ax.set_ylim(0, 2.5)
        ax.set_yticks([0, 1, 2]); ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_ylabel(r"$p/p_{\mathrm{tube}}$")
        hs.ref_line(ax, y=1.0)
        hs.title(ax, k, heads[k])
        # the weak shocks: ticks from the note to the steps
        marks = shock[k] if k == "a" else shock[k][:1]         # at the bottom the second shock is not a sharp step
        for xs in marks:
            ax.plot([xs, xs], [0.82, np.interp(xs, XM, p3[k]) - 0.05], color=hs.RULE, lw=hs.LW_RULE, zorder=1)
        note = f"weak shocks at\n{marks[0]:.1f} and {marks[1]:.1f} m" if k == "a" else f"first shock\nat {marks[0]:.1f} m"
        hs.label(ax, 4.25, 0.79, note, c=hs.TXT2, fs=hs.FS_N,
                 ha="center", va="top")
    a.tick_params(axis="x", labelbottom=False)
    c.set_xlabel("Axial position on the pod $x$ (m)")
    hs.pod_ruler(a)
    hs.pod_rules(c)
    hs.label(a, 0.55, 2.16, "stagnation", c=hs.TXT2, fs=hs.FS_N, leader=(0.08, 2.09))
    hs.label(a, 16.8, 0.42, "tail expansion", c=hs.TXT2, fs=hs.FS_N, ha="right", leader=(18.55, 0.46))
    hs.label(a, 10.6, 1.0, "tube pressure", c=hs.TXT2, fs=hs.FS_N, ha="center", va="top", dy=-2)
    assert f"{par3:.2f}" == f"{parR:.2f}"                      # "in both models" holds at the digits shown
    hs.value(a, 11.5, par3, rf"{par3:.2f} $p_{{\mathrm{{tube}}}}$ in both models", ha="center", va="bottom", dy=2.5)
    hs.key(fig, [hs.line(hs.C3D, 1.0), hs.line(hs.CROM, 0.8, hs.DASH)], ["3D, M2", "ROM"],
           X_COL + (11.5 - hs.POD_X[0]) * MM_PER_M - 18.5, 107.0, handlelength=2.6)

    # (b) heave sensitivity over the unrolled surface
    S = sensitivity_map(m)
    im = b.imshow(S.T, extent=(0, 20, 180, 0), aspect="auto", cmap=hs.DIV, norm=mf.sensitivity_norm(),
                  interpolation="bilinear", rasterized=True)
    b.set_xlim(*hs.POD_X); b.set_ylim(180, 0)
    b.set_yticks([0, 90, 180]); b.set_xticks([0, 5, 10, 15, 20]); b.tick_params(axis="x", labelbottom=False)
    b.set_ylabel(r"Angle from top $\psi$ ($^\circ$)")
    hs.pod_rules(b)
    hs.title(b, "b", "Pressure change per unit heave")
    hs.minor(b, "y", 3)                                        # every 30 degrees
    # the leader ends in the dark band at the x of the minimum, at an angle where the map still rounds to the printed value
    pdot = 14.0
    sdot = S[round(xmin / 20 * (S.shape[0] - 1)), round(pdot / 180 * (S.shape[1] - 1))]
    print(f"map at the end of the leader (x = {xmin:.2f} m, psi = {pdot:.0f} deg): {sdot:.2f} 1/m")
    assert f"{sdot:.0f}" == f"{smin:.0f}"
    for col, lw, z in (("white", 1.4, 5.0), (hs.INK, hs.LW_RULE, 5.1)):
        b.plot([xmin, 6.3], [pdot] * 2, color=col, lw=lw, zorder=z, solid_capstyle="butt")
    b.plot([xmin], [pdot], "o", ms=3.2, mfc="white", mec=hs.INK, mew=0.5, zorder=5.2)
    hs.value(b, 6.4, pdot, f"down to {hs.mtext(smin, '{:.0f}')} m$^{{-1}}$ at the shocks")
    hs.label(b, 11.5, 135, "small along the parallel section", c=hs.TXT2, fs=hs.FS_N, ha="center")
    for ang, word in ((40, "falls"), (145, "rises")):
        hs.label(b, 18.4, ang, word, ha="center")
    # sectors of (a) and (c) in the white margin at the right edge; their names stand outside the frame, between ticks
    xb = 0.5 * (20 + hs.POD_X[1])
    for k, (_, (p0, p1_)) in SECTORS.items():
        b.plot([xb] * 2, [p0, p1_], color=hs.INK, lw=0.8, solid_capstyle="butt")
        hs.label(b, hs.POD_X[1], 0.5 * (p0 + p1_), rf"$(\mathit{{{k}}})$", fs=hs.FS_N, dx=4, clip_on=False)
    x0, y0, w, h = hs.rect_mm(b)
    cb = hs.colorbar(fig, im, (x0 + w + 6.2, y0, 2.5, h),
                     r"$\partial(p/p_{\mathrm{tube}})/\partial z$ (m$^{-1}$)",
                     ticks=[-10, -3, -1, -0.3, 0, 0.3, 1, 3])
    cb.ax.set_ylim(-15, 3)                                     # the part of the symmetric scale that the data reach
    for ax in (a, b, c):                                       # y titles on one vertical
        r = hs.rect_mm(ax)
        ax.yaxis.set_label_coords((4.6 - r[0]) / r[2], 0.5)
    hs.save(fig, "fig9_pod_surface_pressure", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
