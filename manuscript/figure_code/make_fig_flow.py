"""Fig. 8 of the manuscript: the base flow around the pod (3D Euler, 100 Pa, 0.6 s). Design system: hlstyle.py.

(a) Mach number on the symmetry plane y = 0 at 300 m/s, mesh M1 (coarse), mean of the static runs at z = +5 and
    -5 mm (same mesh topology, so the two fields are averaged face by face), interpolated linearly between face
    centres; vertical scale exaggerated VE times.
(b) Mach number in the top gap at 100, 200 and 300 m/s, same mesh and runs: area-weighted mean of the faces of the
    symmetry plane between the pod surface (the pod axis ahead of and behind the pod) and the tube crown, in bins of
    0.1 m of x.
(c)-(f) Deviation of the pressure from its mean over the section, (p - mean)/mean, with the in-plane velocity, in the
    cross-sections x = 2, 4, 10 and 18.5 m at 300 m/s, mesh M2 (medium), centred pod (euler_z0), mirrored about the
    symmetry plane.

Input:  code/cfd3d/exports/fields/<level>_<case>/ written by code/cfd3d/8_export_fields.sh.
Output: fig8_flow_field.pdf / .png in hlstyle.OUT (HL_OUT_DIR, default manuscript/figures).
Every number in the figure is computed here and printed to the console.
Run:    python manuscript/figure_code/make_fig_flow.py
"""
import os
import glob
import numpy as np
import matplotlib as mpl
import matplotlib.tri as mtri
from matplotlib.patches import Circle
from scipy.spatial import cKDTree

from mesh_vtk import read_polydata_fields, read_raw_cut, pad_section
import hlstyle as hs

FLD = os.path.join(hs.ROOT, "code", "cfd3d", "exports", "fields")
R, E0, LP = hs.R, hs.E0, hs.LP
GAM, RG = 1.4, 287.05
VE = 3.0                                       # vertical exaggeration of (a)
X0, X1 = -3.0, 25.0
MMAX = 2.6                                     # Mach scale; holds the field without clipping (checked)
DMAX = 30.0                                    # per cent; holds the sections without clipping (checked)
XCUT = (2.0, 4.0, 10.0, 18.5)
XREF = 10.0                                    # station where the Mach number of the gap is read
KEY, KEY_M = 100.0, 0.35                       # key arrow: 100 m/s is drawn 0.35 m long
UMIN = 15.0                                    # m/s, slower in-plane flow is not drawn


# ------------------------------------------------------------------------------------------------ data
def last_vtk(case):
    fs = glob.glob(os.path.join(FLD, case, "symmetry_*.vtk"))
    return max(fs, key=lambda f: int(os.path.basename(f)[9:-4]))


def mach(c):
    return np.linalg.norm(c["U"], axis=1) / np.sqrt(GAM * RG * c["T"])


def plane_pair(level, run):
    """Mean of the +5 and -5 mm runs on the symmetry plane: polygons (x, z), Mach, pressure."""
    Pa, pa, ca = read_polydata_fields(last_vtk(f"{level}_{run}_zp5"))
    Pb, pb, cb = read_polydata_fields(last_vtk(f"{level}_{run}_zm5"))
    assert len(pa) == len(pb)
    P = 0.5 * (Pa + Pb)
    shift = np.abs(Pa - Pb).max()
    assert shift < 0.011, shift                 # same topology, points moved by at most 10 mm
    polys = [P[q][:, [0, 2]] for q in pa]
    M = 0.5 * (mach(ca) + mach(cb))
    p = 0.5 * (ca["p"] + cb["p"])
    return polys, M, p


def centres(polys):
    return np.array([q.mean(0) for q in polys])


def areas(polys):
    return np.array([0.5 * abs(q[:, 0] @ np.roll(q[:, 1], 1) - q[:, 1] @ np.roll(q[:, 0], 1)) for q in polys])


def shock_x(cen, p):
    line = np.abs(cen[:, 1] + 0.8) < 0.15
    xs, ps = cen[line, 0], p[line]
    o = np.argsort(xs); xs, ps = xs[o], ps[o]
    pinf = np.median(ps[xs < -250]); pf = np.interp(-1.0, xs, ps)
    if pf < 1.05 * pinf:
        return None
    return xs[np.argmax(ps > 0.5 * (pinf + pf))]


def gap_mean(cen, area, M, dx=0.1):
    """Area-weighted mean Mach number between the pod (or its axis) and the tube crown, in bins of dx."""
    xb = np.linspace(X0, X1, int(round((X1 - X0) / dx)) + 1)
    s = cen[:, 1] > E0
    num, den = (np.histogram(cen[s, 0], xb, weights=w[s])[0] for w in (M * area, area))
    return 0.5 * (xb[1:] + xb[:-1]), num / den


def read_cut(case, x, t="0.6"):
    base = os.path.join(FLD, case, "cuts", t)
    X, U = read_raw_cut(os.path.join(base, f"U_x{x:.1f}.raw"))
    Xp, p = read_raw_cut(os.path.join(base, f"p_x{x:.1f}.raw"))
    assert np.allclose(X, Xp)
    return X, U, p


def cut_triangulation(y, z, rp, hmax):
    tri = mtri.Triangulation(y, z)
    t = tri.triangles
    py, pz = y[t], z[t]
    edge = np.max(np.hypot(py - np.roll(py, 1, axis=1), pz - np.roll(pz, 1, axis=1)), axis=1)
    my, mz = py.mean(1), pz.mean(1)
    tri.set_mask((edge > hmax) | (np.hypot(my, mz - E0) < rp) | (np.hypot(my, mz) > R))
    return tri


# ------------------------------------------------------------------------------------------------ panels
def panel_map(ax, cen, M, xshock):
    s = (cen[:, 0] > X0 - 1) & (cen[:, 0] < X1 + 1)
    x, z, m = cen[s, 0], cen[s, 1], M[s]
    ox, r = hs.pod_outline(300)
    ox = np.r_[ox[:300], np.arange(hs.LN + 0.05, LP - hs.LT, 0.05), ox[300:]]; r = hs.rpod(ox)
    # the walls carry the value of the nearest face centre, so that the triangulation reaches them
    xw = np.arange(X0 - 1, X1 + 1, 0.05)
    px = np.r_[ox, ox, xw, xw]; pz = np.r_[E0 + r, E0 - r, np.full(len(xw), R), np.full(len(xw), -R)]
    j = cKDTree(np.c_[x, z * VE]).query(np.c_[px, pz * VE])[1]
    x, z, m = np.r_[x, px], np.r_[z, pz], np.r_[m, m[j]]
    tri = mtri.Triangulation(x, z * VE)
    t = tri.triangles
    cx, cz = x[t].mean(1), z[t].mean(1)
    ex = np.max(np.abs(x[t] - np.roll(x[t], 1, axis=1)), axis=1)
    tri.set_mask((np.abs(cz - E0) < hs.rpod(cx) - 1e-3) | (ex > 0.6))
    ax.set_xlim(X0, X1); ax.set_ylim(-R * VE, R * VE)
    im = ax.tripcolor(tri, m, cmap=hs.SEQ, vmin=0, vmax=MMAX, shading="gouraud", rasterized=True)
    hs.sonic(ax, tri, None, m)
    hs.body(ax, np.r_[np.c_[ox, (E0 + r) * VE], np.c_[ox, (E0 - r) * VE][::-1]], zorder=6)
    ax.set_yticks(np.array([-1.0, 0.0, 1.0]) * VE, ["\u22121", "0", "1"])
    ax.set_ylabel("$z$ (m)")
    # regions of the pod and stations of the sections
    for nm, a, b in hs.REGIONS:
        xm = {"nose": 1.45, "tail": 18.35}.get(nm, 0.5 * (a + b))
        hs.label(ax, xm, E0 * VE, nm, c=hs.TXT2, fs=hs.FS_N, ha="center", va="center_baseline")
        if b < LP:
            ax.plot([b, b], [(E0 - hs.RP) * VE, (E0 + hs.RP) * VE], color=hs.RULE, lw=hs.LW_RULE, zorder=6.5)
    for xs, lt in zip(XCUT, "cdef"):
        ax.annotate("", xy=(xs, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 4.0), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", lw=0.8, color=hs.INK, shrinkA=0, shrinkB=0), annotation_clip=False)
        hs.label(ax, xs, R * VE, rf"$\mathit{{{lt}}}$", fs=hs.FS, ha="center", va="baseline", dy=6.0)
    ax._hl_lift = 13.0
    # what the field shows
    zb = -0.5 * (R + hs.RP - E0) * VE           # middle of the bottom gap
    hs.label(ax, 16.15, zb, r"$M=1$", fs=hs.FS_N, ha="right", va="center")
    hs.arrow(ax, (X0 + 1.0, zb), (X0 + 0.12, zb))
    hs.label(ax, X0 + 1.15, zb, f"precursor shock\n{-xshock:.0f} m ahead", fs=hs.FS_N, ha="left", va="center")
    i = np.argmax(np.where((cen[:, 0] > X0) & (cen[:, 0] < X1), M, 0))
    ax.plot(cen[i, 0], cen[i, 1] * VE, "o", ms=2.4, mfc="white", mec="none", zorder=7)
    hs.value(ax, cen[i, 0], cen[i, 1] * VE, f"Mach {M[i]:.1f}", c="white", ha="center", va="bottom", dy=3)
    assert M[i] <= MMAX
    print(f"(a) maximum Mach number {M[i]:.3f} at x = {cen[i, 0]:.2f}, z = {cen[i, 1]:.2f} m; shock at {xshock:.1f} m")
    return im


# 300 m/s is the lead case; the two other speeds share its lighter tint and differ by pattern and name
STYLE = {"v100": dict(color=hs.CMESH["M2"], lw=hs.LW_MODEL, ls="-", zorder=3),
         "v200": dict(color=hs.CMESH["M2"], lw=hs.LW_MODEL, ls=hs.DASH, zorder=7),
         "euler": dict(color=hs.C3D, lw=hs.LW_LEAD, ls="-", zorder=6)}
SPEED = {"v100": "100 m/s", "v200": "200 m/s", "euler": "300 m/s"}


def panel_gap(ax, prof):
    ax.set_xlim(X0, X1); ax.set_ylim(0, 2.4)
    ax.set_yticks([0, 1, 2]); ax.set_xticks(np.arange(0, 26, 5))
    ax.set_xlabel("$x$ (m)"); ax.set_ylabel("Mach number", labelpad=6)
    hs.ref_line(ax, y=1.0, text="$M=1$", side="left")
    ref = {}
    for run, (x, m) in prof.items():
        ln, = ax.plot(x, m, **STYLE[run])
        hs.end_label(ax, ln, SPEED[run], c=hs.C3D if run == "euler" else hs.INK, dy=dict(v100=-3, v200=3).get(run, 0))
        ref[run] = np.interp(XREF, x, m)
    x = prof["euler"][0]
    d = np.abs(prof["euler"][1] - prof["v200"][1])
    s = (x > 6) & (x < 19.3)
    print("(b) Mach number at x = 10 m:", {k: round(float(v), 3) for k, v in ref.items()},
          f"; 200 against 300 m/s: at most {d[s].max():.3f} from 6 to 19.3 m; maxima",
          {k: (round(float(np.max(m[x < 17])), 3), round(float(m.max()), 3)) for k, (_, m) in prof.items()})
    # the two weak shocks: steepest falls of the 300 m/s profile behind the shoulder and further down the throat
    m = prof["euler"][1]
    xw = []
    for lo, hi in ((2.5, 4.0), (4.0, 6.0)):
        w = np.flatnonzero((x > lo) & (x < hi))
        i = w[np.argmin(np.gradient(m, x)[w])]
        xw.append(x[i])
        ax.plot([x[i], x[i]], [m[i] + 0.12, 1.62], color=hs.INK, lw=hs.LW_RULE, zorder=5)
        print(f"    weak shock at 300 m/s: steepest fall at x = {x[i]:.2f} m, peak Mach {m[w].max():.3f}")
    hs.label(ax, np.mean(xw), 1.62, "weak shocks", fs=hs.FS_N, ha="center", va="bottom", dy=1.5)
    a, b, c = (f"{ref[k]:.2f}" for k in ("v100", "v200", "euler"))
    assert b == c, (b, c)
    hs.dots(ax, [XREF, XREF], [ref["euler"], ref["v100"]], hs.INK, ms=3.0, zorder=8)
    hs.value(ax, XREF + 1.3, 1.0, f"200 and 300 m/s: choked, Mach {c}", ha="center", va="bottom", dy=4)
    hs.label(ax, XREF, ref["v100"], f"100 m/s: not choked, Mach {a}", ha="center", va="top", dy=-4)


def panel_cut(ax, x, letter, lead):
    X, U, p = read_cut("medium_euler_z0", x)
    pm = np.mean(p)                                       # faces of the cut are of nearly equal size
    dev = 100.0 * (p - pm) / pm
    assert np.abs(dev).max() <= DMAX
    rp = float(hs.rpod(x))
    y, z, (dv, uy_, uz_) = pad_section(np.r_[X[:, 1], -X[:, 1]], np.r_[X[:, 2], X[:, 2]],
                                       [np.r_[dev, dev], np.r_[U[:, 1], -U[:, 1]], np.r_[U[:, 2], U[:, 2]]], R, E0, rp)
    tri = cut_triangulation(y, z, rp, 0.16)
    ax.set_xlim(-R - 0.03, R + 0.03); ax.set_ylim(-R - 0.03, R + 0.03); ax.set_aspect("equal")
    im = ax.tripcolor(tri, dv, cmap=hs.DIV, norm=hs.div_norm(DMAX), shading="gouraud", rasterized=True)
    # in-plane velocity in the middle of the gap, every 20 degrees
    vy, vz = mtri.LinearTriInterpolator(tri, uy_), mtri.LinearTriInterpolator(tri, uz_)
    th = np.radians(np.arange(0, 360, 20) + 10)
    d = np.c_[np.sin(th), np.cos(th)]
    s_out = -E0 * d[:, 1] + np.sqrt((E0 * d[:, 1]) ** 2 + R ** 2 - E0 ** 2)
    q = 0.5 * (rp + s_out)[:, None] * d + [0, E0]
    uy, uz = np.ma.filled(vy(*q.T), 0.0), np.ma.filled(vz(*q.T), 0.0)
    b = np.hypot(uy, uz) > UMIN
    if b.any():
        quiver(ax, q[b, 0], q[b, 1], uy[b], uz[b])
    ax.add_patch(Circle((0, E0), rp, fc=hs.F_BODY, ec=hs.INK, lw=hs.LW_BODY, zorder=3))
    ax.add_patch(Circle((0, 0), R, fc="none", ec=hs.INK, lw=0.8, zorder=3))
    hs.title(ax, letter, f"$x={x:g}$ m")
    top = dev[np.arctan2(np.abs(X[:, 1]), X[:, 2] - E0) < np.radians(22.5)].mean()
    vmax = np.hypot(U[:, 1], U[:, 2]).max()
    amax = np.abs(dev).max()
    s = (f"top {-top:.0f}% below mean" if x > hs.LP - hs.LT else
         f"uniform within {amax:.1f}%" if amax < 1 else f"within {amax:.0f}% of mean")
    hs.label(ax, 0.5, 0.0, s, coords="axes", fs=hs.FS if lead else hs.FS_N, ha="center", va="baseline", dy=-11,
             c=hs.INK if lead else hs.TXT2)
    hs.label(ax, 0.5, 0.0, rf"$\bar p={pm / 100:.2f}\,p_{{\rm tube}}$", coords="axes", fs=hs.FS_N, ha="center",
             va="baseline", dy=-21.5, c=hs.TXT2)
    print(f"({letter}) x = {x}: mean p/p_tube {pm / 100:.3f}, deviation {dev.min():.2f} to {dev.max():.2f} %, "
          f"top sector {top:.1f} %, max in-plane speed {vmax:.0f} m/s, {b.sum()} arrows")
    return im


def quiver(ax, y, z, uy, uz, **kw):
    """In-plane velocity in the common arrow style: 0.5 pt shaft, head 3 x 1.6 pt, true to scale in length."""
    return ax.quiver(y, z, uy, uz, angles="xy", scale_units="xy", scale=KEY / KEY_M, units="inches", pivot="mid",
                     width=0.5 / 72, headwidth=4.4, headlength=6.0, headaxislength=6.0, minshaft=1.0,
                     minlength=0.0, color=hs.INK, zorder=5, **kw)


def main():
    hs.setup()
    H, left, aw, cw = 125.0, 13.0, 134.0, 27.0
    ah, bh = aw / (X1 - X0) * 2 * R * VE, 25.0
    ya = H - 9.5 - ah
    yb = ya - 8.0 - bh
    yc = 9.0
    print(f"map {aw} x {ah:.1f} mm at y = {ya:.1f}; profile at {yb:.1f}; sections {yc:.1f}-{yc + cw:.1f} of {H} mm")
    fig = hs.figure(H)
    a = hs.axes(fig, left, ya, aw, ah, kind="image")
    a.tick_params(which="both", top=False)                  # the upper edge carries the stations c-f
    b = hs.axes(fig, left, yb, aw, bh)
    prof = {}
    for run in ("v100", "v200", "euler"):
        polys, M, p = plane_pair("coarse", run)
        cen = centres(polys)
        xs = shock_x(cen, p)
        print(f"{run}: Mach {M.min():.3f}-{M.max():.3f}, precursor shock at {xs}")
        prof[run] = gap_mean(cen, areas(polys), M)
    im = panel_map(a, cen, M, xs)                           # the last run is 300 m/s
    a.set_xticks(np.arange(0, 26, 5), [""] * 6)
    hs.title(a, "a", "Symmetry plane, 300 m/s")
    cb = hs.colorbar(fig, im, a, "Mach number", ticks=[0, 1, 2], gap=3.0)
    cb.ax.axhline(1.0, color=hs.INK, lw=0.7)
    panel_gap(b, prof)
    hs.title(b, "b", "Top gap, three speeds")
    for k, x in enumerate(XCUT):
        c = hs.axes(fig, left + k * (aw - cw) / 3, yc, cw, cw, kind="blank")
        im = panel_cut(c, x, "cdef"[k], lead=x >= 10)
        if k == 0:                                          # key arrow beside the first section
            quiver(c, [1.55], [-0.80], [KEY], [0.0], clip_on=False)
            hs.label(c, 1.55, -0.80, f"{KEY:.0f} m/s", fs=hs.FS_N, ha="center", va="top", dy=-3)
            hs.label(c, 1.55, -0.80, "in-plane", fs=hs.FS_N, ha="center", va="bottom", dy=4)
    hs.colorbar(fig, im, c, r"$(p-\bar p)/\bar p$ (%)", ticks=[-30, -15, 0, 15, 30], gap=3.0)
    hs.save(fig, "fig8_flow_field", strict=True)


if __name__ == "__main__":
    main()
