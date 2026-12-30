"""Fig. S1 of the supplementary material: the four meshes M1-M4 of the 3D simulations.

(a) cell size of M1 on the symmetry plane y = 0; (b) cells of M1 in the cross-section x = 10 m of the half model;
(c), (d) nose and tail of M1 on the symmetry plane; (e) the top gap at x = 10 m on M1 to M4 in one window.
Every polygon is a face of the stored mesh; the cell sizes and the counts across the gap are computed from the faces.

Input:  results_raw/figcache/mesh_faces.npz (faces in the windows drawn). If it is missing it is written from the binary
        polyMesh folders code/gpu/ref/{coarse,medium,h05,h035}/mesh (reader: code/gpu/foam_io.py).
Output: <HL_OUT_DIR or manuscript/figures>/figA1_mesh.pdf and .png, 166 mm wide at 1:1.
Run:    python manuscript/figure_code/make_fig_mesh.py [--stats]
        --stats also prints the checkMesh statistics of M1 and M2 (code/cfd3d/exports/mesh_vtk).
"""
import os
import sys

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import hlstyle as hs
from mesh_vtk import read_checkmesh

CACHE = os.path.join(hs.ROOT, "results_raw", "figcache", "mesh_faces.npz")
REF = os.path.join(hs.ROOT, "code", "gpu", "ref")
VTK = os.path.join(hs.ROOT, "code", "cfd3d", "exports", "mesh_vtk")
LEVELS = (("M1", "coarse"), ("M2", "medium"), ("M3", "h05"), ("M4", "h035"))
R, E0, RP = hs.R, hs.E0, hs.RP
H0 = dict(M1=0.10, M2=0.07, M3=0.05, M4=0.035)     # background cell size (code/cfd3d/make_case.py, make_level.sh)
XS = 10.0                                          # station of the cross-section and of the gap panels
LW_CELL = 0.25


# ------------------------------------------------------------------ faces of the stored meshes
def _pick(P2, offs, labs, sel):
    """Offsets and coordinates of the selected faces."""
    idx = np.concatenate([np.arange(offs[i], offs[i + 1]) for i in sel])
    return np.r_[0, np.cumsum(offs[sel + 1] - offs[sel])], P2[labs[idx]]


def extract():
    """Write the cache: faces of the symmetry patch (M1: x = -9 to 29 m; M2-M4: around the top gap at XS) and the faces
    of M1 that lie in the grid plane x = XS."""
    sys.path.insert(0, os.path.join(hs.ROOT, "code", "gpu"))
    import foam_io
    D = {}
    for m, lv in LEVELS:
        d = os.path.join(REF, lv, "mesh")
        offs, labs = foam_io.read_faces(os.path.join(d, "faces"))
        P = foam_io.read_points(os.path.join(d, "points_z0"))
        b = {q["name"]: q for q in foam_io.read_boundary(os.path.join(d, "boundary"))}["symmetry"]
        o = offs[b["startFace"]:b["startFace"] + b["nFaces"] + 1]
        l = labs[o[0]:o[-1]]
        o = o - o[0]
        X = P[l][:, [0, 2]]
        lo, hi = np.minimum.reduceat(X, o[:-1]), np.maximum.reduceat(X, o[:-1])
        win = (-9.0, 29.0, -2.0) if m == "M1" else (XS - 0.4, XS + 0.4, 0.8)
        sel = np.where((hi[:, 0] >= win[0]) & (lo[:, 0] <= win[1]) & (hi[:, 1] >= win[2]))[0]
        D[f"{m}_sym_o"], D[f"{m}_sym_x"] = _pick(P[:, [0, 2]], o, l, sel)
        if m == "M1":
            xa = P[labs, 0]
            xmin, xmax = np.minimum.reduceat(xa, offs[:-1]), np.maximum.reduceat(xa, offs[:-1])
            sel = np.where((xmax - xmin < 1e-6) & (np.abs(xmin - XS) < 1e-5))[0]
            D["M1_sec_o"], D["M1_sec_x"] = _pick(P[:, [1, 2]], offs, labs, sel)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **D)
    print(f"wrote {CACHE}, {os.path.getsize(CACHE) / 1e6:.2f} MB")


def faces(D, m, kind="sym"):
    """(polygons, lower corners, upper corners)"""
    o, x = D[f"{m}_{kind}_o"], D[f"{m}_{kind}_x"]
    P = [x[a:b] for a, b in zip(o[:-1], o[1:])]
    return P, np.array([q.min(0) for q in P]), np.array([q.max(0) for q in P])


def gap_column(M):
    """Faces of the top gap crossed by a vertical line just beside x = XS (which is a grid line of M1)."""
    _, lo, hi = M
    x = XS + 0.004
    return np.where((lo[:, 0] < x) & (hi[:, 0] > x) & (hi[:, 1] > E0 + RP + 1e-3) & (lo[:, 1] < R - 1e-3))[0]


# ------------------------------------------------------------------ drawing
def draw_cells(ax, M, win):
    P, lo, hi = M
    (x0, x1), (z0, z1) = win
    m = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= z0) & (lo[:, 1] <= z1)
    ax.add_collection(PolyCollection([P[i] for i in np.where(m)[0]], facecolors="white", edgecolors=hs.C_CELL,
                                     linewidths=LW_CELL, zorder=2))
    ax.set_xlim(x0, x1); ax.set_ylim(z0, z1)
    ax.set_xticks([]); ax.set_yticks([])


def pod_side(ax):
    x, r = hs.pod_outline(200)
    hs.body(ax, np.r_[np.c_[x, E0 + r], np.c_[x, E0 - r][::-1]])


def tube_wall(ax, *z):
    for zw in z:
        ax.axhline(zw, color=hs.INK, lw=0.8, zorder=6, clip_on=False)


def stats():
    S = {m: read_checkmesh(os.path.join(VTK, f"checkMesh_{lv}.log")) for m, lv in LEVELS[:2]}
    for k in S["M1"]:
        print(f"  {k:14s}" + "".join(f"{S[m][k]!s:>16s}" for m in S))


def main():
    if "--stats" in sys.argv:
        stats()
    if not os.path.exists(CACHE):
        extract()
    D = np.load(CACHE)
    M = {m: faces(D, m) for m, _ in LEVELS}
    S = faces(D, "M1", "sec")
    hs.setup()

    # ---------------- layout in mm
    left, right, W = 13.0, 2.0, 166.0
    xa, zr = (-8.0, 28.0), 2 * R
    wa = W - left - right
    ha = wa * zr / np.ptp(xa)
    y0, hb = 5.0, 50.0                              # lower tier; 5 mm below it for the cell sizes h0/2
    wb = hb * R / zr
    xr = 51.0; wr = W - right - xr                  # block right of the section
    gc, gg = 3.0, 3.0
    wc = (wr - gc) / 2
    hc = wc * R / 3.4
    he = hb - hc - 11.5
    wg = (wr - 3 * gg) / 4
    ya = y0 + hb + 6.5 + 10.0
    H = ya + ha + 5.8 + 5.2
    fig = hs.figure(H)

    def text(x, y, s, fs=hs.FS_N, c=hs.INK, ha="center", va="baseline"):
        return fig.text(x / W, y / H, s, fontsize=fs, color=c, ha=ha, va=va)

    def head(x, y, letter, s):
        text(x, y, rf"$(\mathit{{{letter}}})$  {s}", fs=hs.FS, ha="left")

    def rule(x, y, lw=hs.LW_AXIS):
        fig.add_artist(Line2D(np.array(x) / W, np.array(y) / H, color=hs.INK, lw=lw))

    win_n, win_t = ((-0.5, 2.9), (0.0, R)), ((17.0, 20.4), (0.0, R))
    pod_strip = 0.022
    gz = (E0 + RP - pod_strip, R)
    gx = np.ptp(gz) * wg / he

    # ---------------- (a) cell size on the symmetry plane, M1
    ax = hs.axes(fig, left, ya, wa, ha, kind="image")
    P, lo, hi = M["M1"]
    dx = hi[:, 0] - lo[:, 0]
    h0 = H0["M1"]
    cls = np.digitize(dx, (0.75 * h0, 1.05 * h0))   # 0: h0/2, 1: h0, 2: graded
    pc = PolyCollection(P, array=cls, cmap=ListedColormap([hs.SEQ(0.30), hs.SEQ(0.10), hs.SEQ(0.0)]),
                        norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3), edgecolors="face", linewidths=0.3, zorder=1)
    ax.add_collection(pc)
    pod_side(ax)
    tube_wall(ax, -R, R)
    ax.set_xlim(*xa); ax.set_ylim(-R, R)
    ax.set_xticks(np.arange(-5, 26, 5)); ax.set_yticks([-1, 0, 1])
    hs.minor(ax, "y", 2)
    ax.set_xlabel(r"$x$ (m)", labelpad=1.0); ax.set_ylabel(r"$z$ (m)", labelpad=1.0)
    for win, s, xt in ((win_n, "c", win_n[0][1] + 0.32), (win_t, "d", win_t[0][0] - 0.32)):
        ax.add_patch(Rectangle((win[0][0], 0), np.ptp(win[0]), R, fill=False, ec=hs.INK, lw=0.5, zorder=7))
        hs.label(ax, xt, 0.30, f"$\\mathit{{{s}}}$", fs=hs.FS_N, ha="center")
    ax.add_patch(Rectangle((XS - gx / 2, gz[0]), gx, np.ptp(gz), fill=False, ec=hs.INK, lw=0.5, zorder=7))
    ax.plot([XS + gx / 2, XS + 0.50], [gz[0], 0.60], color=hs.INK, lw=0.4, zorder=7)     # leader of the small window
    hs.label(ax, XS + 0.76, 0.46, r"$\mathit{e}$", fs=hs.FS_N, ha="center")
    ax.plot([XS, XS], [-R, -0.10], color=hs.INK, lw=0.5, zorder=7)
    hs.label(ax, XS + 0.32, -0.36, r"$\mathit{b}$", fs=hs.FS_N, ha="center")
    # zones, limits from the faces at mid height (along the walls the transition is one cell further out)
    mm = lambda x: left + (x - xa[0]) * wa / np.ptp(xa)
    mid = (lo[:, 1] > -0.5) & (hi[:, 1] < 0.7)
    fine, base = mid & (cls == 0), mid & (cls == 1)
    zf = lo[fine, 0].min(), hi[fine, 0].max()
    zb = lo[base, 0].min(), hi[base, 0].max()
    print(f"M1 zones (m): h0/2 for {zf[0]:.2f} to {zf[1]:.2f}, h0 for {zb[0]:.2f} to {zb[1]:.2f}; median cell lengths"
          f" {np.median(dx[fine]):.3f}, {np.median(dx[base]):.3f}")
    yb = ya + ha + 2.8                              # clear of the outward ticks
    for a, b, s in ((zb[0], zf[0], rf"$h_0={h0:.2f}$ m"), (zf[0], zf[1], rf"refinement box, $h_0/2={h0 / 2:.2f}$ m"),
                    (zf[1], zb[1], rf"$h_0={h0:.2f}$ m")):
        x0, x1 = mm(a) + 0.3, mm(b) - 0.3
        rule([x0, x0, x1, x1], [yb - 0.7, yb, yb, yb - 0.7])
        text(0.5 * (x0 + x1), yb + 1.0, s)
    for a, b in ((xa[0], zb[0]), (zb[1], xa[1])):
        text(0.5 * (mm(a) + mm(b)), yb + 1.0, "graded", c=hs.TXT2)
    head(left, yb + 4.9, "a", "Cell size, symmetry plane")

    # ---------------- (b) cross-section, M1
    ax = hs.axes(fig, left, y0, wb, hb, kind="blank")
    draw_cells(ax, S, ((0.0, R), (-R, R)))
    th = np.linspace(0, np.pi, 200)
    ax.plot(R * np.sin(th), R * np.cos(th), color=hs.INK, lw=0.8, zorder=6, clip_on=False)
    hs.body(ax, np.c_[RP * np.sin(th), E0 + RP * np.cos(th)])
    ax.plot([0, 0], [-R, R], color=hs.INK, lw=0.5, zorder=6, clip_on=False)
    hs.label(ax, 0.40, E0 + 0.22, "pod", fs=hs.FS_N, ha="center")
    hs.scalebar(ax, 0.5, x=0.15 / R, y=(R - 0.05) / zr)
    for za, zb_ in ((E0 + RP, R), (-R, E0 - RP)):
        hs.dim(ax, (-0.07, za), (-0.07, zb_), f"{zb_ - za:.2f} m", dx=-3, dy=0, ha="right", va="center")
        for z in (za, zb_):
            ax.plot([-0.11, 0], [z, z], color=hs.INK, lw=hs.LW_RULE, clip_on=False, zorder=5)
    head(left, y0 + hb + 1.6, "b", rf"Section, $x={XS:g}$ m")
    print(f"section x = {XS:g} m: {len(S[0])} faces of M1")

    # ---------------- (c), (d) nose and tail, M1
    yc = y0 + hb - hc
    for k, (win, s, name) in enumerate(((win_n, "c", "Nose"), (win_t, "d", "Tail"))):
        x0 = xr + k * (wc + gc)
        ax = hs.axes(fig, x0, yc, wc, hc, kind="image")
        draw_cells(ax, M["M1"], win)
        pod_side(ax); tube_wall(ax, R)
        if k == 0:                                  # (d) has the same scale
            hs.scalebar(ax, 0.5, x=0.70, y=0.2)
        head(x0, yc + hc + 1.6, s, name)

    # ---------------- (e) top gap on the four meshes
    counts = {}
    for k, (m, _) in enumerate(LEVELS):
        x0 = xr + k * (wg + gg)
        ax = hs.axes(fig, x0, y0, wg, he, kind="image")
        col = gap_column(M[m])
        counts[m] = len(col)
        dz = M[m][2][col, 1] - M[m][1][col, 1]
        w = M[m][2][col, 0] - M[m][1][col, 0]
        print(f"{m}: h0/2 = {H0[m] / 2:.4f} m; cells drawn {np.median(w):.4f} m long, {dz.min():.4f}-{dz.max():.4f} m high")
        draw_cells(ax, M[m], ((XS - gx / 2, XS + gx / 2), gz))
        ax.add_collection(PolyCollection([M[m][0][i] for i in col], facecolors=hs.CMESH[m], edgecolors="white",
                                         linewidths=0.6, zorder=3))
        pod_side(ax); tube_wall(ax, R)
        text(x0, y0 + he + 1.3, f"{m}: {len(col)} cells", fs=hs.FS, ha="left")
        text(x0, y0 - 3.7, rf"$h_0/2={H0[m] / 2:.4g}$ m", ha="left")
        if k == 0:
            for zz in (y0 + he * pod_strip / np.ptp(gz), y0 + he):
                rule([x0 - 2.6, x0 - 0.4], [zz, zz], hs.LW_RULE)
            hs.dim(ax, (XS - gx / 2 - 1.6 * gx / wg, E0 + RP), (XS - gx / 2 - 1.6 * gx / wg, R), f"{R - E0 - RP:.2f} m",
                   dx=-3, dy=0, ha="right", va="center")
    head(xr, y0 + he + 6.4, "e", rf"Top gap, $x={XS:g}$ m")
    print("cells across the top gap:", counts, f"| gap {R - E0 - RP:.4f} m, bottom gap {R + E0 - RP:.4f} m")
    print(f"{W:.0f} x {H:.1f} mm; (c, d) {wc:.1f} x {hc:.1f}, (e) {wg:.1f} x {he:.1f} mm, window {gx:.3f} x {np.ptp(gz):.3f} m")
    hs.save(fig, "figA1_mesh", strict=True)


if __name__ == "__main__":
    main()
