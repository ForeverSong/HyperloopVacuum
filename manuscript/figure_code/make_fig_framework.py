"""Fig. 3: the modelling framework as a flowchart that carries the computed results (30 Dec 2026, final version).

Built on the hub layout of candidate B (make_fig_framework_B.py), which both judges ranked first, with the chips of
G(s) and H(s) and the flush-left text of candidate A and the wording of candidate C; the logic follows the judges'
reports: the free waves are a side result of the shell operator, the two air models hang on one bus from the problem
box and feed one bus into the identification, the decision writes "stable" or "unstable" into the maps, and the wall
branch leaves the maps without passing the check of the air force.

Three containers on a millimetre grid. The tube wall (left) and the residual air (right) are read from the top down
and end in their deliverables, the crown receptance G(s) and the air force per unit heave H(s). The two heavy arrows
rise in the gutters into the characteristic equation, Eq. (1), at the head of the controlled vehicle (centre), where
G(s) and H(s) stand on chips in the colours of their stages. The centre then runs down: count of the roots in the
right half-plane for every pair of gains, with the stable regions of the four combinations of G and H; from there one
branch leads to what the stability asks of the tube wall, the other, through the check by two-way coupled runs, to
what it asks of the vacuum level.

Box types, one function each: container() tinted stage with a bold header | problem() filled with the stage colour,
white text | step() white, thin outline, text set flush left | loop() dashed frame with its statement in italics |
diamond() decision | mark() what a branch of the decision writes | deliverable() dark rounded box, bold white text.
Arrows are horizontal or vertical (path()). Coordinates are millimetres on the page from the lower left corner.

Every curve, field and printed result comes from stored results through make_figs.py, make_fig_flow.py and the
figs_v2 modules; the numbers are printed to the console (the later figure each inset repeats is given in brackets):
  phase velocity (Fig. 4a)         results_raw/figcache/waves.pkl (make_figs.waves_data)
  |G(i omega)|                     results_raw/Gdata.npz, shell under vacuum and beam, load at 300 m/s
  eight sectors (Fig. 2b)          geometry of hlstyle (a drawing to scale, not a result)
  Mach number (Fig. 8a)            code/cfd3d/exports/fields/coarse_euler_z{p,m}5 (make_fig_flow.plane_pair)
  C_a/p (Fig. 11b)                 results_raw/gpu/levels_dynamic.csv (make_figs.gpu_levels), code/cfd3d/results_3d.txt
  stable regions (Figs 5a, 13b,c)  D-decomposition curves of Eq. (1) with the stored G (Gdata.npz) and the calibrated
                                   H of make_figs.calibrated_tables; compared here with the stored root counts
                                   (figcache/stab_maps_levels.pkl) and stable ranges (figcache/stab_levels.pkl)
  smallest stable K_d (Fig. 5c)    tables/min_derivative_gain_vs_speed.csv (shell under vacuum, load at a point)
  growth rates (Fig. 14b)          figs_v2/fig13_coupled_check.data (figcache/coupled_rows.pkl,
                                   results_raw/gpu/<level>/coupled_analysis.npz)
  change of the range (Fig. 13a)   figcache/stab_levels.pkl, tables/stable_gain_width_vs_pressure.csv
Settings of the runs that are printed (not results): 300 m/s, 100 Pa in the 3D runs, sines of 0.5 mm, n up to 30.

The pale tints of the three containers are mixed from the palette of hlstyle and registered with its lint; the lint
also reports the bold type of the headers and deliverables, which is intended here (saved with strict=False).

Run:  $env:HL_OUT_DIR = "<folder>" ; python manuscript/figure_code/make_fig_framework.py   -> fig3_framework.pdf, .png
      (the PNG is the PDF rasterised by pdftoppm at 300 dpi; HL_FIG3_DEBUG=1 prints the side margins of every text
      block; verify() reports any text that leaves its box)
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import matplotlib.tri as mtri
from matplotlib.colors import to_hex, to_rgb
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.text import Text
from scipy.spatial import cKDTree

import hlstyle as hs
import make_figs as mf
import make_fig_flow as ff
from hlstyle import C3D, CLIT, CMESH, CROM, CSH, CSH2, FS, FS_N, FS_S, INK, RULE, T_ROM, TXT2

sys.path.insert(0, os.path.join(hs.HERE, "figs_v2"))
import fig5_ems_stability as f5                                      # noqa: E402  (stable_polygon, verify)
import fig13_coupled_check as f14                                    # noqa: E402  (growth rates of Fig. 14b)

sys.path.insert(0, os.path.join(hs.ROOT, "code"))
import hyperloop_tube_ems.ems_coupling as ec                         # noqa: E402

NAME = "fig3_framework"
EN = "\u2013"
DEBUG = os.environ.get("HL_FIG3_DEBUG", "") not in ("", "0")

# ------------------------------------------------------------------ settings of the runs (Sections 2.4-2.7)
V_RUN, P_3D, AMP_MM, N_HARM = 300, 100, 0.5, 30
OPERATING = (250.0, 333.3)                     # operating speeds, m/s (band of Figs 4 and 5)
KD_BAR, KP_ROW = 20.0, 40.0                    # K_d of the stable ranges (kV s/m); K_p of the smallest stable K_d (kV/m)
WORD = {9: "nine"}

# ------------------------------------------------------------------ grid (mm)
W, H = 166.0, 150.0
MARG, GUT = 0.4, 7.0                           # outer margin; gutter that carries G(s) and H(s)
WS, PAD = 46.0, 1.8                            # side containers; padding of a container
WC = W - 2 * MARG - 2 * GUT - 2 * WS           # container of the vehicle
XL, XC, XR = MARG, MARG + WS + GUT, W - MARG - WS
Y0, Y1 = MARG, H - MARG
YH = Y1 - 5.9                                  # top of the first box in every container
GAP = 2.9                                      # length of an arrow between two boxes
LEAD, FIRST, LAST, TX = 3.25, 3.05, 1.55, 1.4  # line pitch | first baseline below the top | below the last | text inset
YD, HD = Y0 + PAD, FIRST + 2 * LEAD + LAST     # deliverables of the three containers: bottom and height (three lines)
BAND, LIN = 4.0, 1.3                           # band of a loop statement; inset of the boxes inside a loop
R_BOX, R_CONT = 0.7, 1.5


def bh(n, lead=LEAD):
    """Height of a box with n lines of 8 pt text."""
    return FIRST + (n - 1) * lead + LAST


# ------------------------------------------------------------------ colours
def tint(c, share):
    """The colour c mixed with white; share = part of the colour."""
    return to_hex(1.0 - share * (1.0 - np.array(to_rgb(c)))).upper()


F_WALL, F_AIR = tint(CSH, 0.06), tint(C3D, 0.06)
F_VEH = to_hex(hs.shade(hs.DIV_HEX[4], -0.04)).upper()              # pale warm grey: the neutral of the diverging map
hs.PALETTE |= {F_WALL, F_AIR, F_VEH}
TONE = {CSH: CSH2, C3D: CMESH["M2"], CROM: hs.PSEQ[1000.0], INK: RULE}      # lighter outline of the step boxes
BF_G = r"$\mathbfit{G}\mathbf{(}\mathbfit{s}\mathbf{)}$"
BF_H = r"$\mathbfit{H}\mathbf{(}\mathbfit{s}\mathbf{)}$"

FIT = []                                                             # (artists, box, name): checked after drawing


# =====================================================================================================
# Text
# =====================================================================================================
def tline(ax, x, y, parts, fs=FS_N, c=INK, ha="left", z=8, **kw):
    """One line on the baseline y. parts: a string, or a list of strings and (string, colour[, keywords]) set end to
    end; a number in the list is a gap in mm. Returns (artists, x0, x1)."""
    if isinstance(parts, str):
        parts = [parts]
    r, inv = ax.figure.canvas.get_renderer(), ax.transData.inverted()
    arts, x0 = [], x
    for p in parts:
        if isinstance(p, (int, float)):
            x += p
            continue
        s, col, extra = (p, c, {}) if isinstance(p, str) else (p[0], p[1] or c, p[2] if len(p) > 2 else {})
        t = ax.text(x, y, s, **{**dict(fontsize=fs, color=col, ha="left", va="baseline", zorder=z), **kw, **extra})
        x = inv.transform((t.get_window_extent(r).x1, 0))[0]
        arts.append(t)
    sh = {"left": 0.0, "center": -(x - x0) / 2, "right": -(x - x0)}[ha]
    for t in arts:
        t.set_x(t.get_position()[0] + sh)
    return arts, x0 + sh, x + sh


def block(ax, x, ytop, lines, box=None, name="", lead=LEAD, **kw):
    """Lines flush left on the baseline grid, the first FIRST below ytop; box = (x0, y0, x1, y1) for the fit check."""
    arts = []
    for i, ln in enumerate(lines):
        arts += tline(ax, x, ytop - FIRST - i * lead, ln, **kw)[0]
    if box is not None:
        FIT.append((arts, box, name))
    return arts


def cblock(ax, x, y, w, h, lines, name="", fs=FS_N, lead=LEAD, **kw):
    """Lines centred in the box (x, y, w, h)."""
    y0 = y + h / 2 + (len(lines) - 1) * lead / 2 - 0.33 * fs * 25.4 / 72
    arts = []
    for i, ln in enumerate(lines):
        arts += tline(ax, x + w / 2, y0 - i * lead, ln, fs=fs, ha="center", **kw)[0]
    FIT.append((arts, (x, y, x + w, y + h), name))
    return arts


# =====================================================================================================
# Box types
# =====================================================================================================
def rbox(ax, x, y, w, h, fc, ec, lw, r=R_BOX, ls="-", z=2.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
                       joinstyle="round", capstyle="butt")
    ax.add_patch(p)
    return p


def container(ax, x, w, c, fill, header):
    """Stage: tinted, outlined, with a bold header in the stage colour."""
    rbox(ax, x, Y0, w, Y1 - Y0, fill, c, 0.8, r=R_CONT, z=0.5)
    arts = tline(ax, x + PAD + 0.2, Y1 - 4.05, header, fs=FS_S, c=c, fontweight="bold")[0]
    FIT.append((arts, (x, YH, x + w, Y1), "header"))


def problem(ax, x, ytop, w, lines, c, name="problem"):
    """Problem box: filled with the stage colour, white text, centred. Returns its lower edge."""
    h = bh(len(lines))
    rbox(ax, x, ytop - h, w, h, c, c, 0.5, r=1.0)
    cblock(ax, x, ytop - h, w, h, lines, name=name, c="white")
    return ytop - h


def step(ax, x, ytop, w, lines, tone, name="step", h=None, wtext=None, tx=TX, **kw):
    """Step box: white, 0.5 pt outline in a lighter tone of the stage colour, text flush left at the top.
    Returns its lower edge."""
    h = bh(len(lines), kw.get("lead", LEAD)) if h is None else h
    rbox(ax, x, ytop - h, w, h, "white", tone, 0.5)
    block(ax, x + tx, ytop, lines, box=(x, ytop - h, x + (wtext or w), ytop), name=name, **kw)
    return ytop - h


def loop(ax, x, y, w, h, c, statement):
    """Loop: dashed sub-container; its statement in italics at the upper right."""
    rbox(ax, x, y, w, h, "none", c, 0.6, r=1.1, ls=(0, (3.2, 1.8)), z=1.5)
    arts = tline(ax, x + w - TX, y + h - 2.95, statement, c=c, ha="right", fontstyle="italic")[0]
    FIT.append((arts, (x, y + h - BAND, x + w, y + h), "loop statement"))


def deliverable(ax, x, y, w, h, c, lines, name="deliverable"):
    """Deliverable: dark rounded box, bold white text."""
    rbox(ax, x, y, w, h, c, c, 0.5, r=2.2)
    cblock(ax, x, y, w, h, lines, name=name, c="white", fontweight="bold")


def diamond(ax, xc, yc, w, h, text):
    """Decision: white diamond with an ink outline."""
    ax.add_patch(Polygon([(xc - w / 2, yc), (xc, yc + h / 2), (xc + w / 2, yc), (xc, yc - h / 2)], closed=True,
                         fc="white", ec=INK, lw=0.6, joinstyle="miter", zorder=2))
    tline(ax, xc, yc - 0.95, text, ha="center")


def mark(ax, x, yc, fc, word, side):
    """What a branch of the decision writes into the maps: a swatch of the map with its word; x is the edge of the
    swatch at which the arrow arrives; side = 'left': the word stands left of the swatch."""
    s = 2.5
    x0 = x - s if side == "left" else x
    ax.add_patch(Rectangle((x0, yc - s / 2), s, s, fc=fc, ec=INK, lw=0.4, zorder=3))
    if side == "left":
        tline(ax, x0 - 0.8, yc - 0.9, word, ha="right")
    else:
        tline(ax, x0 + s + 0.8, yc - 0.9, word)


# =====================================================================================================
# Arrows: horizontal or vertical only
# =====================================================================================================
def path(ax, pts, c=INK, lw=0.6, head=(3.0, 1.0), arrow=True):
    """Orthogonal connector through pts; with arrow=True a head ends on the last point."""
    P = np.asarray(pts, float)
    assert all(min(abs(d)) < 1e-9 for d in np.diff(P, axis=0)), pts
    n = len(P) - 1 if arrow else len(P)
    if n > 1:
        ax.plot(P[:n, 0], P[:n, 1], color=c, lw=lw, solid_joinstyle="miter", solid_capstyle="projecting", zorder=6)
    if arrow:
        ax.add_patch(FancyArrowPatch(P[-2], P[-1], arrowstyle=f"-|>,head_length={head[0]},head_width={head[1]}",
                                     mutation_scale=1.0, lw=lw, fc=c, ec=c, shrinkA=0, shrinkB=0, joinstyle="miter",
                                     capstyle="butt", zorder=7))


def down(ax, x, y0, y1, **kw):
    path(ax, [(x, y0), (x, y1)], **kw)


def carrier(ax, side, y_from, y_to, x_from, x_to, c, s):
    """The heavy arrow of a transfer function: from the deliverable into the gutter, up, and into the equation."""
    xg = XC - GUT / 2 if side == "left" else XR - GUT / 2
    path(ax, [(x_from, y_from), (xg, y_from), (xg, y_to), (x_to, y_to)], c=c, lw=1.4, head=(5.0, 2.1))
    yl = y_to - 9.0                                                  # the name stands below the elbow, beside the equation
    ax.add_patch(Rectangle((xg - GUT / 2 + 0.35, yl - 2.1), GUT - 0.7, 4.2, fc="white", ec="none", zorder=7.5))
    tline(ax, xg, yl - 0.95, s, fs=FS_N, c=c, ha="center")


# =====================================================================================================
# Insets: thumbnails of the results
# =====================================================================================================
def inset(fig, x, y, w, h, kind="inset"):
    """Closed 0.7 pt frame with inward major ticks on four sides (variant 'inset' of hlstyle.frame)."""
    a = hs.axes(fig, x, y, w, h, kind=kind)
    a.patch.set_visible(False)
    a.set_zorder(5)
    a.tick_params(which="major", pad=1.6, labelsize=FS_N)
    a.tick_params(axis="x", which="major", pad=2.8)                  # the two labels at the corner keep apart
    return a


def ticks(a, x=None, y=None):
    """Tick values of an inset: dicts value -> label."""
    a.minorticks_off()
    for d, set_t, set_l in ((x, a.set_xticks, a.set_xticklabels), (y, a.set_yticks, a.set_yticklabels)):
        if d is not None:
            set_t(list(d))
            set_l(list(d.values()))
    a.minorticks_off()


def note(a, x, y, s, c=TXT2, **kw):
    return hs.label(a, x, y, s, **{**dict(c=c, fs=FS_N), **kw})


def ytitle(a, s, dx=0.0, **kw):
    """Quantity and unit of the ordinate, above its upper end; dx in points."""
    return note(a, 0, 1, s, coords="axes", va="bottom", **{**dict(c=INK, ha="left", dx=dx, dy=2.4), **kw})


def in_waves(fig, x, y, w, h, d):
    """Phase velocity of the lowest branch of each order against wavelength (Fig. 4a)."""
    a = inset(fig, x, y, w, h)
    lam = d["lam"]
    a.set_xscale("log"); a.set_xlim(1, 300); a.set_ylim(0, 1400)
    hs.band(a, *OPERATING, axis="y")
    for k in ("n0", "n4", "n3"):
        a.plot(lam, d[k], color=CSH2, lw=0.7, zorder=3)
    a.plot(lam, d["beam"], **hs.ROLE["beam"])
    a.plot(lam, d["n2"], **{**hs.ROLE["shell"], "lw": 1.2})
    for k, c in (("beam", CLIT), ("n2", CSH)):
        hs.dots(a, d[k + "_crit"][1], d[k + "_crit"][0], c, ms=3.8, clip_on=True)
    ticks(a, {1: "1", 10: "10", 100: "100 m"}, {0: "0", 500: "500", 1000: "1000"})
    ytitle(a, r"$\omega/k$ (m/s)", dx=-18)
    return a


def in_receptance(fig, x, y, w, h, g):
    """|G(i omega)| of the shell under vacuum and of the beam, load moving at 300 m/s."""
    a = inset(fig, x, y, w, h)
    f = g["Om"] / (2 * np.pi)
    s = (f >= 1.0) & (f <= 100.0)
    G, B = np.abs(g[f"shell_V{V_RUN}_Gi"]), np.abs(g[f"beam_V{V_RUN}_Gi"])
    a.loglog(f[s], B[s], **hs.ROLE["beam"])
    a.loglog(f[s], G[s], **{**hs.ROLE["shell"], "lw": 1.2})
    a.set_xlim(1, 100); a.set_ylim(1.5e-10, 3e-7)
    ticks(a, {1: "1", 10: "10", 100: "100 Hz"}, {1e-9: r"$10^{-9}$", 1e-8: r"$10^{-8}$", 1e-7: r"$10^{-7}$"})
    a.get_xticklabels()[-1].set_ha("right")
    ytitle(a, r"$|G(\mathrm{i}\omega)|$ (m/N)", dx=-20)
    note(a, 1.25, np.interp(1.25, f, G), "shell", c=CSH, va="top", dy=-2.5)
    note(a, 1.25, np.interp(1.25, f, B), "beam", va="top", dy=-2.5)
    note(a, 1, 1, f"load at {V_RUN} m/s", coords="axes", ha="right", va="bottom", dy=2.4)
    print(f"|G|, 1-100 Hz (m/N): shell {G[s].min():.2e} to {G[s].max():.2e}, beam {B[s].min():.2e} to {B[s].max():.2e}; "
          f"static shell / beam {G[0] / B[0]:.1f}")
    return a


def draw_sectors(ax, x, y, k):
    """Cross-section to scale with the eight sectors of the half section about the pod centre (edges every 22.5
    degrees, Fig. 2b); (x, y): tube centre on the page, k: mm on the page per metre."""
    ax.add_patch(Circle((x, y), k * hs.R, fc="white", ec=INK, lw=0.7, zorder=4))
    yc = y + k * hs.E0
    for phi in np.radians(np.arange(0.0, 180.1, 22.5)):
        e = np.array([np.sin(phi), np.cos(phi)])
        b = hs.E0 * e[1]
        s1 = -b + np.sqrt(b * b + hs.R ** 2 - hs.E0 ** 2)          # from the pod centre to the tube wall
        P = np.array([x, yc]) + k * np.outer([hs.RP, s1], e)
        ax.plot(P[:, 0], P[:, 1], color=CROM, lw=0.7, zorder=4.5)
    ax.add_patch(Circle((x, yc), k * hs.RP, fc=hs.F_BODY, ec=INK, lw=0.6, zorder=5))
    path(ax, [(x + 0.2, yc), (x + 0.2, yc + 2.2)], head=(2.6, 0.9))
    path(ax, [(x + 0.2, yc), (x + 0.2, yc - 2.2)], head=(2.6, 0.9))
    tline(ax, x - 2.3, yc - 0.9, "$u$")


def in_mach(fig, x, y, w, cen, M):
    """Mach number on the symmetry plane at 300 m/s, mesh M1: triangulation, colour map and limits of Fig. 8a.
    Returns the height of the strip."""
    VE, X0, X1, R, E0 = ff.VE, ff.X0, ff.X1, hs.R, hs.E0
    h = w / (X1 - X0) * 2 * R * VE
    a = hs.axes(fig, x, y, w, h, kind="image", small=True)
    a.set_zorder(5)
    s = (cen[:, 0] > X0 - 1) & (cen[:, 0] < X1 + 1)
    xx, zz, m = cen[s, 0], cen[s, 1], M[s]
    ox, r = hs.pod_outline(300)
    ox = np.r_[ox[:300], np.arange(hs.LN + 0.05, hs.LP - hs.LT, 0.05), ox[300:]]
    r = hs.rpod(ox)
    xw = np.arange(X0 - 1, X1 + 1, 0.05)                            # the walls take the value of the nearest face
    px = np.r_[ox, ox, xw, xw]
    pz = np.r_[E0 + r, E0 - r, np.full(len(xw), R), np.full(len(xw), -R)]
    j = cKDTree(np.c_[xx, zz * VE]).query(np.c_[px, pz * VE])[1]
    xx, zz, m = np.r_[xx, px], np.r_[zz, pz], np.r_[m, m[j]]
    tri = mtri.Triangulation(xx, zz * VE)
    t = tri.triangles
    cx, cz = xx[t].mean(1), zz[t].mean(1)
    ex = np.max(np.abs(xx[t] - np.roll(xx[t], 1, axis=1)), axis=1)
    tri.set_mask((np.abs(cz - E0) < hs.rpod(cx) - 1e-3) | (ex > 0.6))
    a.set_xlim(X0, X1); a.set_ylim(-R * VE, R * VE)
    a.tripcolor(tri, m, cmap=hs.SEQ, vmin=0, vmax=ff.MMAX, shading="gouraud", rasterized=True)
    hs.body(a, np.r_[np.c_[ox, (E0 + r) * VE], np.c_[ox, (E0 - r) * VE][::-1]], zorder=6, lw=0.5)
    a.set_xticks([]); a.set_yticks([])
    hs.label(a, 0.5 * hs.LP, E0 * VE, "Mach number", c=TXT2, fs=FS_N, ha="center", va="center_baseline")
    # colour key: a bar of the same height at the right
    ca = hs.axes(fig, x + w + 1.2, y, 1.6, h, kind="cbar")
    ca.set_zorder(5)
    ca.imshow(np.linspace(0, ff.MMAX, 256)[:, None], cmap=hs.SEQ, vmin=0, vmax=ff.MMAX, origin="lower", aspect="auto",
              extent=(0, 1, 0, ff.MMAX), interpolation="bilinear")
    ca.set_xticks([]); ca.yaxis.tick_right()
    ca.set_yticks([1, 2]); ca.set_yticklabels(["1", "2"])
    ca.tick_params(axis="y", which="both", left=False, labelsize=FS_N, pad=1.2)
    ca.axhline(1.0, color=INK, lw=0.5)
    assert m.max() <= ff.MMAX + 1e-9
    return h


def in_damping(fig, x, y, w, h, L, Crom):
    """C_a/p against frequency at 100 Pa: ROM without friction, 3D on M1-M4, 3D at zero cell size (Fig. 11b)."""
    a = inset(fig, x, y, w, h)
    f = L["f"]
    hs.log_f_axis(a, ticks=(2, 10, 40), lim=(1.8, 47))
    YL = (-0.088, 0.195)
    a.set_ylim(*YL)
    cqs = -0.5 * mf.RHO_P * V_RUN * mf.S_EFF                        # quasi-steady value, as in make_figs.H_qs
    a.plot([1.8, 4.7], [cqs, cqs], **hs.ROLE["qs"])
    a.plot([1.8, 47], [0, 0], color=RULE, lw=0.4, zorder=1)
    for m in mf.MESH:
        a.plot(f, L[m]["C"], **{**hs.mesh_role(m), "lw": 1.2 if m == "M4" else 0.8})
    a.plot(f, L["Cext"], **{**hs.ROLE["ext"], "lw": 0.9})
    a.plot(f, Crom, **hs.ROLE["rom_cmp"])
    hs.dots(a, f, Crom, CROM, marker="s", ms=2.8, open=True, mew=0.7)
    hs.dots(a, f, L["M4"]["C"], C3D, ms=3.0)
    hs.dots(a, f[-1], L["Cext"][-1], C3D, ms=3.0, open=True, mew=0.8)
    ticks(a, {2: "2", 10: "10", 40: "40 Hz"}, {0: "0", 0.1: "0.1"})
    ytitle(a, f"$C_a/p$ (m s) at {P_3D} Pa", dx=-16)
    note(a, 2.0, YL[1], "ROM without\nfriction", c=T_ROM, va="top", dx=2.5, dy=-3)
    u = (YL[1] - YL[0]) / h                                          # data units per mm: the names stand 2.45 mm apart
    y4 = L["M4"]["C"][-1] + 1.0 * u
    for i, (s_, c_) in enumerate((("M1", INK), ("M4", C3D), ("zero", C3D), ("cell size", C3D))):
        note(a, 47, y4 + (1 - i) * 2.45 * u, s_, c=c_, dx=3)
    note(a, 5.2, cqs, "quasi-steady", va="center_baseline")
    print(f"C_a/p at {f[0]:g}-{f[-1]:g} Hz (m s): ROM {Crom.min():.4f}-{Crom.max():.4f}, M1 {L['M1']['C'].min():.4f}-"
          f"{L['M1']['C'].max():.4f}, M4 {L['M4']['C'].min():.4f}-{L['M4']['C'].max():.4f}, zero cell size "
          f"{L['Cext'].min():.4f}-{L['Cext'].max():.4f}, quasi-steady {cqs:.4f}")
    return a


def in_map(fig, x, y, w, h, curve, role, ref=None):
    """Stable gains in the plane K_p = 0-110 kV/m, K_d = 0-60 kV s/m: tint and boundary; ref: dotted boundary of the
    same guideway without air."""
    a = inset(fig, x, y, w, h)
    a.set_xlim(0, 110); a.set_ylim(0, 60)
    a.add_patch(Polygon(f5.stable_polygon(*curve), closed=True, fc=hs.F_STABLE, ec="none", zorder=0))
    if ref is not None:
        a.plot(np.r_[ref[0][0], ref[0]], np.r_[60.0, ref[1]], **{**hs.ROLE["noair"], "lw": 0.8, "zorder": 5})
    a.plot(np.r_[curve[0][0], curve[0]], np.r_[60.0, curve[1]], **{**role, "lw": 1.0, "zorder": 6})
    ticks(a, {0: "", 110: ""}, {0: "", KD_BAR: "", 60: ""})
    return a


def in_growth(fig, x, y, w, h, G):
    """Growth rate against K_p at 1 atm, rigid guideway: roots of chi(s) (lines), coupled runs (symbols) (Fig. 14b)."""
    runs, kp, lines, limit = G
    a = inset(fig, x, y, w, h)
    k = kp / 1e3
    a.set_xlim(28, 62); a.set_ylim(-0.92, 1.0)                   # the free upper left corner takes the one name
    a.plot([28, 62], [0, 0], color=RULE, lw=0.4, zorder=1)
    a.plot(k, lines["no air"], **{**hs.ROLE["noair"], "lw": 0.9})
    a.plot(k, lines["ROM"], **{**hs.ROLE["rom_cmp"], "lw": 0.9})
    a.plot(k, lines["M2"], **{**hs.ROLE["3d"], "lw": 1.0})
    hs.dots(a, runs["ROM"][0] / 1e3, runs["ROM"][1], CROM, marker="s", ms=4.0)
    hs.dots(a, runs["M2"][0] / 1e3, runs["M2"][1], C3D, ms=2.7)
    for v in (limit["no air"] / 1e3, limit["M2"] / 1e3):            # where the roots cross zero: the stability limits
        a.plot([v, v], [-0.06, 0.06], color=INK, lw=0.6, zorder=6.5)
    ticks(a, {30: "30", 50: "50 kV/m"}, {0: "0"})
    note(a, 1, 1, r"$\sigma$ (s$^{-1}$) against $K_p$", c=INK, coords="axes", ha="right", va="bottom", dy=2.4)
    note(a, 28, 1.0, "no air", c=INK, va="top", dx=1.5, dy=-2.6)
    print("stability limits marked in the check (kV/m): no air %.1f, 3D on M2 %.1f" % (limit["no air"] / 1e3, limit["M2"] / 1e3))
    return a


def in_kdmin(fig, x, y, w, h, d):
    """Smallest stable K_d at K_p = 40 kV/m against speed, without air, load at a point along the tube (Fig. 5c)."""
    _, col = mf.read_csv("min_derivative_gain_vs_speed.csv")
    V = col("V")
    yv = col(f"shell_vac_Kdmin_Kp{KP_ROW:.0f}k") / 1e3
    kd_rigid = (KP_ROW * 1e3 - ec.Kp_min) / ec.a_c / 1e3
    vc = float(d["n2_crit"][0])
    a = inset(fig, x, y, w, h)
    a.set_xlim(30, 695); a.set_ylim(0, 48)
    hs.band(a, *OPERATING)
    a.plot([vc, vc], [0, 48], color=RULE, lw=0.4, zorder=1)
    a.plot([30, 695], [kd_rigid] * 2, **{**hs.ROLE["noair"], "lw": 0.9})
    a.plot(V, yv, **{**hs.ROLE["shell"], "lw": 1.2})
    k3 = int(np.argmin(np.abs(V - V_RUN)))
    hs.dots(a, V[k3], yv[k3], CSH, ms=3.6)
    ticks(a, {300: "300", 600: "600 m/s"}, {0: "0", 20: "20", 40: "40"})
    note(a, 30, kd_rigid, "rigid", c=INK, va="bottom", dx=4, dy=1.5)
    note(a, 30, 4.7, "shell", c=CSH, dx=2.9)
    note(a, V[k3] + 53, yv[k3], f"{yv[k3]:.1f}", c=CSH, ha="center", va="bottom", dy=1.5)
    note(a, vc, 48, r"$c_{\mathrm{cr},2}$", c=INK, va="top", dx=2, dy=-2.5)
    print(f"smallest stable K_d at K_p = {KP_ROW:g} kV/m (kV s/m): rigid {kd_rigid:.1f}; shell, point load, at {V[k3]:g} "
          f"m/s {yv[k3]:.1f}; last speed with a stable K_d <= 40: {V[np.isfinite(yv)].max():g} m/s; c_cr,2 = {vc:.1f} m/s")
    return a


def in_width(fig, x, y, w, h, S, p_qs, qs):
    """Change of the stable K_p range relative to no air against tube pressure, rigid guideway (Fig. 13a)."""
    a = inset(fig, x, y, w, h)
    pp = S["p"]
    a.set_xscale("log"); a.set_xlim(100, 1.4e5); a.set_ylim(-90, 66)
    a.plot([100, 1.4e5], [0, 0], color=RULE, lw=0.4, zorder=1)
    a.plot(p_qs, qs, **{**hs.ROLE["qs"], "lw": 0.9})
    a.plot(pp, S["rom"], **{**hs.ROLE["rom_cmp"], "lw": 0.9})
    a.plot(pp, S["ext"], **{**hs.ROLE["ext"], "lw": 0.9})
    a.plot(pp, S["M4"], **{**hs.ROLE["3d"], "lw": 1.2})
    hs.dots(a, pp[-1], S["rom"][-1], CROM, marker="s", ms=3.0)
    hs.dots(a, pp[-1], S["ext"][-1], C3D, ms=3.0, open=True, mew=0.8, zorder=6.5)
    hs.dots(a, pp[-1], S["M4"][-1], C3D, ms=3.4)
    pct = lambda v: hs.mtext(v, "{:+.0f}")
    ticks(a, {100: "100 Pa", mf.PATM: "1 atm"}, {-50: hs.mtext(-50, "{:.0f}"), 0: "0", 50: "50%"})
    a.get_xticklabels()[-1].set_ha("right")
    a.get_xticklabels()[0].set_ha("left")
    note(a, 100, 45, f"ROM {pct(S['rom'][-1])}%", c=T_ROM, dx=4)
    note(a, 100, 22, "3D", c=C3D, dx=4)
    note(a, 100, 0, "no air", va="top", dx=4, dy=-1.8)
    note(a, 100, -73, "quasi-steady", dx=4)          # below the tick at -50, its value above the tick
    note(a, 2.6e4, -44.5, f"{pct(qs[-1])}%", ha="right")
    return a


# =====================================================================================================
# Data
# =====================================================================================================
def boundary_curve(key=None, Hi=None, kp_end=110.0):
    """(K_p, K_d) in kV/m, kV s/m on which chi(i Om) = 0, Eq. (13), from K_d = 0 up to the first point beyond the
    window; key: stored receptance of the guideway (None: rigid), Hi: air transfer function on the frequency grid."""
    g = mf.gdata()
    Om = g["Om"]
    G = g[key + "_Gi"] if key else np.zeros_like(Om, complex)
    kp, kd = ec.d_curve(Om, G, np.zeros_like(Om, complex) if Hi is None else Hi)
    kp, kd = kp / 1e3, kd / 1e3
    n = int(np.argmax((kp > kp_end) | (kd > 63.0))) + 1
    return kp[:n], kd[:n]


def load():
    D = dict(waves=mf.cached("waves", mf.waves_data), G=mf.gdata(), L=mf.gpu_levels(),
             Crom=mf.res3d()[0]["coarse"]["CROM"],                   # ROM without friction, motion of the 3D runs
             S=mf.cached("stab_levels", mf.stab_data))
    w, L, S = D["waves"], D["L"], D["S"]
    _, cw = mf.read_csv("stable_gain_width_vs_pressure.csv")       # quasi-steady: closed form, as in Fig. 13a
    D["p_qs"], D["qs"] = cw("p_Pa"), 100 * (cw("width_ratio_old") - 1)
    # stable regions of the four combinations of G and H: boundary curves, compared with the stored results
    F = mf.cached("stab_maps_levels", mf.stab_maps_fine)
    tab, corr = mf.calibrated_tables()
    Hi = mf.H_tables(*mf.tables_at(tab, mf.PATM, corr["M4"]), mf.PATM)[0]
    shell = f"shell_V{V_RUN}_1atm"
    cur = dict(rigid=boundary_curve(), rigid_air=boundary_curve(None, Hi), shell=boundary_curve(shell),
               shell_air=boundary_curve(shell, Hi))
    print("boundary curves against the stored root counts (shell guideway, 300 m/s, 1 atm inside):")
    for k, m in (("shell", "map_none"), ("shell_air", "map_3d")):
        f5.verify(k, f5.stable_polygon(*cur[k]), F["kp"] / 1e3, F["kd"] / 1e3, F[m] == 0)
    rng = {}
    for k, stored in (("rigid", S["range0"]), ("rigid_air", S["ranges"]["M4"])):
        kp, kd = cur[k]
        lo, hi = np.array(stored) / 1e3
        print(f"  {k}: stable K_p at K_d = {KD_BAR:g} kV s/m from the curve {kp[0]:.2f}-{np.interp(KD_BAR, kd, kp):.2f}, "
              f"stored (grid of 0.1) {lo:.1f}-{hi:.1f} kV/m")
        assert abs(kp[0] - lo) < 0.11 and abs(np.interp(KD_BAR, kd, kp) - hi) < 0.11
        rng[k] = (lo, hi)
    D["cur"], D["rng"] = cur, rng
    D["share"] = {k: float(np.mean(S[k] == 0)) for k in ("map_none", "map_3d")}
    # coupled runs against the roots (Fig. 14b, Table 7)
    _, runs, kp, lines, limit = f14.data()
    D["growth"] = (runs, kp, lines, limit)
    rom, _ = mf.cached("coupled_rows", mf.coupled_data)
    q = {"ROM": np.array([[r["sigma_cpl"], r["sigma_root"], r["sigma_noair"]] for r in rom])}
    for m, lev in f14.LEVELS.items():
        z = np.load(os.path.join(mf.GPU, lev, "coupled_analysis.npz"))
        q[m] = np.c_[z["sigma_cpl"], z["sigma_cont"], z["sigma_noair"]]
    dev = {m: 100 * np.abs((v[:, 0] - v[:, 2]) / (v[:, 1] - v[:, 2]) - 1).max() for m, v in q.items()}
    D["bound"] = int(np.ceil(max(dev.values())))
    polys, M, _ = ff.plane_pair("coarse", "euler")                  # mesh M1, mean of the runs at +5 and -5 mm
    D["cen"], D["M"] = ff.centres(polys), M
    D["c2"], D["cb"] = float(w["n2_crit"][0]), float(w["beam_crit"][0])
    D["cells"] = [L[m]["cells"] / 1e6 for m in mf.MESH]
    D["beta"] = (hs.RP / hs.R) ** 2
    assert abs(S["p"][0] - 10.0) < 1e-6 and abs(S["p"][-1] - mf.PATM) < 1e-6
    xg, mg = ff.gap_mean(D["cen"], ff.areas(polys), M)
    print(f"critical speeds: n = 2 {D['c2']:.1f} m/s at {w['n2_crit'][1]:.1f} m, beam {D['cb']:.1f} m/s at "
          f"{w['beam_crit'][1]:.1f} m")
    print(f"frequencies of the forced heave (Hz): {L['f'].tolist()}; cells (million): {np.round(D['cells'], 3).tolist()}")
    print(f"blockage ratio {D['beta']:.3f}; tube pressures of the stability analysis {S['p'][0]:g} to {S['p'][-1]:g} Pa")
    print("change of the stable range at 1 atm (%): quasi-steady", round(float(D["qs"][-1]), 1),
          {k: round(float(S[k][-1]), 1) for k in ("rom", "M4", "ext")})
    print("stable share of the window, shell, 300 m/s, 1 atm inside:", {k: round(v, 3) for k, v in D["share"].items()})
    print("air-induced change of the growth rate, coupled run against root, largest difference (%):",
          {m: round(float(v), 2) for m, v in dev.items()}, "-> printed bound", D["bound"])
    print(f"Mach number on the symmetry plane {M.min():.2f} to {M.max():.2f}; mean of the top gap at x = 10 m "
          f"{np.interp(10.0, xg, mg):.2f}")
    return D


# =====================================================================================================
# The three stages
# =====================================================================================================
def stage_wall(fig, ax, D):
    """Tube wall -> G(s). Returns the height of the middle of the deliverable."""
    c, tone = CSH, TONE[CSH]
    x, w = XL + PAD, WS - 2 * PAD
    xm = x + w / 2
    container(ax, XL, WS, c, F_WALL, ["Tube wall: ", BF_G])
    y = problem(ax, x, YH, w, [
        "Magnet force moving at $V$ along the",
        "crown of a thin steel tube under the",
        r"pressure difference $\Delta p=p_{\mathrm{atm}}-p$:",
        r"$\mathbf{A}_n(k,\,s)\,\mathbf{q}_n=[\,0,\ 0,\ q_n\,]^{\mathrm{T}}$"], c, "wall problem")
    op = [r"Sanders shell, waves $e^{-\mathrm{i}kx}$:",
          r"$\mathbf{A}_n=\mathbf{K}_n(1+\zeta_s s)+\mathbf{K}_n^{\Delta p}+\mathbf{K}_n^{\mathrm{f}}$",
          r"         $+\,\rho_s h\,s^2\,\mathbf{I}$",
          r"prestress of the vacuum in $\mathbf{K}_n^{\Delta p}$:",
          r"$K^{\Delta p}_{33}=\Delta p\,(1-n^2)/R-\Delta p\,R\,k^2/2$",
          r"supports $k_d$, $c_d$ in $\mathbf{K}_n^{\mathrm{f}}$, on $n=1$"]
    po = [r"Poles $k$ of $[\mathbf{A}_n^{-1}(k,\,s+\mathrm{i}kV)]_{33}$:",
          "Fourier integral by residues"]
    lane = 6.2                                                       # the chain passes the side result in this lane
    lop = 3.5                                                        # line pitch of the operator: stacked indices
    hop = bh(len(op), lop)
    free = (y - GAP) - (YD + HD + GAP) - (BAND + hop + 2 * GAP + bh(len(po)) + LIN) - GAP
    pl = (free - bh(5) - bh(2) - 8.4 - 8.2) / 2                      # height of the two plots of this stage
    hS, hU = bh(5) + 8.4 + pl, bh(2) + 8.2 + pl
    # ---- loop over the circumferential orders
    yt = y - GAP
    hl = BAND + hop + GAP + hS + GAP + bh(len(po)) + LIN
    down(ax, xm, y, yt)
    loop(ax, x, yt - hl, w, hl, c, rf"for every order $n=0,\ldots,{N_HARM}$")
    xi, wi = x + LIN, w - 2 * LIN
    yo = step(ax, xi, yt - BAND, wi, op, tone, "operator", lead=lop)
    # side result of the operator: free waves and critical speeds (no outgoing arrow)
    xs, ws = xi + lane, wi - lane
    ys = yo - GAP
    down(ax, xs + ws / 2, yo, ys)
    step(ax, xs, ys, ws, [r"Free waves of $\mathbf{A}_n$: critical", r"speed $c_{\mathrm{cr},n}=\min\,\omega/k$"],
         tone, "free waves", h=hS)
    key = ((CSH, 1.2, rf"$n=2$: {D['c2']:.0f} m/s"), (CLIT, 1.0, f"beam: {D['cb']:.0f} m/s"),
           (hs.F_CONTEXT, 0, f"operating: {OPERATING[0]:.0f}{EN}{OPERATING[1]:.0f} m/s"))
    for i, (cc, lw_, s) in enumerate(key):
        yb = ys - FIRST - (2 + i) * LEAD
        if lw_:
            ax.plot([xs + TX, xs + TX + 3.0], [yb + 0.95] * 2, color=cc, lw=lw_, zorder=8)
        else:
            ax.add_patch(Rectangle((xs + TX, yb + 0.25), 3.0, 1.4, fc=cc, ec="none", zorder=8))
        FIT.append((tline(ax, xs + TX + 3.8, yb, s)[0], (xs, ys - hS, xs + ws, ys), "critical speeds"))
    in_waves(fig, xs + 8.6, ys - hS + 4.6, ws - 8.6 - 3.6, pl, D["waves"])
    # poles and residues
    yp = ys - hS - GAP
    down(ax, xi + lane / 2, yo, yp)
    yq = step(ax, xi, yp, wi, po, tone, "poles")
    assert abs(yq - LIN - (yt - hl)) < 1e-6
    # ---- sum over the orders
    yu = yt - hl - GAP
    down(ax, xm, yt - hl, yu)
    step(ax, x, yu, w, [r"Sum over $n$, magnet force spread", "over the rail width $b$"], tone, "sum", h=hU)
    in_receptance(fig, x + 9.6, yu - hU + 4.6, w - 9.6 - 3.0, pl, D["G"])
    down(ax, xm, yu - hU, YD + HD)
    assert abs(yu - hU - GAP - (YD + HD)) < 0.02
    deliverable(ax, x, YD, w, HD, c, [[BF_G, ": crown deflection"], "per unit magnet force, in",
                                      "the frame of the vehicle"], "G(s)")
    return YD + HD / 2


def stage_air(fig, ax, D):
    """Residual air -> H(s). Returns the height of the middle of the deliverable."""
    c, tone, L = C3D, TONE[C3D], D["L"]
    x, w = XR + PAD, WS - 2 * PAD
    xm = x + w / 2
    container(ax, XR, WS, c, F_AIR, ["Residual air: ", BF_H])
    y = problem(ax, x, YH, w, [
        "Force $F=H(s)\\,u$ on a pod heaving",
        "in choked gap flow: blockage ratio",
        rf"$\beta={D['beta']:.1f}$, speed $V={V_RUN}$ m/s, tube",
        "pressure $p$ from 10 Pa to 1 atm"], c, "air problem")
    # ---- two air models, stacked; both hang on one bus from the problem and feed one bus into the loop
    lane, tx = 2.8, 1.2
    xb, wb = x + lane, w - 2 * lane
    xl, xr = x + lane / 2, x + w - lane / 2
    k = 3.7                                                          # mm per metre in the cross-section
    dsec = 2 * k * hs.R
    rom = [[("Reduced-order model", T_ROM), " (ROM)"], "eight sectors of the", "half cross-section;",
           "$p$ = 10 Pa to 1 atm;", "cross-flow and wall friction"]
    y1 = y - 3.2
    y2 = step(ax, xb, y1, wb, rom, TONE[CROM], "ROM", tx=tx)
    hrom = bh(len(rom))
    draw_sectors(ax, xb + wb - 1.4 - dsec / 2, y1 - FIRST - 2 * LEAD + 0.65, k)     # beside the lines 2 to 4
    FIT.append((FIT[-1][0][2:5], (xb, y2, xb + wb - 1.4 - dsec + 0.4, y1), "ROM text beside the section"))
    y3 = y2 - 2.6
    e3 = [[("3D Euler simulations", C3D), f", {P_3D} Pa;"],
          f"M1{EN}M4: {D['cells'][0]:.1f}{EN}{D['cells'][-1]:.1f} million cells"]
    wm_ = wb - 2 * tx - 4.4
    hm = wm_ / (ff.X1 - ff.X0) * 2 * hs.R * ff.VE
    h3 = FIRST + LEAD + 1.3 + hm + 1.4
    y4 = step(ax, xb, y3, wb, e3, tone, "3D", h=h3, tx=tx)
    in_mach(fig, xb + tx, y4 + 1.4, wm_, D["cen"], D["M"])
    ya, yb_ = y2 + hrom / 2, y4 + h3 / 2                            # middles of the two boxes
    path(ax, [(xm, y), (xm, y - 1.5), (xl, y - 1.5), (xl, yb_)], arrow=False)
    path(ax, [(xl, ya), (xb, ya)])
    path(ax, [(xl, yb_), (xb, yb_)])
    yt = y4 - 3.4                                                    # top of the loop
    path(ax, [(xb + wb, ya), (xr, ya), (xr, yt + 1.7), (xm, yt + 1.7)], arrow=False)
    path(ax, [(xb + wb, yb_), (xr, yb_)], arrow=False)
    path(ax, [(xm, yt + 1.7), (xm, yt)])
    # ---- loop: identification
    s1 = [f"Forced heave, {WORD[len(L['f'])]} sines of",
          f"{AMP_MM:g} mm, {L['f'][0]:g}{EN}{L['f'][-1]:g} Hz; force minus",
          "that of the run without heave"]
    s2 = ["Least squares at each frequency:", r"$H(\mathrm{i}\omega)=-K(\omega)-\mathrm{i}\omega\,C_a(\omega)$"]
    hl = BAND + bh(len(s1)) + GAP + bh(len(s2)) + LIN
    loop(ax, x, yt - hl, w, hl, c, "for each $p$ (ROM), each mesh (3D)")
    xi, wi = x + LIN, w - 2 * LIN
    ys = step(ax, xi, yt - BAND, wi, s1, tone, "forced heave")
    down(ax, xm, ys, ys - GAP)
    step(ax, xi, ys - GAP, wi, s2, tone, "least squares")
    # ---- calibration and deliverable
    yu = yt - hl - GAP
    hU = yu - (YD + HD + GAP)
    down(ax, xm, yt - hl, yu)
    cal = ["ROM calibrated to 3D at each", "frequency: $K$ shifted, $C_a$ scaled;",
           "damping of mesh M4 and", "extrapolated to zero cell size"]
    step(ax, x, yu, w, cal, tone, "calibration", h=hU)
    in_damping(fig, x + 7.4, yu - hU + 4.6, w - 7.4 - 11.4, hU - bh(4) - 4.6 - 3.8, L, D["Crom"])
    down(ax, xm, yu - hU, YD + HD)
    deliverable(ax, x, YD, w, HD, c, [[BF_H, ": vertical air force"], "per unit heave, nearly",
                                      r"proportional to $\mathbfit{p}$"], "H(s)")
    return YD + HD / 2


def stage_vehicle(fig, ax, D):
    """Controlled vehicle: equation, root count over the gains, the four cases, check, the two requirements.
    Returns the height at which the two transfer functions enter the equation."""
    c, tone = INK, TONE[INK]
    x, w = XC + PAD, WC - 2 * PAD
    xm = x + w / 2
    container(ax, XC, WC, c, F_VEH, "Controlled vehicle")
    # ---- problem: the characteristic equation, Eq. (1), with G(s) and H(s) on chips in the colours of their stages
    he = 17.9
    ye = YH - he
    rbox(ax, x, ye, w, he, hs.F_DARK, hs.F_DARK, 0.5, r=1.0)
    box = (x, ye, x + w, YH)
    wt = dict(c="white")
    x0 = x + TX + 0.6
    FIT.append((tline(ax, x0, YH - 3.2, "Vehicle of mass $M$ under gap control $K_p$, $K_d$:", **wt)[0], box, "eq title"))
    yb = [YH - 8.0, YH - 12.5, YH - 16.6]
    a1 = tline(ax, x0, yb[0], r"$\chi(s)=(s+a)\,m(s)+[1+$", fs=FS, **wt)
    g = tline(ax, a1[2] + 1.1, yb[0], "$G(s)$", fs=FS, **wt)
    a2 = tline(ax, g[2] + 1.0, yb[0], r"$m(s)]$", fs=FS, **wt)
    probe = tline(ax, x0, yb[0], r"$\chi(s)=$", fs=FS)               # where the right-hand side begins
    xe = probe[2]
    probe[0][0].remove()
    b = tline(ax, xe, yb[1], r"$\times\,[\kappa\,(K_p+K_d\,s)-k_\Delta\,a]=0,$", fs=FS, **wt)
    c1 = tline(ax, x0, yb[2], r"$m(s)=Ms^2-$", fs=FS, **wt)
    hh = tline(ax, c1[2] + 1.3, yb[2], "$H(s)$", fs=FS, **wt)
    for t, col in ((g, CSH), (hh, C3D)):
        rbox(ax, t[1] - 0.7, t[0][0].get_position()[1] - 1.25, t[2] - t[1] + 1.4, 4.4, col, col, 0, r=0.8, z=2.5)
    FIT.append((a1[0] + g[0] + a2[0] + b[0] + c1[0] + hh[0], box, "equation"))
    # ---- loop over the gains: root count, decision, and the stable regions it fills
    wd, hd_, hmap, gx, gy = 15.0, 7.4, 9.4, 1.4, 1.2
    ml, mr = 4.6, 8.2                                                # margins of the maps: K_d ticks; names of the rows
    hl = BAND + bh(2) + 2.5 + hd_ + 1.8 + 3.3 + 2 * hmap + gy + 3.5 + 1.0
    yt = ye - GAP
    down(ax, xm, ye, yt)
    loop(ax, x, yt - hl, w, hl, c, r"for every pair of gains $(K_p,\,K_d)$")
    xi, wi = x + LIN, w - 2 * LIN
    y1 = step(ax, xi, yt - BAND, wi, [r"Number $N$ of roots of $\chi(s)$ with $\mathrm{Re}\,s>0$,",
                                      "counted by the argument principle"], tone, "root count")
    yd = y1 - 2.5 - hd_ / 2
    down(ax, xm, y1, yd + hd_ / 2)
    diamond(ax, xm, yd, wd, hd_, "$N=0$?")
    la = 5.4
    path(ax, [(xm - wd / 2, yd), (xm - wd / 2 - la, yd)])
    path(ax, [(xm + wd / 2, yd), (xm + wd / 2 + la, yd)])
    tline(ax, xm - wd / 2 - la / 2 + 0.3, yd + 0.8, "yes", ha="center", fontstyle="italic")
    tline(ax, xm + wd / 2 + la / 2 - 0.3, yd + 0.8, "no", ha="center", fontstyle="italic")
    mark(ax, xm - wd / 2 - la, yd, hs.F_STABLE, "stable", "left")
    mark(ax, xm + wd / 2 + la, yd, "white", "unstable", "right")
    # the four cases
    wm = (wi - ml - mr - gx) / 2
    xm0 = xi + ml
    ytop = yd - hd_ / 2 - 1.8 - 3.3                                  # top of the upper row of maps
    cur, rng = D["cur"], D["rng"]
    heads = (("no air, $H=0$", INK), ("air at 1 atm, $H(s)$", C3D))
    for j, (s, col) in enumerate(heads):
        tline(ax, xm0 + wm / 2 + j * (wm + gx), ytop + 1.05, s, c=col, ha="center")
    rows = (("rigid", ("rigid,", "$G=0$"), INK), ("shell", ("shell,", "$G(s)$"), CSH))
    role = dict(rigid={**hs.ROLE["noair"]}, shell=hs.ROLE["shell"], rigid_air=hs.ROLE["3d"], shell_air=hs.ROLE["3d"])
    for i, (r, lab, col) in enumerate(rows):
        ym = ytop - hmap - i * (hmap + gy)
        for n_, s in enumerate(lab):
            tline(ax, xm0 + 2 * wm + gx + 1.0, ym + hmap / 2 + 0.75 - n_ * LEAD, s, c=col)
        for j, k in enumerate((r, r + "_air")):
            a = in_map(fig, xm0 + j * (wm + gx), ym, wm, hmap, cur[k], role[k], ref=cur[r] if j else None)
            if i == 0:
                lo, hi = rng[k]
                a.plot([lo, hi], [KD_BAR] * 2, color=INK, lw=0.6, zorder=7)
                a.plot([lo, hi], [KD_BAR] * 2, ls="none", marker="|", ms=2.4, mec=INK, mew=0.6, zorder=7)
                note(a, 110, 0, f"{lo:.1f}{EN}{hi:.1f}", c=INK, ha="right", va="bottom", dx=-1.2, dy=0.4)
            else:
                for n_, s in enumerate(((f"{V_RUN} m/s,", r"$\Delta p=0$"), ("$H(s)$ from", "mesh M4"))[j]):
                    note(a, 110, 46.5 - (17 if j else 20) * n_, s, ha="right", dx=-3.2)
            if j == 0:
                ticks(a, None, {0: "", KD_BAR: f"{KD_BAR:.0f}", 60: ""} if i == 0 else {0: "0", KD_BAR: "", 60: "60"})
                if i == 1:
                    ticks(a, {0: "0", 110: "110"}, None)
                    note(a, 0.5, 0, "$K_p$ (kV/m)", c=INK, coords="axes", ha="center", va="top", dy=-2.6)
                    note(a, 0, 0.5, "$K_d$", c=INK, coords="axes", ha="right", dx=-2.2)
    ybm = ytop - 2 * hmap - gy                                       # bottom of the lower row of maps
    tline(ax, xm0 + 2 * wm + gx + mr - 0.4, ybm - 3.15, f"bars: $K_d={KD_BAR:.0f}$ kV s/m", c=TXT2, ha="right")
    yl = yt - hl
    assert abs(ybm - 3.5 - 1.0 - yl) < 1e-6
    # ---- the two branches: wall (left spine) and vacuum (right spine, through the check)
    wo = (w - 2.0) / 2
    xa, xb = x + wo / 2, x + wo + 2.0 + wo / 2
    hD = HD
    for kk, (col, s) in enumerate(((CSH, ["Tube wall: critical", r"speed $\mathbfit{c}_{\mathbf{cr,2}}$ and the",
                                          r"$\mathbfit{K}_{\mathbfit{d}}$ needed at speed $\mathbfit{V}$"]),
                                   (C3D, ["Vacuum level: stable", r"$\mathbfit{K}_{\mathbfit{p}}$ range at each",
                                          r"tube pressure $\mathbfit{p}$"]))):
        deliverable(ax, x + kk * (wo + 2.0), YD, wo, hD, col, s, "requirement")
    # check by coupled runs, on the vacuum branch
    lane = 3.4
    hk = bh(5)
    xk, wk = x + lane, w - lane
    yk = yl - GAP
    down(ax, xb, yl, yk)
    rbox(ax, xk, yk - hk, wk, hk, "white", tone, 0.5)
    wtx = 31.9                                                       # text column of the check
    block(ax, xk + TX, yk, ["Check, rigid guideway,", "1 atm: two-way coupled", 
                            [("3D", C3D), " and ", ("ROM", T_ROM), " runs against"],
                            r"the roots of $\chi(s)$ (lines);", rf"air effect on $\sigma$ within {D['bound']}%"],
          box=(xk, yk - hk, xk + wtx, yk), name="check")
    xg = xk + wtx + 4.0
    wg = xk + wk - 1.8 - xg
    in_growth(fig, xg, yk - hk + 4.4, wg, hk - 4.4 - 4.5, D["growth"])
    # evidence of the two requirements
    yv = yk - hk - GAP
    hv = yv - (YD + hD + GAP)
    path(ax, [(x + lane / 2, yl), (x + lane / 2, yv + GAP / 2), (xa, yv + GAP / 2), (xa, yv)])
    down(ax, xb, yk - hk, yv)
    step(ax, x, yv, wo, ["Shell, no air: smallest", "stable $K_d$ (kV s/m)", rf"at $K_p={KP_ROW:.0f}$ kV/m"], tone,
         "wall evidence", h=hv)
    S = D["S"]
    step(ax, x + wo + 2.0, yv, wo, ["Rigid guideway:", "stable $K_p$ range (bar)",
                                    f"{S['ext'][-1]:.0f}{EN}{S['M4'][-1]:.0f}% wider, 1 atm"], tone, "vacuum evidence", h=hv)
    hp = hv - bh(3) - 4.6 - 0.6
    in_kdmin(fig, x + 5.6, yv - hv + 4.6, wo - 5.6 - 2.6, hp, D["waves"])
    in_width(fig, x + wo + 2.0 + 6.8, yv - hv + 4.6, wo - 6.8 - 2.0, hp, D["S"], D["p_qs"], D["qs"])
    for xs_ in (xa, xb):
        down(ax, xs_, yv - hv, YD + hD)
    print(f"vehicle: maps {wm:.1f} x {hmap:.1f} mm, check {wk:.1f} x {hk:.1f} mm with a plot of {wg:.1f} x {hk - 8.9:.1f} mm, "
          f"evidence boxes {wo:.1f} x {hv:.1f} mm with plots {hp:.1f} mm high")
    return ye + he / 2


# =====================================================================================================
def verify(fig, ax):
    """Every registered text must lie inside its box with 0.6 mm to spare at the sides."""
    r, inv = fig.canvas.get_renderer(), ax.transData.inverted()
    bad = 0
    for arts, (x0, y0, x1, y1), name in FIT:
        lo = min(inv.transform((t.get_window_extent(r).x0, 0))[0] for t in arts) - x0
        hi = x1 - max(inv.transform((t.get_window_extent(r).x1, 0))[0] for t in arts)
        if DEBUG:
            print(f"  {name}: margins {lo:.1f} / {hi:.1f} mm")
        for t in arts:
            b = t.get_window_extent(r)
            (a0, b0), (a1, b1) = inv.transform([(b.x0, b.y0), (b.x1, b.y1)])
            if a0 < x0 + 0.6 or a1 > x1 - 0.6 or b0 < y0 + 0.2 or b1 > y1 - 0.2:
                bad += 1
                print(f"  DOES NOT FIT ({name}): {t.get_text()!r} x {a0:.1f}-{a1:.1f} in {x0:.1f}-{x1:.1f}, "
                      f"y {b0:.1f}-{b1:.1f} in {y0:.1f}-{y1:.1f}".encode("ascii", "backslashreplace").decode())
    print(f"fit check: {len(FIT)} blocks, {bad} texts outside their box")


def level_baselines(fig):
    """The PDF backend rounds the box of a mathtext string up to whole points, which lifts its baseline by up to 1 pt
    against plain text. Move each baseline-aligned line back, so that the lines of a block are evenly spaced."""
    parser = MathTextParser("path")
    for t in fig.findobj(Text):
        if "$" in t.get_text() and t.get_va() == "baseline" and t.axes is fig.axes[0]:
            _, _, _, glyphs, _ = parser.parse(t.get_text(), 72, t.get_fontproperties())
            ys = np.round([g[-1] for g in glyphs], 2)
            v, n = np.unique(ys, return_counts=True)
            t.set_y(t.get_position()[1] - v[np.argmax(n)] * 25.4 / 72)


def main():
    hs.setup()
    D = load()
    assert W == 166.0 and H <= 150.0
    fig = hs.figure(H, W)
    fig.set_dpi(300)                                               # text is measured at this resolution
    ax = hs.axes(fig, 0, 0, W, H, kind="blank")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_zorder(0)
    fig.canvas.draw()
    yg = stage_wall(fig, ax, D)
    yh = stage_air(fig, ax, D)
    ye = stage_vehicle(fig, ax, D)
    carrier(ax, "left", yg, ye, XL + WS - PAD, XC + PAD, CSH, "$G(s)$")
    carrier(ax, "right", yh, ye, XR + PAD, XC + WC - PAD, C3D, "$H(s)$")
    verify(fig, ax)
    if os.environ.get("HL_FIG3_LEVEL", "1") != "0":
        level_baselines(fig)
    pdf = hs.save(fig, NAME, strict=False)
    if shutil.which("pdftoppm"):                                     # the PNG is a picture of the PDF, 300 dpi
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", pdf, pdf[:-4]], check=True)


if __name__ == "__main__":
    main()
