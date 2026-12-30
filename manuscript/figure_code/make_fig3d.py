"""Fig. 1 of the manuscript: (a) the system in three dimensions, (b) the half model of the 3D simulations.

Line drawing on flat tones, all vector. (a) is a parallel oblique projection with the tube axis horizontal on the
page, X = x + A_OBL y, Y = z + B_OBL y, so that lengths along the tube and vertical lengths have one scale; the viewer
looks from the side y < 0, from ahead of the pod and slightly from above. (b) is the symmetry plane y = 0 on the same
scale and at the same place on the page, so that x = 0 (nose tip) of (b) lies under the nose tip of (a).
To scale: tube, pod, eccentricity, support spacing, refined box. Indicative: sections of rail, magnet and supports, and
the wall, which is thinner than the line that stands for it.
Frame of the pod, set-up of code/cfd3d/make_case.py.

    view3d(ax)      the 3D view in metres, no text; reused by the graphical abstract
    halfmodel(ax)   the strip of panel (b)
    air3d(ax)       dots of the residual air in the opening of the 3D view

Run:  python manuscript/figure_code/make_fig3d.py        (output folder: HL_OUT_DIR, default manuscript/figures)
"""
import numpy as np
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from contourpy import FillType, contour_generator

import airdots
import hlstyle as hs
from hlstyle import E0, LN, LP, LT, R, RP

# ----------------------------------------------------------------------------- inputs of the paper
RHO_A, RHO_S = 1400.0, 7850.0                  # mass per length of the beam (kg/m), density of steel (kg/m3)
H_WALL = RHO_A / (2 * np.pi * RHO_S * R)       # wall thickness of the equivalent tube (m), as in make_figs.waves_data
GAP = 0.015                                    # nominal magnet gap (m)
PIERS = (2.0, 18.0)                            # supports (m); their distance is the span of Section 3
X_IN, X_OUT, X_SHOCK = -300.0, 300.0, -25.0    # domain and initial shock (m), make_case.py
BOX = (-1.5, 21.5)                             # refined box (m), make_case.py

# ----------------------------------------------------------------------------- projection and light
A_OBL, B_OBL = -0.40, 0.22
VIEW = np.array([-A_OBL, -1.0, B_OBL]); VIEW = VIEW / np.linalg.norm(VIEW)         # towards the viewer
LIGHT = np.array([-0.25, -0.60, 0.76]); LIGHT = LIGHT / np.linalg.norm(LIGHT)
T_LIT, T_DARK = 0.74, 0.22                     # limits of the three flat tones in cos(normal, light)
LW_EDGE, LW_WALL = 0.5, 1.0
POD_TONES = (hs.POD3[0], hs.POD3[1], hs.POD3[1])   # Fig. 1a: the shaded side keeps the middle tone, 8 L* above the inner wall


def pj(x, y, z):
    x, y, z = np.broadcast_arrays(np.asarray(x, float), y, z)
    return np.stack([x + A_OBL * y, z + B_OBL * y], -1)


def ring(x, r, t0, t1, zc=0.0, n=121):
    """Projected arc of the circle of radius r in the plane x; theta (deg) from the crown towards +y (far side)."""
    t = np.radians(np.linspace(t0, t1, n))
    return pj(x, r * np.sin(t), zc + r * np.cos(t))


def fill(ax, P, c, z, ec="none", lw=0.0):
    ax.add_patch(Polygon(P, closed=True, fc=c, ec=ec, lw=lw, zorder=z, joinstyle="round"))


def stroke(ax, P, z, c=hs.INK, lw=LW_EDGE):
    ax.plot(P[:, 0], P[:, 1], color=c, lw=lw, zorder=z, solid_capstyle="round")


def shell_patch(ax, xa, xb, t0, t1, c, z, r=R):
    """Part of a cylinder between two stations and two angles."""
    fill(ax, np.r_[ring(xa, r, t0, t1), ring(xb, r, t1, t0)], c, z)


def outer_wall(ax, xa, xb, t0, t1, z):
    """Outer wall between the angles t0 and t1 in up to three flat tones."""
    t = np.linspace(t0, t1, 721); q = np.radians(t)
    s = np.sin(q) * LIGHT[1] + np.cos(q) * LIGHT[2]
    k = np.where(s > T_LIT, 0, np.where(s < T_DARK, 2, 1))
    cut = np.r_[0, np.where(np.diff(k))[0] + 1, len(t) - 1]
    for i, j in zip(cut[:-1], cut[1:]):
        shell_patch(ax, xa, xb, t[i], t[j], hs.TUBE3[k[i]], z)


def pod3d(ax, z, tones=hs.POD3):
    """Pod in three flat tones: the tone limits and the outline are contours on the surface, then projected."""
    m = np.linspace(0, 1, 401); u = np.linspace(-90, 270, 721)
    x = np.where(m < 0.3, LN * (1 - np.cos(m / 0.3 * np.pi / 2)),
                 np.where(m > 0.7, LP - LT + LT * np.sin((m - 0.7) / 0.3 * np.pi / 2),
                          LN + (m - 0.3) / 0.4 * (LP - LT - LN)))
    r = hs.rpod(x)
    a = np.where(x < LN, LN, LT); s = np.where(x < LN, x - LN, np.where(x > LP - LT, x - (LP - LT), 0.0))
    X, U = np.meshgrid(x, np.radians(u))
    n = np.stack([np.broadcast_to(s / a ** 2, X.shape), r * np.sin(U) / RP ** 2, r * np.cos(U) / RP ** 2], -1)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    vis, lit = n @ VIEW, n @ LIGHT
    def region(f, c, zz):
        polys, offs = contour_generator(m, u, f, fill_type=FillType.OuterOffset).filled(0.0, 9.0)
        for q, o in zip(polys, offs):
            xq, rq = np.interp(q[:, 0], m, x), np.interp(q[:, 0], m, r)
            uq = np.radians(q[:, 1])
            P = pj(xq, rq * np.sin(uq), E0 + rq * np.cos(uq))
            code = np.full(len(q), Path.LINETO, np.uint8)
            code[o[:-1]] = Path.MOVETO; code[o[1:] - 1] = Path.CLOSEPOLY
            ax.add_patch(PathPatch(Path(P, code), fc=c, ec="none", lw=0, zorder=zz))
    region(vis, tones[1], z)
    region(np.minimum(vis, lit - T_LIT), tones[0], z + 0.01)
    region(np.minimum(vis, T_DARK - lit), tones[2], z + 0.02)
    # outline: envelope of the projected sections (the pod is convex)
    t = np.linspace(0, 2 * np.pi, 361)
    xo, _ = hs.pod_outline(200)
    P = np.concatenate([pj(xi, hs.rpod(xi) * np.sin(t), E0 + hs.rpod(xi) * np.cos(t)) for xi in xo])
    fill(ax, hull(P), "none", z + 0.05, ec=hs.INK, lw=LW_EDGE)


def hull(P):
    """Convex hull (monotone chain)."""
    P = np.unique(np.round(P, 9), axis=0)
    def half(Q):
        h = []
        for q in Q:
            while len(h) > 1 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                  - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return np.array(half(P) + half(P[::-1]))


T_SIL = np.degrees(np.arctan(B_OBL))           # angle of the upper silhouette of the tube; the lower one is opposite
T_CUT = (0.0, 222.0)                           # the wall is kept from the crown over the far side to this angle


def view3d(ax, x_ends=(-6.4, 25.4), x_cut=(-4.8, 23.6), piers=PIERS, ground=True, foot=1.95,
           pod_tones=hs.POD3, magnet_depth=0.0):
    """The system in oblique projection, in metres on the page; returns the page height of the ground line. magnet_depth:
    how far (m) the drawn face of the magnet reaches down into the pod."""
    (xa, xb), (ca, cb) = x_ends, x_cut
    zg, wp, dp = -R - foot, 0.38, 0.55
    # supports: the side faces lie behind the tube, the front faces before it
    y = np.linspace(-dp, dp, 25)
    yg = pj(0, -dp, zg)[1]
    if ground:
        ax.plot([xa, xb], [yg, yg], color=hs.INK, lw=hs.LW_RULE, zorder=0.5)
    for xp in piers:
        fill(ax, np.r_[pj(xp - wp, y, -np.sqrt(R ** 2 - y ** 2)), pj(xp - wp, y[::-1], zg)], hs.POD3[2], 1,
             ec=hs.INK, lw=LW_EDGE)
        zt = -np.sqrt(R ** 2 - dp ** 2)
        fill(ax, pj([xp - wp, xp + wp, xp + wp, xp - wp], -dp, [zg, zg, zt, zt]), hs.POD3[0], 6, ec=hs.INK, lw=LW_EDGE)
    # inner wall seen through the opening
    shell_patch(ax, ca, cb + 1.0, T_SIL, T_SIL + 180, hs.TUBE3[1], 2)
    # rail at the crown, magnet on the pod: near faces only, seen from above
    zp, zm = E0 + RP, E0 + np.sqrt(RP ** 2 - 0.17 ** 2)
    fill(ax, pj([ca, cb + 1.0, cb + 1.0, ca], -0.15, [R - 0.085, R - 0.085, R - 0.005, R - 0.005]), hs.F_DARK, 2.5)
    pod3d(ax, 3, pod_tones)
    fill(ax, pj([4.0, 16.0, 16.0, 4.0], -0.17, [zm - magnet_depth, zm - magnet_depth, zp + 0.08, zp + 0.08]), hs.F_DARK, 3.5)
    # what is left of the wall in front of the opening
    outer_wall(ax, ca, cb, T_SIL + 180, T_CUT[1], 4)
    outer_wall(ax, ca, cb, T_CUT[0], T_SIL, 4)
    # uncut rings at both ends
    for x0, x1 in ((xa, ca), (cb, xb)):
        outer_wall(ax, x0, x1, T_SIL + 180, T_SIL + 360, 4.2)
    fill(ax, ring(xa, R, 0, 360), hs.TUBE3[1], 4.4)
    fill(ax, pj(xa, [-0.15, 0.15, 0.15, -0.15], [R - 0.085, R - 0.085, R - 0.005, R - 0.005]), hs.F_DARK, 4.45)
    # outlines in ink, cut edges of the wall in the colour of the shell
    for t in (T_SIL, T_SIL + 180):
        stroke(ax, np.array([ring(x, R, t, t, n=1)[0] for x in (xa, xb)]), 4.6)
    stroke(ax, ring(xb, R, T_SIL + 180, T_SIL + 360), 4.6)
    stroke(ax, ring(xa, R, 0, 360), 4.8, hs.CSH, LW_WALL)
    lo, up = T_CUT[1], T_CUT[0] + 360
    edge = np.r_[ring(ca, R, lo, up), ring(cb, R, up, lo), ring(ca, R, lo, lo, n=1)]
    stroke(ax, edge, 4.8, hs.CSH, LW_WALL)
    return yg


def air3d(pg, S, X0, Y0, x_cut=(-4.8, 23.6), x_max=None, seed=7):
    """Residual air as dots in the opening of the wall, on the page axes pg (mm; S mm per metre, nose tip and tube axis at
    X0, Y0); x_max: right end of the drawing (mm). Call it after the texts and leaders."""
    ca, cb = x_cut
    mm = lambda P: P * S + [X0, Y0]
    lo, up = T_CUT[1], T_CUT[0] + 360
    region = mm(np.r_[ring(ca, R, lo, up), ring(cb, R, up, lo)])
    if x_max is not None:
        region[:, 0] = np.minimum(region[:, 0], x_max)
    t = np.linspace(0, 2 * np.pi, 121)
    pod = hull(np.concatenate([pj(xi, hs.rpod(xi) * np.sin(t), E0 + hs.rpod(xi) * np.cos(t)) for xi in hs.pod_outline(80)[0]]))
    rail = pj([ca, cb + 1.0, cb + 1.0, ca], -0.15, [R - 0.085, R - 0.085, R, R])
    magnet = pj([4.0, 16.0, 16.0, 4.0], -0.17, [E0 + RP - 0.1, E0 + RP - 0.1, E0 + RP + 0.08, E0 + RP + 0.08])
    return airdots.scatter(pg, region, [mm(pod), mm(rail), mm(magnet)], seed=seed)


# ----------------------------------------------------------------------------- panel (b)
def halfmodel(ax, x0, s, y0, x_main=(-2.3, 22.3), stub_in=(4.3, 10.0), stub_shock=(12.4, 21.6), x_shock_mm=17.0,
              stub_out=(149.6, 155.0), x_half=159.0):
    """Symmetry plane of the 3D simulations, in mm on the page: nose tip at x0, scale s mm/m, tube axis at y0. The x axis
    is broken three times. Right: the modelled half of the cross-section on the same scale."""
    px = lambda x: x0 + s * np.asarray(x, float)
    h = s * R
    main = tuple(px(x_main))
    ax.add_patch(Rectangle((px(BOX[0]), y0 - h), s * (BOX[1] - BOX[0]), 2 * h, fc=hs.F_CONTEXT, ec="none", zorder=1))
    for x in BOX:
        ax.plot([px(x)] * 2, [y0 - h, y0 + h], color=hs.RULE, lw=hs.LW_RULE, zorder=2)
    for a, b in (stub_in, stub_shock, main, stub_out):
        for sg in (-1, 1):
            ax.plot([a, b], [y0 + sg * h] * 2, color=hs.INK, lw=hs.FRAME["plot"][0], zorder=4, solid_capstyle="butt")
    for x in (stub_in[1], stub_shock[0], stub_shock[1], main[0], main[1], stub_out[0]):       # break marks
        ax.plot([x - 0.5, x + 0.5], [y0 - h - 1.0, y0 + h + 1.0], color=hs.INK, lw=hs.LW_RULE, zorder=5)
    for x in (stub_in[0], stub_out[1]):
        ax.plot([x, x], [y0 - h, y0 + h], color=hs.INK, lw=hs.LW_LEAD, zorder=6, solid_capstyle="projecting")
    ax.plot([x_shock_mm] * 2, [y0 - h, y0 + h], color=hs.INK, lw=hs.LW_FAM, ls=hs.DASH, zorder=5)
    x, r = hs.pod_outline()
    hs.body(ax, np.r_[np.c_[px(x), y0 + s * (E0 + r)], np.c_[px(x), y0 + s * (E0 - r)][::-1]])
    # ticks of the broken axis: weights of the plot frame, minor ticks every metre on the unbroken part
    _, tl, tw, ml, mw = hs.FRAME["plot"]
    yt = y0 - h
    ticks = [(stub_in[0], X_IN), (x_shock_mm, X_SHOCK)] + [(float(px(v)), v) for v in (0, 5, 10, 15, 20)] + [(stub_out[1], X_OUT)]
    for X, v in ticks:
        ax.plot([X, X], [yt, yt - tl / 72 * 25.4], color=hs.INK, lw=tw, zorder=5, solid_capstyle="butt")
        ax.text(X, yt - 2.1, hs.mtext(v, "{:.0f}"), ha="center", va="top", fontsize=hs.FS)
    for v in range(-1, 22):
        if v % 5:
            ax.plot([px(v)] * 2, [yt, yt - ml / 72 * 25.4], color=hs.INK, lw=mw, zorder=5, solid_capstyle="butt")
    # modelled half of the cross-section
    t = np.linspace(0, np.pi, 91)
    H = np.c_[x_half + h * np.sin(t), y0 + h * np.cos(t)]
    ax.plot(H[:, 0], H[:, 1], color=hs.INK, lw=hs.FRAME["plot"][0], zorder=4)
    hs.body(ax, np.c_[x_half + s * RP * np.sin(t), y0 + s * (E0 + RP * np.cos(t))])
    ax.plot([x_half] * 2, [y0 - h - 1.0, y0 + h + 1.0], color=hs.INK, lw=hs.LW_BODY, ls=hs.DASH, zorder=5)
    return px, h


# ----------------------------------------------------------------------------- figure
def note2(ax, x, y, head, sub=None, ha="left"):
    """Name of a part in 10 pt with its measure in 8 pt on a second line; y is the baseline of the name."""
    ax.text(x, y, head, fontsize=hs.FS, ha=ha, va="baseline")
    if sub:
        ax.text(x, y - 3.4, sub, fontsize=hs.FS_N, color=hs.TXT2, ha=ha, va="baseline")


def leader(ax, x, y0, y1):
    """Vertical leader from the label at y0 to a dot on the object at y1."""
    ax.plot([x, x], [y0, y1], color=hs.RULE, lw=hs.LW_RULE, zorder=hs.Z["text"])
    ax.plot(x, y1, marker="o", ms=1.8, mfc=hs.INK, mec="none", ls="none", zorder=hs.Z["text"])


def make_fig1():
    hs.setup()
    W, H, S, X0 = 166.0, 80.0, 5.0, 35.5                       # mm, mm, mm per metre, nose tip on the page
    fig = hs.figure(H, W)
    ya, yb = 56.5, 12.0                                        # tube axis of (a) and of (b) on the page
    axa = hs.axes(fig, 0, 0, W, H, kind="blank")               # metres, equal scale
    axa.set_xlim(-X0 / S, (W - X0) / S); axa.set_ylim(-ya / S, (H - ya) / S)
    ax = hs.axes(fig, 0, 0, W, H, kind="blank")                # millimetres of the page
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    yg = ya + S * view3d(axa, pod_tones=POD_TONES, magnet_depth=0.10)
    mm = lambda x, y, z: pj(x, y, z) * S + [X0, ya]            # metres -> page

    beta = (RP / R) ** 2
    span = PIERS[1] - PIERS[0]
    # ---- (a)
    hs.letter(ax, 2, H - 4.2, "a", "Physical system", transform=ax.transData)
    yl = H - 10.5
    for x, y, z, head, sub in ((-3.4, 0.0, 0.35, "Residual air", "10 Pa to 1 atm"),
                               (1.6, -0.15, R - 0.045, "Rail", None),
                               (8.0, -0.17, E0 + RP - 0.02, "Electromagnet", rf"gap $\Delta$ = {GAP * 1e3:.0f} mm")):
        X, Y = mm(x, y, z)
        note2(ax, X - 0.4, yl, head, sub)
        leader(ax, X, yl - (4.6 if sub else 1.2), Y)
    X = mm(24.6, 0, 0)[0]
    note2(ax, X + 4.5, yl, r"Atmosphere $p_{\mathrm{atm}}$", None, ha="right")
    top = ya + S * R * np.hypot(1, B_OBL)
    for d in (-2.2, 0.0, 2.2):
        hs.arrow(ax, (X + d, top + 4.6), (X + d, top + 0.4))
    P = mm(4.6, -RP, E0 - 0.12)
    hs.arrow(ax, P, P - [9.0, 0])
    ax.text(P[0] + 0.8, P[1], "$V$", fontsize=hs.FS, va="center", ha="left")
    P = mm(10.6, -RP, E0 - 0.12)
    ax.text(P[0], P[1], rf"Pod, {LP:.0f} m long, $\beta$ = {beta:.1f}", fontsize=hs.FS, va="center", ha="center")
    X, Y = mm(8.0, R * np.sin(np.radians(T_CUT[1])), R * np.cos(np.radians(T_CUT[1])))
    note2(ax, X - 0.4, ya - S * R - 6.0, "Thin-walled steel tube", rf"$R$ = {R:.3f} m, $h$ = {H_WALL * 1e3:.2f} mm")
    leader(ax, X, ya - S * R - 2.8, Y)
    xs = [mm(p, -0.55, 0)[0] for p in PIERS]
    hs.dim(ax, (xs[0], yg - 2.2), (xs[1], yg - 2.2), "", dy=0)
    ax.text(np.mean(xs), yg - 6.0, f"Supports, span {span:.0f} m", fontsize=hs.FS, ha="center", va="baseline")
    ax.plot([5, 5 + 5 * S], [yg + 3.0] * 2, color=hs.INK, lw=hs.LW_MODEL)
    ax.text(5 + 2.5 * S, yg + 3.8, "5 m", fontsize=hs.FS_N, ha="center", va="bottom")
    air3d(ax, S, X0, ya)
    # ---- (b)
    px, h = halfmodel(ax, X0, S, yb)
    hs.letter(ax, 2, yb + h + 7.6, "b", "Half model of 3D simulations", transform=ax.transData)
    y1 = yb + h + 2.2
    ax.text(3.9, y1, "Inflow", fontsize=hs.FS, va="baseline")
    ax.text(16.6, y1, "Initial shock", fontsize=hs.FS, va="baseline")
    ax.text(px(np.mean(BOX)), y1, rf"Refined box ${BOX[0]:.1f}\leq x\leq {BOX[1]:.1f}$ m, cells $h_0/2$",
            fontsize=hs.FS, ha="center", va="baseline")
    ax.text(155.5, y1, "Outflow", fontsize=hs.FS, ha="right", va="baseline")
    ax.text(162.0, y1, "$y$ \u2265 0", fontsize=hs.FS_N, color=hs.TXT2, ha="center", va="baseline")
    ax.text(165.6, y1 + 3.5, "Modelled half", fontsize=hs.FS_N, color=hs.TXT2, ha="right", va="baseline")
    ax.text(px(10.0), yb + S * E0, "Pod and tube: rigid slip walls", fontsize=hs.FS, ha="center", va="center")
    hs.arrow(ax, (px(-1.3), yb - 1.2), (px(-0.12), yb - 1.2))
    ax.text(px(-0.78), yb - 0.4, "$V$", fontsize=hs.FS, ha="center", va="bottom")
    ax.text(px(22.0), yb - h - 2.1, "$x$ (m)", fontsize=hs.FS, ha="center", va="top")
    print(f"Fig. 1: R = {R:.4f} m, h = {H_WALL * 1e3:.2f} mm, beta = {beta:.3f}, gap = {GAP * 1e3:.0f} mm, span = {span:.0f} m, "
          f"box {BOX}, domain {X_IN:.0f} to {X_OUT:.0f} m, shock at {X_SHOCK:.0f} m; scale {S} mm per m")
    return hs.save(fig, "fig1_3d_system", strict=True)


# =====================================================================================================
# Old shaded renderer, unchanged, kept only while make_graphical_abstract.py calls Cam, panel_a and rim.
# Delete from here to the entry point once the graphical abstract uses view3d().
# =====================================================================================================
from matplotlib.collections import PolyCollection                          # noqa: E402
from matplotlib.colors import to_rgb                                       # noqa: E402

TV = 0.06


def pod_x(n_end=40, n_mid=60):
    t = np.linspace(0, np.pi / 2, n_end)
    xn = LN * (1 - np.cos(t))            # dense at the tip
    xt = LP - LT + LT * np.sin(t)
    return np.unique(np.r_[xn, np.linspace(LN, LP - LT, n_mid), xt])


class Cam:
    """Pinhole camera looking at `centre` from the direction (azim, elev), `dist` metres away.
    Screen coordinates are scaled so that objects at the centre's distance keep their size in metres."""
    def __init__(self, azim, elev, centre=(0, 0, 0), dist=1e6):
        a, e = np.radians(azim), np.radians(elev)
        self.d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # towards the eye
        self.r = np.array([-np.sin(a), np.cos(a), 0.0])                                 # screen right
        self.u = np.cross(self.d, self.r)                                               # screen up
        self.c = np.asarray(centre, float); self.dist = float(dist)
        self.E = self.c + self.dist * self.d

    def zc(self, P):
        return (self.E - np.asarray(P, float)) @ self.d                                # distance along the view axis

    def xy(self, P):
        P = np.asarray(P, float); v = P - self.E; s = self.dist / self.zc(P)
        return np.stack([(v @ self.r) * s, (v @ self.u) * s], -1)

    def view(self, P):
        v = self.E - np.asarray(P, float)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Scene:
    def __init__(self, cam, light=(-0.35, -0.55, 0.76), amb=0.45):
        self.cam = cam
        self.L = np.asarray(light, float) / np.linalg.norm(light)
        self.amb = amb
        self.Q, self.C, self.A, self.layer = [], [], [], []

    def add(self, quads, color, normals=None, cull=True, two_sided=False, alpha=1.0, layer=0, shade=True):
        Q = np.asarray(quads, float).reshape(-1, 4, 3)
        if len(Q) == 0:
            return
        if normals is None:
            n = np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1])
        else:
            n = np.broadcast_to(np.asarray(normals, float), Q[:, 0].shape).copy()
        nn = np.linalg.norm(n, axis=1, keepdims=True); nn[nn == 0] = 1; n = n / nn
        vv = self.cam.view(Q.mean(1))
        nd = (n * vv).sum(1)
        if two_sided:
            n = np.where(nd[:, None] < 0, -n, n); nd = np.abs(nd)
        keep = (nd > 1e-6) | (not cull)
        Q, n, vv = Q[keep], n[keep], vv[keep]
        base = np.broadcast_to(np.asarray(to_rgb(color) if isinstance(color, str) else color, float),
                               (len(Q), 3))
        if shade:
            diff = np.clip(n @ self.L, 0, 1)
            h = self.L[None] + vv; h /= np.linalg.norm(h, axis=1, keepdims=True)
            spec = 0.16 * np.clip((n * h).sum(1), 0, 1) ** 40
            rgb = np.clip(base * (self.amb + (1 - self.amb) * diff)[:, None] + spec[:, None], 0, 1)
        else:
            rgb = np.array(base)
        self.Q.append(Q); self.C.append(rgb)
        self.A.append(np.full(len(Q), alpha)); self.layer.append(np.full(len(Q), layer))

    def draw(self, ax, rasterized=True):
        Q = np.concatenate(self.Q); C = np.concatenate(self.C); A = np.concatenate(self.A)
        Lr = np.concatenate(self.layer)
        depth = -self.cam.zc(Q.mean(1))
        P2 = self.cam.xy(Q)
        for lay in np.unique(Lr):
            m = np.where(Lr == lay)[0]
            m = m[np.argsort(depth[m], kind="stable")]
            opaque = A[m] >= 0.999
            fc = np.c_[C[m], A[m]]
            ec = np.where(opaque[:, None], fc, 0.0)
            pc = PolyCollection(P2[m], facecolors=fc, edgecolors=ec, linewidths=np.where(opaque, 0.35, 0.0),
                                antialiased=True)
            pc.set_rasterized(rasterized)
            pc.set_zorder(1 + lay)
            ax.add_collection(pc)
        return P2


# ----------------------------------------------------------------------------- geometry
def cyl(x0, x1, r, th0, th1, nx, nth, inward=False):
    """Quads of a cylinder r = const about the tube axis; theta from the top towards +y."""
    xs = np.linspace(x0, x1, nx + 1); ts = np.radians(np.linspace(th0, th1, nth + 1))
    X, T = np.meshgrid(xs, ts, indexing="ij")
    P = np.stack([X, r * np.sin(T), r * np.cos(T)], -1)
    Q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)
    c = Q.mean(1); out = np.c_[np.zeros(len(c)), c[:, 1], c[:, 2]]
    n = np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1])
    s = np.sign((n * out).sum(1)); s[s == 0] = 1
    n = n * s[:, None] * (-1 if inward else 1)
    return Q, n


def annulus_x(xc, r0, r1, th0, th1, nth, nr=1, sign=1):
    ts = np.radians(np.linspace(th0, th1, nth + 1)); rs = np.linspace(r0, r1, nr + 1)
    Rr, T = np.meshgrid(rs, ts, indexing="ij")
    P = np.stack([np.full_like(Rr, xc), Rr * np.sin(T), Rr * np.cos(T)], -1)
    Q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)
    return Q, np.array([sign, 0.0, 0.0])


def cut_strip(x0, x1, th, r0, r1, nx, sign):
    """Longitudinal cut face of the wall at angle th (plane through the axis)."""
    t = np.radians(th); xs = np.linspace(x0, x1, nx + 1)
    a = np.array([0, np.sin(t), np.cos(t)])
    Q = np.array([[[xs[i], *(r0 * a[1:])], [xs[i + 1], *(r0 * a[1:])], [xs[i + 1], *(r1 * a[1:])],
                   [xs[i], *(r1 * a[1:])]] for i in range(nx)])
    n = sign * np.array([0.0, np.cos(t), -np.sin(t)])
    return Q, n


def box(x0, x1, y0, y1, z0, z1, n=(1, 1, 1)):
    out = []
    xs, ys, zs = np.linspace(x0, x1, n[0] + 1), np.linspace(y0, y1, n[1] + 1), np.linspace(z0, z1, n[2] + 1)
    def face(fix, val, a1, a2, normal):
        A1, A2 = np.meshgrid(a1, a2, indexing="ij")
        for i in range(len(a1) - 1):
            for j in range(len(a2) - 1):
                pts = []
                for (p, q) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                    v = [0, 0, 0]; v[fix] = val
                    o = [k for k in range(3) if k != fix]
                    v[o[0]], v[o[1]] = A1[p, q], A2[p, q]
                    pts.append(v)
                out.append((pts, normal))
    face(0, x0, ys, zs, (-1, 0, 0)); face(0, x1, ys, zs, (1, 0, 0))
    face(1, y0, xs, zs, (0, -1, 0)); face(1, y1, xs, zs, (0, 1, 0))
    face(2, z0, xs, ys, (0, 0, -1)); face(2, z1, xs, ys, (0, 0, 1))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out], float)


def pod(phi0, phi1, nphi, xs=None):
    xs = pod_x() if xs is None else xs
    ph = np.radians(np.linspace(phi0, phi1, nphi + 1)); r = hs.rpod(xs)
    X, F = np.meshgrid(xs, ph, indexing="ij"); Rr = np.repeat(r[:, None], len(ph), 1)
    P = np.stack([X, Rr * np.sin(F), E0 + Rr * np.cos(F)], -1)
    Q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)
    c = Q.mean(1); xc = np.clip(c[:, 0], LN, LP - LT)
    out = c - np.c_[xc, np.zeros(len(c)), np.full(len(c), E0)]
    n = np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1])
    s = np.sign((n * out).sum(1)); s[s == 0] = 1
    return Q, n * s[:, None]


def disc_x(xc, r1, th0, th1, nth, nr):
    ts = np.radians(np.linspace(th0, th1, nth + 1)); rs = np.linspace(0, r1, nr + 1)
    Rr, T = np.meshgrid(rs, ts, indexing="ij")
    P = np.stack([np.full_like(Rr, xc), Rr * np.sin(T), Rr * np.cos(T)], -1)
    return np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)


def billboards(cam, centres, s):
    a, b = 0.5 * s * cam.r, 0.5 * s * cam.u
    C = np.asarray(centres)[:, None, :]
    return C + np.array([-a - b, a - b, a + b, -a + b])[None]


C_POD, C_MAG = "#cfe0f1", "#c0392b"
C_OUT, C_IN, C_CUT, C_RAIL = "#aeb6bf", "#dde2e8", "#6f7882", "#3b4047"
C_PIER, C_GROUND, C_DOT = "#c9c4b8", "#eeeeee", "#6d6d6d"


def panel_a(ax, cam, X0=-9.0, X1=27.0, XC0=-6.0, XC1=24.0, piers=(2.0, 18.0), xs_=-4.5, annot=True,
            dot=0.045, ndot=(260, 110), ground=True):
    S = Scene(cam)
    TH_A, TH_B = 3.0, 230.0                            # wall kept from 3 deg over the far side round to 230 deg
    Ri, Ro = R, R + TV
    nxe, nth = 2, 4
    for xa, xb in ((X0, XC0), (XC1, X1)):              # full rings at both ends
        nx = int((xb - xa) / 0.5)
        for rr, inw, col in ((Ro, False, C_OUT), (Ri, True, C_IN)):
            Q, n = cyl(xa, xb, rr, 0, 360, nx, 120, inward=inw); S.add(Q, col, n)
    nx = int((XC1 - XC0) / 0.5)
    for rr, inw, col in ((Ro, False, C_OUT), (Ri, True, C_IN)):
        Q, n = cyl(XC0, XC1, rr, TH_A, TH_B, nx, 79, inward=inw); S.add(Q, col, n)
    for th, sg in ((TH_A, -1), (TH_B, 1)):
        Q, n = cut_strip(XC0, XC1, th, Ri, Ro, nx, sg); S.add(Q, C_CUT, n)
    for xc, sg in ((XC0, 1), (XC1, -1)):               # wall section where the cut begins and ends
        Q, n = annulus_x(xc, Ri, Ro, TH_B, 360 + TH_A, 40, sign=sg); S.add(Q, C_CUT, n)
    for xc, sg in ((X0, -1), (X1, 1)):
        Q, n = annulus_x(xc, Ri, Ro, 0, 360, 120, sign=sg); S.add(Q, C_CUT, n)
    Q, n = pod(0, 360, 72); S.add(Q, C_POD, n)
    zt = E0 + RP
    Q, n = box(4.0, 16.0, -0.17, 0.17, zt - 0.02, zt + 0.06, n=(48, 1, 1)); S.add(Q, C_MAG, n, layer=1)
    Q, n = box(XC0 + 0.4, XC1 - 0.05, -0.15, 0.15, Ri - 0.09, Ri - 0.005, n=(int((XC1 - XC0) / 0.25), 1, 1))
    S.add(Q, C_RAIL, n, layer=2)
    # supports every 16 m: saddle, column, footing
    zg = -R - TV - 2.4
    for xp in piers:
        Q, n = cyl(xp - 0.45, xp + 0.45, Ro + 0.22, 128, 232, 2, 26); S.add(Q, C_PIER, n)
        Q, n = annulus_x(xp - 0.45, Ro, Ro + 0.22, 128, 232, 26, sign=-1); S.add(Q, C_PIER, n)
        Q, n = annulus_x(xp + 0.45, Ro, Ro + 0.22, 128, 232, 26, sign=1); S.add(Q, C_PIER, n)
        for th, sg in ((128, -1), (232, 1)):
            Q, n = cut_strip(xp - 0.45, xp + 0.45, th, Ro, Ro + 0.22, 2, sg); S.add(Q, C_PIER, n)
        Q, n = box(xp - 0.35, xp + 0.35, -0.55, 0.55, zg + 0.22, -(Ro + 0.22) + 0.06, n=(1, 1, 4)); S.add(Q, C_PIER, n)
        Q, n = box(xp - 0.85, xp + 0.85, -1.0, 1.0, zg, zg + 0.22); S.add(Q, C_PIER, n)
    gx = np.linspace(X0 + 0.5, X1 + 0.5, 24); gy = np.linspace(-2.0, 2.0, 5)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    P = np.stack([GX, GY, np.full_like(GX, zg)], -1)
    if ground:
        S.add(np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2), C_GROUND, (0, 0, 1), layer=-1, shade=False)
    # precursor shock (translucent) and residual air (dots, twice as dense between the shock and the nose)
    S.add(disc_x(xs_, Ri - 0.004, 0, 360, 72, 10), "#e67e22", (1, 0, 0), cull=False, two_sided=True,
          alpha=0.28, shade=False)
    rng = np.random.default_rng(11)
    def gas(n, xa, xb):
        x = rng.uniform(xa, xb, n); th = rng.uniform(0, 2 * np.pi, n); r = np.sqrt(rng.uniform(0, 1, n)) * (Ri - 0.06)
        P = np.c_[x, r * np.sin(th), r * np.cos(th)]
        inpod = (x > -0.05) & (x < LP + 0.05) & (np.hypot(P[:, 1], P[:, 2] - E0) < hs.rpod(np.clip(x, 0, LP)) + 0.06)
        nearrail = (np.abs(P[:, 1]) < 0.25) & (P[:, 2] > Ri - 0.16)
        return P[~inpod & ~nearrail]
    G = np.r_[gas(ndot[0], XC0 + 0.1, XC1 - 0.1), gas(ndot[1], xs_, 0.0)]
    S.add(billboards(cam, G, dot), "#858585", cam.d, cull=False, shade=False)
    P2 = S.draw(ax)
    if not annot:
        return S, P2, dict(X0=X0, X1=X1, XC0=XC0, XC1=XC1, zg=zg, xs=xs_)
    xy = cam.xy
    # annotations
    arrow2d(ax, xy([-0.6, 0, E0 + 0.05]), xy([-3.9, 0, E0 + 0.05]))
    tV = xy([-2.2, 0, E0 + 0.32]); ax.text(*tV, r"$V$", fontsize=FS, ha="center", va="bottom", zorder=20)
    for th in (-25.0, 0.0, 25.0):
        t = np.radians(th); dvec = np.array([0, np.sin(t), np.cos(t)])
        p_out = np.array([X0 + 2.2, 0, 0]) + (Ro + 0.95) * dvec; p_in = np.array([X0 + 2.2, 0, 0]) + (Ro + 0.05) * dvec
        arrow2d(ax, xy(p_out), xy(p_in), lw=0.8, color="0.3")
    tp = xy([X0 + 2.2, 0, Ro + 1.05]); ax.text(tp[0], tp[1], r"outside: $p_{\rm atm}$", fontsize=FS,
                                               ha="center", va="bottom", zorder=20)
    return S, P2, dict(X0=X0, X1=X1, XC0=XC0, XC1=XC1, zg=zg, xs=xs_)


def rim(ax, cam, xc, r, th0, th1, **kw):
    t = np.radians(np.linspace(th0, th1, 181))
    q = cam.xy(np.c_[np.full_like(t, xc), r * np.sin(t), r * np.cos(t)])
    ax.plot(q[:, 0], q[:, 1], **kw)



if __name__ == "__main__":
    make_fig1()
