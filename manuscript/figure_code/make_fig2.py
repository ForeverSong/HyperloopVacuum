"""Fig. 2 of the manuscript: (a) side view to scale, (b) cross-section to scale, (c) mechanical idealisation.

Ink drawing on grey tones; hue only on what it stands for in the data figures: wine = shell wall and its circumferential
harmonics, vermilion = sectors of the reduced-order model. One figure-wide axes in millimetres, so that every length
below is a length on the page. No results are needed; every printed number is computed from the parameters of the
simulation codes (geometry: hlstyle, as in aero_rom; R and h: equivalent tube from EI and rho A of the beam; M, Delta:
ems_coupling; N, b: defaults of shell.Tube.G_crown). Not to scale, and said so in the caption: rail and magnet,
panel (c), amplitude of the harmonics, supports, dots of the residual air (airdots).

Output: fig2_schematic.pdf/.png in HL_OUT_DIR (default manuscript/figures), 166 mm wide.
Run:    python manuscript/figure_code/make_fig2.py
"""
import inspect
import os
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

import airdots
import hlstyle as hs
from hlstyle import CROM, CSH, F_BODY, F_DARK, FS, FS_N, FS_S, INK, LW_AXIS, LW_BODY, LW_RULE, RULE, T_ROM, TXT2

sys.path.insert(0, os.path.join(hs.ROOT, "code"))
from hyperloop_tube_ems.ems_coupling import M, Dss                    # noqa: E402
from hyperloop_tube_ems.shell import Tube                             # noqa: E402

# ---- parameters
EI, RHOA, E_S, RHO_S = 25e9, 1400.0, 210e9, 7850.0                    # beam of the base paper, steel (Section 2.1)
R = np.sqrt((EI / (E_S * np.pi)) / (RHOA / (2 * np.pi * RHO_S)))      # equivalent tube, as in code/
H_WALL = RHOA / (2 * np.pi * RHO_S) / R
RP, E0 = hs.RP, hs.E0
TOP, BOT, BETA = R - E0 - RP, R + E0 - RP, (RP / R) ** 2
_sig = inspect.signature(Tube.G_crown).parameters
N_HARM, B_RAIL = _sig["Nn"].default, _sig["b"].default
N_SEC = 8                                                             # sectors of the half cross-section
P_LO, P_HI = (hs.PLAB[p] for p in (10.0, 101325.0))                   # range of tube pressure
PT = 25.4 / 72                                                        # 1 pt in mm
EN = "\u2013"
H_FIG = 97.0


def hatch(ax, x0, x1, y, h=1.5, step=1.5):
    """Fixed line with 0.4 pt strokes below it (not in hlstyle: the ground hatch is left to the figure scripts)."""
    ax.plot([x0, x1], [y, y], color=INK, lw=LW_BODY, zorder=3)
    for x in np.arange(x0 + h, x1 + 1e-6, step):
        ax.plot([x, x - h], [y, y - h], color=INK, lw=LW_RULE, zorder=3)


def rule(ax, x, y, **kw):
    ax.plot(x, y, **{**dict(color=RULE, lw=LW_RULE, zorder=2), **kw})


def polyline(ax, x, y):
    """Signal line of the controller: 0.6 pt, arrowhead on the last segment."""
    ax.plot(x[:-1], y[:-1], color=INK, lw=LW_BODY, zorder=4, solid_joinstyle="miter")
    hs.arrow(ax, (x[-2], y[-2]), (x[-1], y[-1]))


# ---------------------------------------------------------------------------------------------- (a) side view
def side_view(ax):
    S, x0, yc = 5.9, 31.5, 81.0                                       # mm per m; x = 0; tube axis
    X = lambda x: x0 + S * np.asarray(x, float)
    xl, xr = -5.0, 22.45
    hw = S * H_WALL
    for sg in (1, -1):                                                # wall at its true thickness (0.4 pt)
        ax.plot([X(xl), X(xr)], [yc + sg * (S * R + hw / 2)] * 2, color=CSH, lw=hw / PT, zorder=4,
                solid_capstyle="butt")
    x, r = hs.pod_outline()
    ycp = yc + S * E0
    hs.body(ax, np.r_[np.c_[X(x), ycp + S * r], np.c_[X(x), ycp - S * r][::-1]])
    for xi in (hs.LN, hs.LP - hs.LT):
        rule(ax, [X(xi)] * 2, [ycp - S * RP, ycp + S * RP], zorder=4)
    xm = hs.LP / 2
    ax.add_patch(Rectangle((X(xm) - 2.6, ycp + S * RP), 5.2, 0.75, fc=F_DARK, lw=0, zorder=5))
    # support per unit length: equal spring and damper pairs, evenly spaced over the drawn length, on one ground line
    yb, n_sup = yc - S * R - hw, 7
    y1, y0, yg = yb - 0.9, yb - 7.1, yb - 8.0                         # upper and lower tie of a pair, ground
    pitch = (X(xr) - X(xl)) / n_sup
    for xs in X(xl) + pitch * (np.arange(n_sup) + 0.5):
        for a, b in ((y1, yb), (yg, y0)):
            ax.plot([xs, xs], [a, b], color=INK, lw=LW_BODY, zorder=3)
        for y in (y0, y1):
            ax.plot([xs - 1.9, xs + 1.9], [y, y], color=INK, lw=LW_BODY, zorder=3, solid_capstyle="projecting")
        hs.spring(ax, (xs - 1.9, y0), (xs - 1.9, y1))
        hs.dashpot(ax, (xs + 1.9, y0), (xs + 1.9, y1))
    ax.text(X(xl) + 0.5 * pitch + 4.2, 0.5 * (y0 + y1), r"$k_d$, $c_d$", ha="left", va="center", fontsize=FS)
    hatch(ax, X(xl), X(xr), yg, h=1.0, step=1.2)
    # ruler in the pod coordinate, tick at the ends of nose and tail, minor ticks every metre; weights of the plot frame
    lw, tl, tw, ml, mw = hs.FRAME["plot"]
    yr = yg - 3.0
    ax.plot([X(0), X(hs.LP)], [yr, yr], color=INK, lw=lw, solid_capstyle="projecting")
    for xi in range(1, 20):
        if xi != 17:
            ax.plot([X(xi)] * 2, [yr, yr - ml * PT], color=INK, lw=mw, solid_capstyle="butt")
    for xi in (0.0, hs.LN, hs.LP - hs.LT, hs.LP):
        ax.plot([X(xi)] * 2, [yr, yr - tl * PT], color=INK, lw=tw, solid_capstyle="butt")
        ax.text(X(xi), yr - 2.1, f"{xi:g}", ha="center", va="top", fontsize=FS)
    ax.text(X(xm), yr - 2.1, r"$x$ (m)", ha="center", va="top", fontsize=FS)
    # names, on the line of the header
    yl = 92.5
    kw = dict(va="baseline", fontsize=FS)
    ax.text(1.5, yl, r"$(\mathit{a})$  Side view, to scale", ha="left", **kw)
    rule(ax, [X(xm)] * 2, [ycp + S * RP + 0.75, yl - 1.3], zorder=5)
    ax.text(X(xm), yl, "lumped magnet, PD gap control", ha="center", **kw)
    ax.text(X(xr), yl, r"outside: $p_{\mathrm{atm}}$", ha="right", **kw)
    ax.text(X(-2.65), yc, "residual air\n" + rf"$p$ = {P_LO}{EN}{P_HI}", ha="center", va="center", fontsize=FS,
            linespacing=1.15)
    for s, xi in (("nose", 1.4), ("tail", 18.35)):
        ax.text(X(xi), ycp, s, ha="center", va="center", fontsize=FS_N, color=TXT2)
    ax.text(X(xm), ycp, rf"pod, $M$ = {M:g} kg", ha="center", va="center", fontsize=FS)
    hs.arrow(ax, (X(6.2), ycp), (X(3.4), ycp), lw=0.8)
    ax.text(X(6.4), ycp, r"$V$", ha="left", va="center", fontsize=FS)
    hs.arrow(ax, (X(14.6), ycp - 3.2), (X(14.6), ycp + 3.2), both=True)
    ax.text(X(14.85), ycp, r"$u(t)$", ha="left", va="center", fontsize=FS)
    # residual air
    box = lambda a, b, c, d: [(a, c), (b, c), (b, d), (a, d)]
    airdots.scatter(ax, box(X(xl), X(xr), yc - S * R, yc + S * R),
                    [np.r_[np.c_[X(x), ycp + S * r], np.c_[X(x), ycp - S * r][::-1]],
                     box(X(xm) - 2.6, X(xm) + 2.6, ycp + S * RP, ycp + S * RP + 0.75)])


# ------------------------------------------------------------------------------------------- (b) cross-section
def cross_section(ax):
    S, xc, yc = 18.0, 38.0, 24.5                                      # mm per m; tube axis
    P = lambda y, z: (xc + S * y, yc + S * z)
    hw = S * H_WALL
    ax.add_patch(Circle((xc, yc), S * R + hw / 2, fill=False, ec=CSH, lw=hw / PT, zorder=4))   # true thickness
    ax.add_patch(Circle(P(0, E0), S * RP, fc=F_BODY, ec=INK, lw=LW_BODY, zorder=3))
    ax.add_patch(Rectangle((xc - S * B_RAIL / 2, yc + S * R - 1.0), S * B_RAIL, 1.0, fc=F_DARK, lw=0, zorder=5))
    ax.add_patch(Rectangle((xc - S * B_RAIL / 2, yc + S * (E0 + RP)), S * B_RAIL, 0.9, fc=F_DARK, lw=0, zorder=5))
    # sector edges of the ROM about the pod centre
    edge = {}
    for k in range(1, N_SEC):
        ph = np.pi * k / N_SEC
        d = np.array([np.sin(ph), np.cos(ph)])
        t = -E0 * d[1] + np.sqrt(R ** 2 - E0 ** 2 * d[0] ** 2)        # ray from the pod centre to the wall
        p0, p1 = np.array([0, E0]) + RP * d, np.array([0, E0]) + t * d
        edge[k] = (p0, p1)
        ax.plot(*np.transpose([P(*p0), P(*p1)]), color=CROM, lw=LW_BODY, zorder=3)
    # symmetry plane, axes, eccentricity, radius
    rule(ax, [xc, xc], [yc - S * R - 2.0, yc + S * R + 2.0], ls=hs.DASH, zorder=3.5)
    ax.plot(*P(0, 0), "+", ms=5, mec=INK, mew=0.6, zorder=6)
    ax.plot(*P(0, E0), "o", ms=2.4, mfc=INK, mec="none", zorder=6)
    ax.text(xc + 1.3, yc + S * E0 / 2 + 0.2, r"$e_0$", ha="left", va="center", fontsize=FS)
    a = np.radians(215)
    hs.arrow(ax, (xc, yc), (xc + S * R * np.cos(a), yc + S * R * np.sin(a)), lw=LW_RULE)
    ax.text(xc - 6.7, yc - 1.9, r"$R$", ha="center", va="center", fontsize=FS)
    ax.text(xc - 6.2, yc + 8.2, "pod\n" + rf"$\beta$ = {BETA:.1f}", ha="center", va="center", fontsize=FS, linespacing=1.15)
    # gaps on extension lines left of the section
    xd = xc - S * R - 3.4
    for z0, z1, v in ((E0 + RP, R, TOP), (-R, E0 - RP, BOT)):
        for z in (z0, z1):
            rule(ax, [xd - 1.0, xc - (S * B_RAIL / 2 if z > 0 else 0.0)], [yc + S * z] * 2, zorder=3.4)
        hs.dim(ax, (xd, yc + S * z0), (xd, yc + S * z1), f"{v:.2f} m", fs=FS, dx=-3, dy=0, ha="right", va="center")
    # net external pressure
    c = np.array([xc, yc])
    for ang in (160, 180, 200):
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        hs.arrow(ax, tuple(c + (S * R + 5.2) * d), tuple(c + (S * R + 1.0) * d))
    ax.text(xc - S * R - 6.2, yc, r"$\Delta p$", ha="right", va="center", fontsize=FS)
    # names, on one column at the right; two parallel leaders that end on the edge of the dark parts
    xt, rise = xc + S * R + 2.6, 1.3
    for s, y in (("rail", yc + S * R - 0.3), ("magnet", yc + S * (E0 + RP) + 0.1)):
        rule(ax, [xc + S * B_RAIL / 2, xt - 0.8], [y, y + rise], zorder=5)
        ax.text(xt, y + rise - 0.8, s, ha="left", va="baseline", fontsize=FS)
    hs.label(ax, xt, yc + 7.6, f"{N_SEC} ROM\nsectors", c=T_ROM)
    # exchange of flow across one sector edge
    p0, p1 = edge[5]
    rm = np.hypot(*(0.5 * (p0 + p1) - np.array([0, E0])))
    ph = np.linspace(-11, 11, 30) * np.pi / 180 + np.pi * 5 / N_SEC
    arc = np.array([P(rm * np.sin(q), E0 + rm * np.cos(q)) for q in ph])
    ax.plot(arc[3:-3, 0], arc[3:-3, 1], color=CROM, lw=LW_BODY, zorder=5)
    for i, j in ((-5, -1), (4, 0)):
        hs.arrow(ax, tuple(arc[i]), tuple(arc[j]), c=CROM)
    hs.label(ax, xt, arc[15, 1], r"$v_\varphi$", c=T_ROM, fs=FS)
    q = np.radians(-48)
    pw = c + (S * R + hw) * np.array([np.cos(q), np.sin(q)])
    rule(ax, [pw[0], xt - 4.8], [pw[1], 6.6])
    ax.text(xt - 4.2, 4.6, f"$R$ = {R:.3f} m\n$h$ = {H_WALL * 1e3:.2f} mm", ha="left", va="center", fontsize=FS,
            linespacing=1.1)
    ax.text(1.5, 50.0, r"$(\mathit{b})$  Cross-section, to scale", ha="left", va="baseline", fontsize=FS)
    t = np.linspace(0, 2 * np.pi, 181)
    box = lambda z0, h: [(xc + sx * S * B_RAIL / 2, y) for sx, y in ((-1, z0), (1, z0), (1, z0 + h), (-1, z0 + h))]
    airdots.scatter(ax, np.c_[xc + S * R * np.cos(t), yc + S * R * np.sin(t)],
                    [np.c_[xc + S * RP * np.cos(t), yc + S * (E0 + RP * np.sin(t))],
                     box(yc + S * R - 1.0, 1.0), box(yc + S * (E0 + RP), 0.9)])


# ------------------------------------------------------------------------------------------- (c) idealisation
def ring(ax, x, y, n, r=3.4, amp=0.17):
    """Harmonic cos(n theta) of the radial displacement for a pull at the crown, arbitrary amplitude."""
    t = np.linspace(0, 2 * np.pi, 181)
    ax.plot(x + r * np.sin(t), y + r * np.cos(t), color=RULE, lw=LW_RULE, ls=hs.SHORT, zorder=3)
    if n == 1:
        px, py = r * np.sin(t), r * np.cos(t) - amp * r
    else:
        q = r * (1 - amp * np.cos(n * t))
        px, py = q * np.sin(t), q * np.cos(t)
    ax.plot(x + px, y + py, color=CSH, lw=1.0, zorder=4)
    return y + py.min()


def idealisation(ax):
    xc = 100.5
    # crown and rail
    t = np.radians(np.linspace(-25, 25, 60))
    rc, yt = 26.0, 45.6
    ax.plot(xc + rc * np.sin(t), yt - rc + rc * np.cos(t), color=CSH, lw=hs.LW_LEAD, zorder=4, solid_capstyle="butt")
    ax.add_patch(Rectangle((xc - 4, yt - 1.9), 8, 1.7, fc=F_DARK, lw=0, zorder=3.8))
    # magnet and vehicle
    ym = 24.6
    ax.add_patch(Rectangle((xc - 8, ym), 16, 9.5, fc=F_BODY, ec=INK, lw=LW_BODY, zorder=3))
    ax.add_patch(Rectangle((xc - 4, ym + 9.5), 8, 2.4, fc=F_DARK, lw=0, zorder=5))
    y0, y1 = ym + 11.9, yt - 1.9
    ax.text(xc, ym + 4.7, r"$M$", ha="center", va="center", fontsize=FS)
    hs.arrow(ax, (xc + 10.2, ym + 1.6), (xc + 10.2, ym + 7.9), both=True)
    ax.text(xc + 11.2, ym + 4.7, r"$u$", ha="left", va="center", fontsize=FS)
    for y in (y0, y1):
        rule(ax, [xc + 4.4, xc + 7.4], [y, y])
    yg = 0.5 * (y0 + y1)
    hs.dim(ax, (xc + 6.6, y0), (xc + 6.6, y1), rf"$\Delta$ = {Dss * 1e3:g} mm", fs=FS, dx=4, dy=0, ha="left", va="center")
    # controller: the gap, read at the dot between rail and magnet, goes in; the magnet voltage comes out
    bx, by, bw, bh = xc - 21.0, ym + 8.2, 9.0, 5.0
    ax.add_patch(Rectangle((bx, by), bw, bh, fc="white", ec=INK, lw=LW_BODY, zorder=4))
    ax.text(bx + bw / 2, by + bh / 2, "PD", ha="center", va="center", fontsize=FS, zorder=8)
    ax.plot(xc, yg, "o", ms=2.4, mfc=INK, mec="none", zorder=6)
    polyline(ax, [xc, bx + bw / 2, bx + bw / 2], [yg, yg, by + bh])
    ax.text(bx + bw / 2 + 1.2, yg + 0.6, r"$\Delta$", ha="left", va="bottom", fontsize=FS)
    hs.arrow(ax, (bx + bw, by + 1.9), (xc - 4, by + 1.9))
    ax.text(bx + bw / 2, by - 0.8, r"$K_p$, $K_d$", ha="center", va="top", fontsize=FS)
    # the air: the heaviest strokes of the figure, spring and dashpot tied to H by one bracket
    yw = 6.6
    ya = 0.5 * (yw + ym)
    for dx, f in ((-4.2, hs.spring), (4.2, hs.dashpot)):
        f(ax, (xc + dx, yw), (xc + dx, ym), lw=hs.LW_MODEL)
    hatch(ax, xc - 11, xc + 11, yw)
    ax.text(xc, yw - 2.2, "tube wall, rigid for the air", ha="center", va="top", fontsize=FS_N, color=TXT2)
    ax.text(xc - 6.4, ya, r"$K<0$", ha="right", va="center", fontsize=FS)
    ax.text(xc + 6.4, ya, r"$C_a>0$", ha="left", va="center", fontsize=FS)
    xk, hk = xc + 18.0, 5.0
    ax.plot([xk - 1.2, xk, xk, xk - 1.2], [ya + hk, ya + hk, ya - hk, ya - hk], color=INK, lw=LW_BODY, zorder=3,
            solid_joinstyle="miter")
    hs.label(ax, xk + 1.4, ya, r"air: $H(\mathrm{i}\omega)=-K-\mathrm{i}\omega C_a$", fs=FS)
    # the tube: crown tied to G by one leader; harmonics of the shell, support on n = 1 only
    xl, yG = 124.4, yt - 1.3
    q = np.arccos(1 + (yG - yt) / rc)
    rule(ax, [xc + rc * np.sin(q) + 0.4, xl - 0.8], [yG, yG], zorder=3)
    hs.label(ax, xl, yG, rf"tube: $G(s)$, sum of $n$ = 0{EN}{N_HARM}", fs=FS)
    xs, yr, dxs = 130.0, 33.4, 8.7
    for n in range(4):
        x = xs + n * dxs
        ax.text(x, yr + 4.6, f"{n}", ha="center", va="bottom", fontsize=FS_S)
        lo = ring(ax, x, yr, n)
        if n == 1:
            yt1, yb1, yf = lo - 1.0, lo - 7.4, lo - 8.4
            ax.plot([x, x], [lo, yt1], color=INK, lw=LW_BODY)
            ax.plot([x, x], [yb1, yf], color=INK, lw=LW_BODY)
            for y in (yt1, yb1):
                ax.plot([x - 1.8, x + 1.8], [y, y], color=INK, lw=LW_BODY)
            hs.spring(ax, (x - 1.8, yb1), (x - 1.8, yt1))
            hs.dashpot(ax, (x + 1.8, yb1), (x + 1.8, yt1))
            hatch(ax, x - 4, x + 4, yf, h=1.2, step=1.2)
            ax.text(x + 4.6, 0.5 * (yt1 + yb1), r"$k_d$, $c_d$" + "\n" + r"on $n=1$ only", ha="left", va="center",
                    fontsize=FS_S, linespacing=1.1)
    ax.plot(xs + 3 * dxs + 5.2 + 1.1 * np.arange(3), [yr] * 3, "o", ms=1.5, mfc=INK, mec="none", ls="none", zorder=6)
    ax.text(78.5, 50.0, r"$(\mathit{c})$  Mechanical idealisation", ha="left", va="baseline", fontsize=FS)


def main():
    hs.setup()
    fig = hs.figure(H_FIG)
    ax = hs.axes(fig, 0, 0, 166, H_FIG, kind="blank")
    ax.set_xlim(0, 166)
    ax.set_ylim(0, H_FIG)
    ax.set_aspect("equal")
    side_view(ax)
    cross_section(ax)
    idealisation(ax)
    print(f"R = {R:.4f} m (hlstyle {hs.R}), h = {H_WALL * 1e3:.2f} mm, r_p = {RP:.3f} m, beta = {BETA:.3f}, e0 = {E0} m, "
          f"gaps {TOP:.3f} / {BOT:.3f} m, M = {M:g} kg, Delta = {Dss * 1e3:g} mm, N = {N_HARM}, b = {B_RAIL} m, "
          f"sectors {N_SEC} x {180 / N_SEC:g} deg, p = {P_LO} to {P_HI}")
    hs.save(fig, "fig2_schematic", strict=True)


if __name__ == "__main__":
    main()
