"""Graphical abstract: the system (left, the 3D view of Fig. 1a) and the main result (right, Fig. 13a reduced to two curves).

Left: make_fig3d.view3d, to scale, cut off behind the front part of the pod so that rail, magnet and gap stay visible when
the image is shown small. Right: change of the stable Kp range relative to no air, rigid guideway, Kd = 20 kV s/m, against
tube pressure, from the data function of Fig. 13 (figs_v2/fig12_stability_with_air.data); no value is typed here.
Aspect 5:2, 127 x 50.8 mm, 3000 x 1200 px at 600 dpi (Elsevier: at least 1328 x 531 px, shown at 500 x 200 px).

Run:  python manuscript/figure_code/make_graphical_abstract.py        (output folder: HL_OUT_DIR, default manuscript/figures)
"""
import os
import sys

import numpy as np
from matplotlib.patches import Polygon
from matplotlib.ticker import FixedLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "figs_v2")]
import hlstyle as hs                            # noqa: E402
import make_fig3d as f3                         # noqa: E402
import fig12_stability_with_air as f13          # noqa: E402

W, H = 127.0, 50.8                              # mm
S, X0, Y0 = 3.7, 17.3, 26.0                    # view: mm per metre, nose tip and tube axis on the page (mm)
X_END = 51.8                                    # break at the right end of the view, at the tube axis (mm)


def system(fig):
    ax = hs.axes(fig, 0, 0, W, H, kind="blank")                          # metres, equal scale
    ax.set_xlim(-X0 / S, (W - X0) / S); ax.set_ylim(-Y0 / S, (H - Y0) / S)
    yg = Y0 + S * f3.view3d(ax, x_ends=(-3.9, 25.4), x_cut=(-2.4, 23.6), piers=f3.PIERS[:1])
    pg = hs.axes(fig, 0, 0, W, H, kind="blank")                          # millimetres of the page
    pg.set_xlim(0, W); pg.set_ylim(0, H)
    # the view ends at a break line: two parallel S-curves over the height of the tube, the drawing clipped at the first
    ht = S * hs.R * np.hypot(1, f3.B_OBL) + 1.2
    edge = lambda y: X_END + 0.7 * np.sin(np.pi * np.clip((np.asarray(y, float) - Y0) / ht, -1, 1))
    ye = np.linspace(0, H, 400)
    clip = Polygon(np.r_[[(0, 0)], np.c_[edge(ye), ye], [(0, H)]], closed=True, transform=pg.transData)
    for art in list(ax.patches) + list(ax.lines):
        art.set_clip_path(clip)
    yb = np.linspace(Y0 - ht, Y0 + ht, 121)
    for dx in (0.0, 1.0):
        pg.plot(edge(yb) + dx, yb, color=hs.INK, lw=hs.LW_RULE, zorder=hs.Z["text"])
    mm = lambda x, y, z: f3.pj(x, y, z) * S + [X0, Y0]
    name = lambda x, y, s: pg.text(x, y, s, fontsize=hs.FS, ha="left", va="baseline")

    y_up, y_dn = 38.0, yg + 1.2
    X, Y = mm(-1.3, 0.0, 0.25)
    name(3.0, y_up, "Residual air"); f3.leader(pg, X, y_up - 1.2, Y)
    X, Y = mm(6.8, -0.17, hs.E0 + hs.RP + 0.03)
    name(X - 12.0, y_up, "Electromagnet"); f3.leader(pg, X, y_up - 1.2, Y)
    a = np.radians(f3.T_CUT[1])
    X, Y = mm(5.2, hs.R * np.sin(a), hs.R * np.cos(a))
    name(X - 6.9, y_dn, "Steel tube"); f3.leader(pg, X, y_dn + 3.4, Y)
    P = mm(1.35, -hs.RP, hs.E0 - 0.12)
    hs.arrow(pg, P, P - [4.0, 0])
    pg.text(P[0] + 1.2, P[1], "Levitated vehicle", fontsize=hs.FS, ha="left", va="center")
    f3.air3d(pg, S, X0, Y0, x_cut=(-2.4, 23.6), x_max=X_END - 1.2)
    return pg


def result(fig, pg):
    d, _, p_qs, qs, _ = f13.data()
    p, m4, ext = d["p"], d["M4"], d["ext"]
    x0, w = 64.9, 47.6
    a = hs.axes(fig, x0, 9.8, w, 30.4)
    a.set_ylim(-70, 40)
    hs.p_axis(a, lim=(60, 1.4e5))
    a.yaxis.set_major_locator(FixedLocator([-60, -30, 0, 30]))
    hs.minor(a, "y", 3)
    a.set_xlabel("Tube pressure")
    hs.zero_line(a)
    a.plot([100, 100], [-70, -44], color=hs.TXT2, lw=hs.LW_RULE)              # short rule beside its label
    hs.label(a, 100, -62.5, "operating\npressure", c=hs.TXT2, fs=hs.FS_N, va="bottom", dx=3)
    a.plot(p_qs, qs, **{**hs.ROLE["qs"], "ls": (3.0, hs.LDASH[1])})           # offset: a full dash at 1 atm
    a.plot(p, ext, **hs.ROLE["ext"])
    a.plot(p, m4, **hs.ROLE["3d"])
    hs.dots(a, p[-1], m4[-1], hs.C3D)
    lo, hi = ext[-1], m4[-1]
    hs.key_value(a, p[-1], 0.5 * (lo + hi), f"{lo:+.0f} to\n{hi:+.0f}%", fs=12, dx=10, clip_on=False)
    hs.label(a, p[-1], qs[-1], f13.pct(qs[-1]), fs=hs.FS, dx=10, clip_on=False)
    lim = np.ceil(10 * f13.small(d)) / 10
    hs.label(a, 80, 0, f"< {lim:.1f}% up to 1 kPa", c=hs.TXT2, fs=hs.FS_N, va="bottom", dy=4)
    hs.label(a, 1.9e4, 22, "this work", c=hs.C3D, ha="right")
    hs.label(a, 2.2e4, -33, "quasi-steady\nestimate", c=hs.TXT2, ha="right")
    hs.label(a, p[-1], 0, "no air", c=hs.TXT2, fs=hs.FS_N, dx=10, clip_on=False)
    xt = x0 - 7.0
    pg.text(xt, H - 4.6, "Air widens the stable gain range", fontsize=hs.FS, va="baseline")
    pg.text(xt, H - 8.4, "Change of width, rigid guideway (%)", fontsize=hs.FS_N, color=hs.TXT2, va="baseline")
    print(f"graphical abstract: 1 atm: {lo:.2f} to {hi:.2f} %, quasi-steady {qs[-1]:.2f} %; at 100 Pa: "
          f"{np.interp(100, p, m4):.3f} %")


def main():
    hs.setup()
    fig = hs.figure(H, W)
    result(fig, system(fig))
    return hs.save(fig, "graphical_abstract", dpi=600, tif_dpi=600, strict=True)


if __name__ == "__main__":
    main()
