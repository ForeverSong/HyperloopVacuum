"""Fig. 10: where along the pod the heave stiffness arises, and why the ROM is stiffer over the tail.

Data: the functions of make_figs.py (surf_pair, rom_snap, binned, section_sensitivity); every number printed in the
figure is computed here and written to the console.
Run:  python manuscript/figure_code/figs_v2/fig10_heave_stiffness_origin.py      (output folder: HL_OUT_DIR)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import hlstyle as hs                                                                    # noqa: E402
import make_figs as mf                                                                  # noqa: E402

WALL = 0.015                                 # m; see draw(), panel (c)
XS = 18.5                                    # station of the cross-section (m)
SENS = r"$\partial(p/p_{\mathrm{tube}})/\partial z$ (m$^{-1}$)"


def regions(x, w):
    """Sum of w over the four regions of the pod and over the whole pod."""
    return np.array([w[(x >= a) & (x < b)].sum() for _, a, b in mf.REGIONS + (("whole", -1.0, 21.0),)])


def section_grid(X, vals, rp, nr=61, nth=721):
    """Values at the cell centres of the cut (half section y >= 0) on a regular grid of the gap: angle from the top
    about the pod centre, and fraction of the local gap from the pod (0) to the tube (1). Linear interpolation in
    (fraction, angle); between a wall and its nearest cell centres the nearest value along the wall is kept.
    Returns y, z (nth, nr) of the whole section, mirrored about y = 0, and the list of gridded fields."""
    from scipy.interpolate import griddata
    th = np.arctan2(X[:, 1], X[:, 2] - mf.E0)
    r = np.hypot(X[:, 1], X[:, 2] - mf.E0)
    outer = lambda t: -mf.E0 * np.cos(t) + np.sqrt(mf.R ** 2 - (mf.E0 * np.sin(t)) ** 2)
    eta = (r - rp) / (outer(th) - rp)
    T, E = np.meshgrid(np.linspace(0, np.pi, nth), np.linspace(0, 1, nr), indexing="ij")
    k = 4.0                                                    # mean radius / mean gap: isotropic distances
    P = np.r_[np.c_[th * k, eta], np.c_[-th * k, eta], np.c_[(2 * np.pi - th) * k, eta]]       # mirror images
    out = []
    for v, sg in vals:
        V = np.r_[v, sg * v, sg * v]
        G = griddata(P, V, (T * k, E), method="linear")
        N = griddata(P, V, (T * k, E), method="nearest")
        G = np.where(np.isfinite(G), G, N)
        out.append(np.r_[G, sg * G[::-1]])
    rr = rp + E * (outer(T) - rp)
    y, z = rr * np.sin(T), mf.E0 + rr * np.cos(T)
    return np.r_[y, -y[::-1]], np.r_[z, z[::-1]], out


def draw():
    m, c, rom = mf.surf_pair("medium"), mf.surf_pair("coarse"), mf.rom_snap()
    xc, dx = rom["xc"], rom["dx"]
    v1, v2, vR = regions(c["x"], c["kf"]), regions(m["x"], m["kf"]), regions(xc, rom["kx"] * dx)
    share = v2[3] / v2[4]
    print("regional K/p (nose, throat, parallel, tail, whole):")
    for n, v in (("M1", v1), ("M2", v2), ("ROM", vR)):
        print(f"  {n:4s}", np.round(v, 3).tolist())
    print(f"  tail share: M2 {share:.3f}, ROM {vR[3] / vR[4]:.3f}; tail part of the excess of the ROM "
          f"{(vR[3] - v2[3]) / (vR[4] - v2[4]):.3f}; largest regional M1-M2 difference {np.abs(v1 - v2)[:4].max():.3f}")

    fig = hs.figure(112)
    a = hs.axes(fig, 13, 60.5, 96, 40)
    b = hs.axes(fig, 126, 60.5, 38, 40, kind="rows")
    s = hs.axes(fig, 13, 3.0, 40.5, 40.5, kind="blank")
    d = hs.axes(fig, 96.5, 10.5, 66, 33)

    # (a) stiffness accumulated from the nose
    edges = np.arange(-0.25, 20.26, 0.25)
    c1, c2 = (np.cumsum(mf.binned(q["x"], q["kf"], edges)) for q in (c, m))
    mR = (xc >= -0.25) & (xc <= 20.25)
    cR = np.cumsum(rom["kx"] * dx)[mR]
    j = np.argmax(np.abs(c1 - c2))
    far = (edges[1:] < 4.4) | (edges[1:] > 5.6)
    print(f"accumulated: M2 {c2[-1]:.3f}, M1 {c1[-1]:.3f}, ROM {cR[-1]:.3f}; |M1-M2| max {abs(c1 - c2)[j]:.2f} at "
          f"x = {edges[1:][j]:.2f} m, elsewhere (x < 4.4, x > 5.6) {abs(c1 - c2)[far].max():.3f}")
    a.set_ylim(-5.7, 1)
    hs.zero_line(a)
    a.plot(edges[1:], c2, **hs.ROLE["3d"])
    a.plot(xc[mR], cR, **hs.ROLE["rom_cmp"])
    hs.dots(a, 20.25, c2[-1], hs.C3D)
    hs.dots(a, xc[mR][-1], cR[-1], hs.CROM, marker="s")
    hs.title(a, "a", "Accumulated stiffness")
    hs.pod_ruler(a)
    a.set_xlim(-0.5, 24.0)                                    # room for the two totals inside the frame
    hs.label(a, 20.25, c2[-1], hs.mtext(c2[-1]) + " m", dx=4.5)
    hs.label(a, 20.25, cR[-1], hs.mtext(cR[-1]) + " m", dx=4.5)
    hs.value(a, 16.6, -2.75, f"tail: {100 * share:.0f}% of\nthe 3D stiffness", ha="right")
    hs.label(a, 11.5, -0.55, "3D, M2", c=hs.C3D, ha="center", va="bottom")
    hs.label(a, 11.5, -1.5, "ROM", c=hs.T_ROM, ha="center", va="top")
    a.plot([XS, XS], [-5.7, -4.95], color=hs.RULE, lw=hs.LW_RULE, zorder=1)
    hs.label(a, XS, -5.18, "(c), (d)", c=hs.TXT2, fs=hs.FS_N, dx=2)
    a.set_xticks([0, 5, 10, 15, 20]); a.set_yticks(range(-5, 2))
    a.set_xlabel("Axial position on the pod $x$ (m)"); a.set_ylabel("Accumulated $K/p$ (m)")

    # (b) contributions of the regions
    h = 0.32
    b.set_ylim(3.75, -0.7); b.set_xlim(-4.2, 0.4)
    for i in range(4):
        hs.barh(b, i - 0.18, 0, v2[i], h, hs.C3D)
        hs.barh(b, i + 0.18, 0, vR[i], h, hs.CROM)
        b.plot([v1[i]] * 2, [i - 0.18 - h / 2 - 0.09, i - 0.18 + h / 2], color=hs.CMESH["M1"], lw=1.0,
               zorder=2.5)                                 # behind the bar of M2: the short parallel-section bar stays visible
    hs.zero_line(b, axis="x", baseline=True)
    for y_, v in ((3 - 0.18, v2[3]), (3 + 0.18, vR[3])):       # inside the bars, clear of the row names
        hs.label(b, v, y_, hs.mtext(v), c="white", fs=hs.FS_N, dx=3)
    hs.label(b, v1[1], 1 - 0.18 - h / 2, "tick: M1", c=hs.TXT2, fs=hs.FS_N, ha="center", va="bottom", dy=2)
    b.set_yticks(range(4), ["nose", "throat", "parallel\nsection", "tail"], fontsize=hs.FS_S, linespacing=1.0)
    b.set_xticks([-4, -3, -2, -1, 0])
    b.set_xlabel("Contribution to $K/p$ (m)")
    hs.title(b, "b", "Regions of the pod")
    b._hl_lift = a._hl_lift                                   # one header line for the row
    hs._place_title(b._hl_title[0], b, b._hl_title[1])

    # (c) cross-section
    X, sp, su = mf.section_sensitivity()
    ok = np.isfinite(sp) & np.all(np.isfinite(su), 1)
    X, sp, su = X[ok], sp[ok], su[ok]
    rp = float(mf.rpod(XS))
    # The +5 and -5 mm meshes have the pod wall 10 mm apart, so the pointwise difference has no meaning in the cut
    # cells right at the wall (scatter 0.7-1.3 1/m there against 0.1 1/m beyond): the map leaves out the centres
    # closer than WALL to the pod and continues the next value to the wall. Panel (d) uses the wall faces themselves.
    far_ = np.hypot(X[:, 1], X[:, 2] - mf.E0) - rp >= WALL
    print(f"section: {np.sum(~far_)} of {len(X)} cell centres closer than {1e3 * WALL:.0f} mm to the pod left out of the map")
    y, z, (S, Vy, Vz) = section_grid(X[far_], [(sp[far_], 1), (su[far_, 0], -1), (su[far_, 1], 1)], rp)
    print(f"section: sensitivity {sp.min():.2f} to {sp.max():.2f} 1/m (cells), {S.min():.2f} to {S.max():.2f} (grid)")
    s.set_xlim(-mf.R - 0.015, mf.R + 0.015); s.set_ylim(-mf.R - 0.015, mf.R + 0.015); s.set_aspect("equal")
    pc = s.pcolormesh(y, z, S, cmap=hs.DIV, norm=hs.asinh_norm(), shading="gouraud", rasterized=True, zorder=1)
    t = np.linspace(0, 2 * np.pi, 361)
    s.plot(mf.R * np.sin(t), mf.R * np.cos(t), color=hs.INK, lw=hs.LW_FAM, zorder=4)
    hs.body(s, np.c_[rp * np.sin(t), mf.E0 + rp * np.cos(t)], zorder=4)
    KEY, LK = 200.0, 0.24                                     # key arrow: 200 m/s per metre of heave = 0.24 m on the page
    nth = len(y) // 2
    for ang in np.arange(10, 360, 20):
        half = ang if ang <= 180 else 360 - ang
        i, sg, k = int(round(half / 180 * (nth - 1))), 1 if ang <= 180 else -1, S.shape[1] // 2
        p0 = np.array([sg * y[i, k], z[i, k]])
        u = np.array([sg * Vy[i, k], Vz[i, k]])
        if np.hypot(*u) < 0.05 * KEY:
            continue
        u = u / KEY * LK
        hs.arrow(s, p0 - u / 2, p0 + u / 2, lw=0.5)
    hs.arrow(s, (0, mf.E0 - 0.30), (0, mf.E0 + 0.12))
    hs.label(s, 0, mf.E0 + 0.17, "heave", fs=hs.FS_N, ha="center", va="bottom")
    hs.title(s, "c", "Section, $x=18.5$ m")
    th = np.arctan2(X[:, 1], X[:, 2] - mf.E0)
    ut = su[:, 0] * np.cos(th) - su[:, 1] * np.sin(th)
    side = (th > np.radians(60)) & (th < np.radians(120))
    print(f"section: circumferential velocity change at 60-120 deg {ut[side].mean():.0f} m/s per metre")
    tk = [-10, -1, -0.3, 0, 0.3, 1, 10]
    hs.colorbar(fig, pc, (57, 10.5, 2.5, 33), SENS + "\nasinh scale", ticks=tk)
    kx = hs.axes(fig, 56, 2.0, 30, 6, kind="blank")
    mm = 40.5 / (2 * (mf.R + 0.015))                          # mm per metre in the section
    kx.set_xlim(0, 30); kx.set_ylim(0, 6)
    hs.arrow(kx, (1, 3), (1 + LK * mm, 3), lw=0.5)
    hs.label(kx, 1 + LK * mm + 1, 3, f"{KEY:.0f} m/s per\nmetre of heave", fs=hs.FS_N)

    # (d) around the pod at the same station
    near = np.abs(m["x"] - XS) < 0.25
    pe = np.radians(np.arange(0, 180.1, 7.5))
    s3 = mf.binned(m["psi"], m["s"], pe, near, m["A"])
    w0 = np.abs(xc - XS) < 0.25
    sR = (rom["s"][:, w0] * dx[w0]).sum(1) / dx[w0].sum()
    top, bot = near & (m["psi"] < np.radians(22.5)), near & (m["psi"] >= np.radians(157.5))
    top3, bot3 = (np.average(m["s"][q], weights=m["A"][q]) for q in (top, bot))
    print(f"x = {XS} m: top sector {top3:.3f} (ROM {sR[0]:.3f}), bottom sector {bot3:.3f} (ROM {sR[-1]:.3f})")
    d.set_xlim(0, 180); d.set_ylim(-1.1, 0.75)
    hs.zero_line(d)
    d.plot(np.degrees(0.5 * (pe[1:] + pe[:-1])), s3, **hs.ROLE["3d"])
    d.stairs(sR, np.degrees(rom["phi_e"]), baseline=None, color=hs.CROM, lw=hs.LW_MODEL, ls=hs.DASH, zorder=4)
    d.set_xticks([0, 45, 90, 135, 180]); d.set_yticks([-1, -0.5, 0, 0.5]); hs.minor(d, "x", 3)
    d.set_xlabel("Angle from the top $\\psi$ (\u00b0)"); d.set_ylabel(SENS, labelpad=6)
    hs.title(d, "d", "Pod surface, $x=18.5$ m")
    # means over the top and bottom sectors, each at the end of its curve
    hs.value(d, 6.5, s3[0], hs.mtext(top3), c=hs.C3D, va="bottom", dy=5)
    hs.label(d, 22.5, sR[0], hs.mtext(sR[0]), c=hs.T_ROM, dx=3)
    hs.label(d, 174, s3[-1], f"+{bot3:.2f}", c=hs.C3D, ha="right", va="top", dy=-3)
    hs.label(d, 174, sR[-1], f"+{sR[-1]:.2f}", c=hs.T_ROM, ha="right", va="bottom", dy=1.5)
    hs.label(d, 72, -0.46, "3D, M2", c=hs.C3D)
    hs.label(d, 112, 0.33, "ROM, 8 sectors", c=hs.T_ROM, ha="right", dx=-2)

    # numbers behind the sentence on the last 0.7 m of the tail (not drawn)
    e = np.arange(19.0, 20.01, 0.1)
    st, sb = (mf.binned(m["x"], m["s"], e, q, m["A"]) for q in (m["psi"] < np.radians(22.5), m["psi"] >= np.radians(157.5)))
    print("bottom - top sector sensitivity, 3D M2, x = 19.05 ... 19.95:", np.round(sb - st, 2).tolist())
    w = (xc > 19.0) & (xc < 20.0)
    print("  ROM at x =", np.round(xc[w], 2).tolist(), np.round((rom["s"][-1] - rom["s"][0])[w], 2).tolist())

    return hs.save(fig, "fig10_heave_stiffness_origin", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
