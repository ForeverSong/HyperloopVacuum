"""Fig. S2: the reduced-order model (ROM) against one-dimensional gas dynamics at 300 m/s.

Top row: value and theory. Bottom row: ROM / theory - 1 in per cent, one common scale.
Data exactly as in make_figs.fig_romver: results_raw/verif_A.pkl, verif_B.pkl, hyperloop_tube_ems.gasdyn.
"""
import os
import pickle
import sys

import numpy as np
from matplotlib.ticker import FixedLocator, MultipleLocator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hlstyle as hs                                                             # noqa: E402
import make_figs as mf                                                           # noqa: E402

SHOW_UNSETTLED = True       # the run at blockage ratio 0.03 (open square); optional
B_UNSETTLED = 0.03
X_NEAR = 16.0               # m; the differences in (c) are quoted up to here and at the last cell
DLIM = 2.4                  # per cent, common scale of the three strips
YT = 8.2                    # mm, from the y axis to the baseline of its title, all six axes


def data():
    """Same reductions as make_figs.fig_romver, plus the differences from the theory."""
    import hyperloop_tube_ems.gasdyn as gd
    from hyperloop_tube_ems.aero_rom import PodTube
    pts, snap = [], None
    for fn in ("verif_A", "verif_B"):
        with open(os.path.join(mf.RAW, fn + ".pkl"), "rb") as f:
            o = pickle.load(f)
        t = o["t"]
        for bi, name in enumerate(o["names"]):
            if not name.startswith("beta"):
                snap = (o, bi)
                continue
            m_ = (t > 0.6) & (t <= 0.8)
            pinf = float(np.atleast_1d(o["p_inf"])[0] if np.ndim(o["p_inf"]) == 0 else o["p_inf"][bi])
            pf = o["p_front"][m_, bi].mean() / pinf
            xs = o["x_shock"][:, bi]
            ok = (t > 0.4) & np.isfinite(xs)
            us = -np.polyfit(t[ok], xs[ok], 1)[0] if ok.sum() > 10 and np.ptp(xs[ok]) > 5 else np.nan
            pts.append((float(name.split("=")[1]), pf, us))
    pts = np.array(sorted(pts))
    b_ch = gd.choking_blockage(300.0 / np.sqrt(1.4 * 287.05 * 293.15))
    pts = pts[pts[:, 0] > b_ch]                                                  # choked cases only
    def theory(bb):
        an = [gd.leaky_piston(b, 300.0) for b in bb]
        return np.array([[x["p21"], x["Us_rel"]] for x in an])
    bb = np.linspace(b_ch, 0.8, 300)
    # Mach number in the gap against the Fanno line
    o, bi = snap
    sn, xc = o["snaps"][-1], o["xc"]
    rho, u, w, p, A = (sn[k][bi] for k in ("rho", "u", "w", "p", "A"))
    Mx = ((np.sqrt(u ** 2 + w ** 2) / np.sqrt(1.4 * p / rho)) * A).sum(0) / A.sum(0)
    geo = PodTube(beta=0.5)
    Dh, x_end = 2 * (geo.R - geo.r_p), geo.L - geo.Lt
    def fanno(x):
        return np.array([gd.mach_subsonic_from_fanno(4 * 0.005 * (x_end - xi) / Dh) for xi in x])
    sel = (xc >= geo.Ln) & (xc <= x_end)
    xf = np.r_[np.linspace(geo.Ln, x_end - 0.3, 200), x_end - np.geomspace(0.3, 1e-3, 60)[1:]]
    return dict(beta=pts[:, 0], rom=pts[:, 1:], d=100 * (pts[:, 1:] / theory(pts[:, 0]) - 1), bb=bb, th=theory(bb),
                xf=xf, Mf=fanno(xf), x=xc[sel], M=Mx[sel], dM=100 * (Mx[sel] / fanno(xc[sel]) - 1))


def signed(v, nd=1):
    return hs.mtext(v, f"{{:+.{nd}f}}")


def draw():
    D = data()
    b, rom, d = D["beta"], D["rom"], D["d"]
    ok = b != B_UNSETTLED
    print("beta:", b.tolist())
    print("ROM p_front/p_tube, U_s (m/s):", np.round(rom, 3).tolist())
    print("difference from theory (%):", np.round(d, 2).tolist())
    near = D["x"] <= X_NEAR
    dn, de = np.abs(D["dM"][near]).max(), D["dM"][-1]
    print(f"gap: {D['x'].size} cells; first cell x = {D['x'][0]:.2f} m, M = {D['M'][0]:.4f} ({D['dM'][0]:+.2f}%); "
          f"max |difference| up to {X_NEAR:g} m {dn:.2f}%; last cell x = {D['x'][-1]:.2f} m, {de:+.2f}%")

    fig = hs.figure(64)
    cols = [hs.stack(fig, x0, 40.5, [30.4, 12.6], gap=4.0) for x0 in (13.0, 68.5, 124.0)]

    # (a), (b) blockage ratio
    for k, (top, low) in enumerate(cols[:2]):
        top.plot(D["bb"], D["th"][:, k], **{**hs.ROLE["theory"], "zorder": 7.5})
        hs.dots(top, b[ok], rom[ok, k], hs.CROM, marker="s", ms=5.0)
        hs.zero_line(low)
        low.vlines(b[ok], 0, d[ok, k], colors=hs.CROM, lw=hs.LW_MODEL, zorder=5)
        hs.dots(low, b[ok], d[ok, k], hs.CROM, marker="s")
        if SHOW_UNSETTLED and (~ok).any():
            i = np.where(~ok)[0][0]
            hs.dots(top, b[i], rom[i, k], hs.CROM, marker="s", ms=4.0, open=True, zorder=8)
            # beyond the scale of the strip: said at the marker itself, with the reason
            hs.label(top, b[i], rom[i, k], f"start-up transient,\n$\\Delta$ = {signed(d[i, k])}%", c=hs.TXT2, fs=hs.FS_N,
                     dx=16, dy=3, va="center", linespacing=1.1)
        low.set_xlim(0.0, 0.8)
        low.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 0.5, 0.7]))
        low.set_xticklabels(["0.1", "0.3", "0.5", "0.7"])
        hs.minor(top, "x", 2); hs.minor(low, "x", 2)
        low.set_xlabel(r"Blockage ratio $\beta$")
    (a, a2), (c, c2), (e, e2) = cols
    a.set_ylim(0.95, 2.6); a.yaxis.set_major_locator(MultipleLocator(0.5))
    a.set_ylabel(r"$p_{\mathrm{front}}/p_{\mathrm{tube}}$")
    c.set_ylim(30, 230); c.yaxis.set_major_locator(MultipleLocator(50))
    c.set_ylabel("Speed (m/s)")
    hs.title(a, "a", "Pressure ahead of pod")
    hs.title(c, "b", "Shock speed")
    ia, ib = np.argmin(np.abs(D["bb"] - 0.40)), np.where(b == 0.5)[0][0]
    hs.label(a, D["bb"][ia], D["th"][ia, 0], "1D theory", ha="right", va="bottom", dx=-5, dy=1)
    hs.label(a, b[ib], rom[ib, 0], "ROM", c=hs.T_ROM, va="top", dx=5, dy=-2)

    # (c) constant friction
    e.plot(D["xf"], D["Mf"], **{**hs.ROLE["theory"], "zorder": 7.5})
    every = np.arange(D["x"].size - 1, -1, -8)                                   # one cell per metre, from the exit
    hs.dots(e, D["x"][every], D["M"][every], hs.CROM, marker="s")
    hs.ref_line(e, y=1.0, text="sonic at the gap exit", side="left")
    hs.zero_line(e2)
    e2.plot(D["x"], D["dM"], color=hs.CROM, lw=hs.LW_LEAD, zorder=6)
    e2.set_xlim(2, 18); e2.xaxis.set_major_locator(FixedLocator([5, 10, 15]))
    e.set_ylim(0.58, 1.09); e.yaxis.set_major_locator(MultipleLocator(0.1))
    e.set_ylabel("Mach number"); e2.set_xlabel("Distance from the nose (m)")
    hs.title(e, "c", "Gap with wall friction")
    j = np.argmin(np.abs(D["xf"] - 12.5))
    hs.label(e, D["xf"][j], D["Mf"][j], "Fanno line", ha="right", va="bottom", dx=-3, dy=3)

    # strips: the size of the agreement
    for low in (a2, c2, e2):
        low.set_ylim(-DLIM, DLIM)
        low.yaxis.set_major_locator(FixedLocator([-2, 0, 2]))
        low.set_ylabel(r"$\Delta$ (%)")
    for col in cols:                                                             # one title baseline, YT mm from the axis
        for ax in col:
            ax.yaxis.set_label_coords(-YT / hs.rect_mm(ax)[2], 0.5)
            ax.yaxis.label.set(rotation_mode="anchor", ha="center", va="baseline")
    hs.value(a2, 0.5, 0, f"within {np.abs(d[ok, 0]).max():.1f}%", ha="center", va="top", dy=-3)
    hs.value(c2, 0.5, 0, f"{signed(d[ok, 1].max())} to {signed(d[ok, 1].min())}%", ha="center", va="bottom", dy=2)
    hs.value(e2, 2.0, 0, f"within {dn:.1f}% to {X_NEAR:g} m", va="top", dx=7, dy=-2)
    hs.label(e2, 18.0, 0, f"{signed(de)}%", fs=hs.FS_N, c=hs.TXT2, ha="right", va="bottom", dx=-6, dy=2)
    return hs.save(fig, "figB1_rom_verification", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
