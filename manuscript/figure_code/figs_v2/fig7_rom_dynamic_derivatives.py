"""Fig. 7: dynamic derivatives of the air force from the reduced-order model (ROM), per unit tube pressure.

(a) stiffness -K/p against frequency, with the static stiffness plus the potential-flow added mass as reference;
(b) damping C_a/p, positive at every identified frequency, against the negative quasi-steady estimate.
All data come from make_figs.py: dyn_tables() (tables/aero_dynamic_derivatives.csv, aero_static_stiffness.csv),
potential_added_mass_per_p(), and the cache coupled_rows (frequency of the vehicle mode, root of the characteristic
equation with the 3D air force on M2 at Kp = 48 kV/m, 1 atm).

Run:  python manuscript/figure_code/figs_v2/fig7_rom_dynamic_derivatives.py   (HL_OUT_DIR selects the output folder)
"""
import os
import sys

import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullFormatter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hlstyle as hs
import make_figs as mf

CASES = (("viscous full p=100", 100.0), ("viscous full p=1000", 1000.0), ("viscous full p=10000", 10000.0),
         ("viscous full p=101325", mf.PATM))
EN = "\u2013"


def quasi_steady_damping():
    """C_a/p (m s) of the galloping estimate at 300 m/s; the expression of make_figs.fig_dynrom."""
    return -0.5 / (287.05 * 293.15) * 300.0 * (2 * 4000.0 / (1.204 * 300.0))


def vehicle_mode():
    """Frequency (Hz) of the critical mode with the 3D air force on M2, 1 atm, Kp = 48 kV/m."""
    _, r3 = mf.cached("coupled_rows", mf.coupled_data)
    return next(r["f_root"] for r in r3 if round(r["Kp"] / 1e3) == 48)


def end_names(ax, x, items, x_text, pitch_pt, shift_pt=0.0):
    """Names of curves that end closer together than a line of text: spread to pitch_pt (shifted by shift_pt), tied by
    0.4 pt leaders.
    items: (y, text, colour), the limits of the axes must be final."""
    items = sorted(items, key=lambda i: i[0])
    k = np.diff(ax.get_ylim())[0] / (hs.rect_mm(ax)[3] / 25.4 * 72)              # data units per point
    y0 = np.mean([i[0] for i in items]) - 0.5 * (len(items) - 1) * pitch_pt * k + shift_pt * k
    for n, (y, s, c) in enumerate(items):
        hs.label(ax, x_text, y0 + n * pitch_pt * k, s, c=c, clip_on=False)
        ax.annotate("", xy=(x, y), xytext=(x_text, y0 + n * pitch_pt * k), annotation_clip=False, zorder=hs.Z["rule"],
                    arrowprops=dict(arrowstyle="-", lw=hs.LW_RULE, color=hs.RULE, shrinkA=1.0, shrinkB=3.0))


def draw():
    T = mf.dyn_tables()
    ma_pot = mf.potential_added_mass_per_p()
    i5 = [int(np.argmin(np.abs(T[c]["f"] - 5.0))) for c, _ in CASES]
    ma_id = [-(T[c]["K"][i] - T[c]["K0"]) / (2 * np.pi * 5.0) ** 2 for (c, _), i in zip(CASES, i5)]
    C = np.array([T[c]["C"] for c, _ in CASES])
    K = np.array([T[c]["K"] for c, _ in CASES])
    f = T[CASES[0][0]]["f"]
    lo, hi = C[:, f <= 14].min(), C[:, f <= 14].max()
    Cqs, fv, inv = quasi_steady_damping(), vehicle_mode(), T["inviscid full"]
    print(f"added mass (1e-3 kg/Pa): potential {ma_pot * 1e3:.3f}, identified at 5 Hz {min(ma_id) * 1e3:.3f}-"
          f"{max(ma_id) * 1e3:.3f}")
    print(f"C_a/p 2-14 Hz {lo:.4f}-{hi:.4f}; at 40 Hz {C[:, -1].round(4)}; quasi-steady {Cqs:.5f}; no friction, 2-14 Hz "
          f"{inv['C'][inv['f'] <= 14].min():.4f}-{inv['C'][inv['f'] <= 14].max():.4f}; vehicle mode {fv:.3f} Hz")
    for nm, X in (("K", K), ("C", C)):
        print(f"{nm}: largest deviation from the mean of four pressures {100 * np.abs(X / X.mean(0) - 1).max():.1f}%, "
              f"pairwise spread {(100 * (np.abs(X).max(0) / np.abs(X).min(0) - 1)).round(1)}%")

    fig = hs.figure(66)
    a = hs.axes(fig, 13, 10.5, 46.5, 49)
    b = hs.axes(fig, 76, 10.5, 88, 49)
    for ax in (a, b):
        hs.log_f_axis(ax, lim=(1.7, 47) if ax is a else (1.7, 75))      # (b): room for the names of the four curves
        ax.set_xlabel("Frequency (Hz)")

    # (a) stiffness
    a.set_yscale("log"); a.set_ylim(2.5, 250)
    a.yaxis.set_major_locator(FixedLocator([3, 10, 30, 100]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_ylabel("$-K/p$ (m)")
    ff = np.geomspace(1.7, 40, 200)
    a.plot(ff, -(T[CASES[0][0]]["K0"] - ma_pot * (2 * np.pi * ff) ** 2), **hs.ROLE["theory"])
    for (c, p) in CASES:
        a.plot(T[c]["f"], -T[c]["K"], **hs.ROLE[p])
    d1 = T[CASES[-1][0]]
    hs.dots(a, d1["f"], -d1["K"], hs.PSEQ[mf.PATM], marker="s")
    hs.label(a, 24.5, 52, "100 Pa to\n1 atm", c=hs.T_ROM, ha="right", dx=-3, dy=5)
    hs.label(a, 47, 9.5, "potential-flow\nadded mass\n" + rf"${ma_pot * 1e3:.2f}\times10^{{-3}}$ kg/Pa", ha="right", va="top",
             dx=-6.5, linespacing=1.2)
    hs.label(a, 31, 9.5, "", leader=(31, -(T[CASES[0][0]]["K0"] - ma_pot * (2 * np.pi * 31) ** 2)))
    hs.value(a, 1.7, 250, "added mass at 5 Hz\n" + rf"${min(ma_id) * 1e3:.2f}$" + EN
             + rf"${max(ma_id) * 1e3:.2f}\times10^{{-3}}$ kg/Pa", va="top", dx=6.5, dy=-5.5, linespacing=1.3)
    hs.title(a, "a", "Stiffness")

    # (b) damping
    b.set_ylim(-0.06, 0.235)
    b.yaxis.set_major_locator(MultipleLocator(0.05))
    b.set_ylabel("$C_a/p$ (m s)")
    hs.zero_line(b)
    hs.halfplanes(b, "energy removed", "energy fed into the heave")
    b.axhline(Cqs, **hs.ROLE["qs"])
    hs.label(b, 1.7, Cqs, "quasi-steady estimate", c=hs.TXT2, va="bottom", dx=7, dy=2)
    b.plot([fv, fv], [0.036, 0.067], color=hs.RULE, lw=hs.LW_RULE, zorder=hs.Z["rule"])        # short rule, as in Fig. 11b
    hs.label(b, fv, 0.036, f"vehicle mode, {fv:.2f} Hz", c=hs.TXT2, fs=hs.FS_N, ha="center", va="top", dx=14, dy=-1)
    b.plot(inv["f"], inv["C"], **{**hs.ROLE["rom_cmp"], "lw": hs.LW_FAM})
    # open square of the friction-free ROM (as in Fig. 11) at 2 Hz only: from 3 Hz on it would lie behind the 1 atm squares
    hs.dots(b, inv["f"][0], inv["C"][0], hs.CROM, marker="s", open=True, zorder=4.5)
    for (c, p) in CASES:
        b.plot(T[c]["f"], T[c]["C"], **{**hs.ROLE[p], "zorder": 5})
    hs.dots(b, d1["f"], d1["C"], hs.PSEQ[mf.PATM], marker="s")
    hs.label(b, 2.0, 0.026, "without friction", c=hs.T_ROM, dx=8, leader=(2.0, inv["C"][0]))
    hs.range_bar(b, 0.076, 2.0, 14.0)
    hs.value(b, 2.0, 0.076, f"{lo:.3f}{EN}{hi:.3f} m s\nfrom 2 to 14 Hz", va="bottom", dy=3.5)
    end_names(b, 40.0, [(T[c]["C"][-1], hs.PLAB[p], hs.INK) for c, p in CASES], 46.0, 10.0, shift_pt=-5.0)
    hs.title(b, "b", "Damping")
    return hs.save(fig, "fig7_rom_dynamic_derivatives", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
