"""Fig. 11 (fig11_3d_dynamic_and_speed): 3D forced heave against the reduced-order model, and the effect of speed.

(a) dynamic stiffness on M4, (b) damping on four meshes and extrapolated to zero cell size, (c) static stiffness per
unit dynamic pressure against speed. All data come from the data functions of make_figs.py; every printed number is
computed here and written to the console. The ROM is the one without friction in all panels: open squares, as in
Fig. 7."""
import csv
import os
import sys

import numpy as np
from matplotlib.ticker import FixedLocator, MultipleLocator, NullFormatter

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import hlstyle as hs
import make_figs as mf

BETA, GAMMA, A_SOUND = 0.5, 1.4, np.sqrt(1.4 * 287.05 * 293.15)      # base geometry and gas of the paper


def choking_speed(beta=BETA):
    """Speed at which the gap flow becomes sonic in isentropic 1D theory: A/A* = 1 / (1 - beta) (Section 4.2)."""
    from scipy.optimize import brentq
    g = GAMMA
    area = lambda M: ((2 + (g - 1) * M ** 2) / (g + 1)) ** ((g + 1) / (2 * (g - 1))) / M
    return A_SOUND * brentq(lambda M: area(M) - 1 / (1 - beta), 1e-3, 1.0)


def f_critical():
    """Frequency of the critical vehicle mode at which the single-sine runs were made (Hz)."""
    with open(os.path.join(mf.GPU, "levels_sine.csv")) as fh:
        return float(next(csv.DictReader(fh))["f_Hz"])


def span(v, fmt="{:.0f}", sep="\u2013"):
    return hs.mtext(min(v, key=abs), fmt) + sep + hs.mtext(max(v, key=abs), fmt)


def draw():
    T, _ = mf.res3d()
    L = mf.gpu_levels()
    f, KROM, CROMt = L["f"], T["coarse"]["KROM"], T["coarse"]["CROM"]
    _, col = mf.read_csv("aero_stiffness_vs_speed.csv")
    S, m4 = mf.gpu_speeds(), L["M4"]

    H, y0, h = 70.0, 10.5, 53.0
    fig = hs.figure(H)
    a, b, c = (hs.axes(fig, x, y0, w, h) for x, w in ((13, 32), (62.5, 48), (123.5, 40.5)))

    # ---------------------------------------------------------------- (a) dynamic stiffness
    a.set_yscale("log")
    a.plot(f, -m4["K"], **{**hs.ROLE["3d"], "lw": hs.LW_MODEL})
    a.plot(f, -KROM, **{**hs.ROLE["rom_cmp"], "lw": hs.LW_FAM, "zorder": 6.5})
    hs.dots(a, f, -KROM, hs.CROM, marker="s", ms=5.0, open=True, zorder=6.8)
    hs.dots(a, f, -m4["K"], hs.C3D, ms=3.4, mew=0)
    hs.log_f_axis(a)
    a.set_ylim(2.5, 250)
    a.yaxis.set_major_locator(FixedLocator([3, 10, 30, 100]))
    a.set_yticklabels(["3", "10", "30", "100"])
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("Frequency (Hz)"); a.set_ylabel(r"$-K/p$ (m)")
    d3, dr, off = m4["K"][-1] - m4["K"][0], KROM[-1] - KROM[0], m4["K"][0] - KROM[0]
    hs.label(a, 0.055, 0.96, f"change from 2 to 40 Hz\nequal within {np.ceil(100 * abs(d3 / dr - 1)):.0f}%", c=hs.TXT2,
             fs=hs.FS_N, coords="axes", va="top")
    hs.arrow(a, (0.09, 0.60), (0.09, 0.74), c=hs.TXT2, coords="axes")
    hs.label(a, 0.14, 0.67, "destabilising", c=hs.TXT2, fs=hs.FS_N, coords="axes")
    hs.label(a, f[1], -KROM[1], "ROM", c=hs.T_ROM, ha="center", va="bottom", dy=6)
    hs.label(a, f[3], -m4["K"][3], "3D, M4", c=hs.C3D, va="top", dx=4, dy=-2)
    hs.label(a, 0.925, 0.03, f"{off:.1f} m apart at 2 Hz", c=hs.TXT2, fs=hs.FS_N, coords="axes", va="bottom", ha="right")
    hs.title(a, "a", "Dynamic stiffness")
    print(f"(a) dK/p 2-40 Hz: 3D {d3:.1f}, ROM {dr:.1f} m, ratio {d3 / dr:.3f}; at 2 Hz {m4['K'][0]:.2f} / {KROM[0]:.2f}, "
          f"offset {off:.2f} m; static M4 {m4['K0']:.3f}")

    # ---------------------------------------------------------------- (b) damping
    hs.log_f_axis(b, lim=(1.7, 75))                                        # room for the mesh names inside the frame
    b.set_ylim(-0.06, 0.22)
    b.yaxis.set_major_locator(FixedLocator([-0.05, 0, 0.05, 0.10, 0.15, 0.20]))
    b.set_yticklabels([hs.mtext(v, "{:.2f}") for v in (-0.05, 0, 0.05, 0.10, 0.15, 0.20)])
    ln = {m: b.plot(f, L[m]["C"], **hs.mesh_role(m))[0] for m in mf.MESH}
    b.plot(f, L["Cext"], **hs.ROLE["ext"])
    b.plot(f, CROMt, **hs.ROLE["rom_cmp"])
    hs.dots(b, f, L["Cext"], hs.C3D, open=True, ms=3.2, zorder=5.5)
    hs.dots(b, f, CROMt, hs.CROM, marker="s", open=True)
    hs.dots(b, f, m4["C"], hs.C3D, ms=4.0)
    cqs = -0.5 * mf.RHO_P * 300.0 * mf.S_EFF                                # as in make_figs.H_qs
    b.axhline(cqs, **hs.ROLE["qs"])
    hs.zero_line(b)
    fc = f_critical()
    b.plot([fc, fc], [0.0275, 0.080], color=hs.RULE, lw=hs.LW_RULE, zorder=hs.Z["rule"])
    hs.label(b, fc, 0.080, f"vehicle mode, {fc:.2f} Hz", c=hs.TXT2, fs=hs.FS_N, ha="center", va="bottom", dx=-8, dy=1)
    hs.halfplanes(b, "energy removed", "energy fed into the heave", pad=1.4)
    hs.end_label(b, ln["M1"], "M1", c=hs.INK, dx=4)
    hs.end_label(b, ln["M4"], "M4", dx=4)
    hs.label(b, f[0], 0.0125, "zero cell size", c=hs.C3D, dx=1)
    hs.label(b, f[-1], CROMt[-1], "ROM without friction", c=hs.T_ROM, ha="right", dx=-9)
    hs.label(b, b.get_xlim()[0], cqs, "quasi-steady estimate", c=hs.TXT2, va="bottom", dx=7, dy=0.8)
    rat, rex = m4["C"] / CROMt, L["Cext"] / CROMt
    hs.value(b, f[0], 0.131, f"M4: {span(100 * rat)}% of ROM", va="bottom", dx=1)
    b.set_xlabel("Frequency (Hz)"); b.set_ylabel(r"$C_a/p$ (m s)")
    hs.title(b, "b", "Heave damping")
    print("(b) M4/ROM", np.round(rat, 3), " extrapolated/ROM", np.round(rex, 3), " order", np.round(L["order"], 2),
          f" quasi-steady {cqs:.4f} m s, vehicle mode {fc} Hz, min C {min(L[m]['C'].min() for m in mf.MESH):.4f}")

    # ---------------------------------------------------------------- (c) static stiffness against speed
    V, KQ = col("V"), col("K_over_q_m")
    c.set_xlim(0, 360); c.set_ylim(-22, 0)
    v1 = choking_speed()
    v2 = min(float(r["V"]) for r in mf.read_csv("aero_stiffness_vs_speed.csv")[0] if r["choked"] == "True")
    hs.band(c, v1, v2)
    hs.label(c, v1, 0, "onset of\nchoking", c=hs.TXT2, fs=hs.FS_N, ha="right", va="top", dx=-2.5, dy=-5.5)
    c.plot(V, KQ, **hs.ROLE["rom_cmp"])
    c.plot(*S["M1"], **hs.ROLE["M1"])
    c.plot(*S["M2"], **hs.mesh_role("M2", lead="M2"))
    hs.dots(c, V, KQ, hs.CROM, marker="s", open=True)
    hs.dots(c, *S["M1"], hs.CMESH["M1"], ms=4.0, zorder=5)
    hs.dots(c, *S["M2"], hs.C3D, ms=4.0)
    k100 = S["M2"][1][S["M2"][0] == 100.0][0]
    ch = S["M2"][1][S["M2"][0] >= 200.0]
    rch = KQ[V >= 150.0]
    Vch, rng = S["M2"][0][S["M2"][0] >= 200.0], k100 / ch
    hs.label(c, 100.0, k100, hs.mtext(k100, "{:.1f}"), ha="right", dx=-5)
    hs.label(c, 110.0, -8.5, "3D, M2", c=hs.C3D, ha="right")
    hs.range_bar(c, -4.5, Vch.min(), Vch.max())
    hs.value(c, 165.0, 0.0, f"{rng.min():.1f}\u2013{rng.max():.1f} times\nsmaller", va="top", dy=-5.5)
    m1 = S["M1"][1][S["M1"][0] == 150.0][0]
    hs.label(c, 62.0, m1, "M1", ha="right", leader=(144.0, m1))
    hs.label(c, 250, KQ[V == 250.0][0], "ROM", c=hs.T_ROM, ha="center", va="top", dy=-4)
    hs.arrow(c, (0.93, 0.19), (0.93, 0.05), c=hs.TXT2, coords="axes")
    hs.label(c, 0.88, 0.12, "destabilising", c=hs.TXT2, fs=hs.FS_N, coords="axes", ha="right")
    c.xaxis.set_major_locator(MultipleLocator(100)); c.yaxis.set_major_locator(MultipleLocator(5))
    c.set_xlabel("Speed $V$ (m/s)"); c.set_ylabel("$K/q$ (m)")
    hs.title(c, "c", "Static stiffness")
    k0r = KQ[V == 100.0][0]
    print("(c) K/q M1", np.round(S["M1"], 2).tolist(), " M2", np.round(S["M2"], 2).tolist(), " ROM", np.round(KQ, 2).tolist())
    print(f"    onset band {v1:.1f}-{v2:.0f} m/s; reduction by choking: 3D {(k100 / ch).min():.2f}-{(k100 / ch).max():.2f}, "
          f"ROM {(k0r / rch).min():.2f}-{(k0r / rch).max():.2f}")
    return hs.save(fig, "fig11_3d_dynamic_and_speed", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()