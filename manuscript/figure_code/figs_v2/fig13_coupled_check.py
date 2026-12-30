"""Fig. 14 (fig13_coupled_check): two-way coupled simulations against the characteristic equation.

(a) Heave after the kick at Kp = 48 kV/m, 3D flow on M2: the coupled run and the vehicle without air, each inside the
    envelope exp(sigma t) drawn with the ROOT of chi(s); only the amplitude at the first peak is taken from the trace.
(b) Growth rate against Kp: lines = roots of chi(s), symbols = all thirteen coupled runs (ROM, M1, M2).

Data: make_figs.coupled_data (cache coupled_rows) for the traces and the ROM runs; <level>/coupled_analysis.npz for the
3D runs; the root lines come from the functions that coupled_data calls (compare_coupled.pk, continued, level_H;
coupled_check.identified_H, roots), evaluated on a grid of gains. No simulation, a few seconds.
"""
import os
import sys

import numpy as np
from matplotlib.ticker import MultipleLocator
from scipy.optimize import brentq

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import hlstyle as hs                    # noqa: E402
import make_figs as mf                  # noqa: E402

KP_A = 48e3                             # gain of panel (a)
KP_LIM = (28.0, 62.0)                   # kV/m
T_MAX = 1.65                            # s after the kick: end of the valid 3D record
LEVELS = dict(M1="coarse", M2="medium")


def root_functions():
    """sigma(Kp) of the oscillatory root of chi(s) for each air model and without air."""
    sys.path.insert(0, os.path.join(mf.ROOT, "code", "gpu"))
    import compare_coupled as cpl
    import coupled_check as cck

    def with_air(K0, om, H):
        return lambda kp: cpl.continued(kp, K0, om, H, cpl.pk(kp, K0, om, H)[0]).real

    def no_air(kp):
        r = cck.roots(kp, cpl.KD, None)
        return float(r[r.imag > 1.0][0].real)

    out = {"no air": no_air, "ROM": with_air(*cck.identified_H())}
    out.update({m: with_air(*cpl.level_H(lev)) for m, lev in LEVELS.items()})
    return out


def data():
    rom, r3 = mf.cached("coupled_rows", mf.coupled_data)
    runs = {"ROM": (np.array([r["Kp"] for r in rom]), np.array([r["sigma_cpl"] for r in rom]))}
    for m, lev in LEVELS.items():
        an = np.load(os.path.join(mf.GPU, lev, "coupled_analysis.npz"))
        i = np.argsort(an["Kp"])
        runs[m] = (an["Kp"][i], an["sigma_cpl"][i])
    fn = root_functions()
    kp = np.arange(KP_LIM[0], KP_LIM[1] + 0.01, 1.0) * 1e3
    lines = {k: np.array([f(v) for v in kp]) for k, f in fn.items()}
    limit = {k: brentq(f, 35e3, 60e3) for k, f in fn.items()}
    row = next(r for r in r3 if abs(r["Kp"] - KP_A) < 1.0)
    # printed for comparison with Table 7 and Section 5.3
    print("runs: Kp (kV/m), sigma coupled, sigma root")
    for k, (x, s) in runs.items():
        print("  %-4s" % k, "; ".join(f"{a / 1e3:.0f} {b:+.3f} {fn[k](a):+.3f}" for a, b in zip(x, s)))
    print("  no air", "; ".join(f"{a} {fn['no air'](a * 1e3):+.3f}" for a in (30, 48, 60)))
    print("upper limit from the root (kV/m):", ", ".join(f"{k} {v / 1e3:.2f}" for k, v in limit.items()))
    print("upper limit from the runs (kV/m):", ", ".join(f"{k} {np.interp(0, s, x) / 1e3:.2f}" for k, (x, s) in runs.items()
                                                        if k != "ROM"))
    return row, runs, kp, lines, limit


def envelope(t, z, sigma):
    """Envelope exp(sigma t) through the first peak later than 0.1 s; prints how well the later peaks follow it."""
    w = np.where((t > 0.1) & (t < 0.25))[0]
    i = w[np.argmax(np.abs(z[w]))]
    A, t0 = abs(z[i]), t[i]
    j = np.where((np.abs(z[1:-1]) >= np.abs(z[:-2])) & (np.abs(z[1:-1]) > np.abs(z[2:])) & (t[1:-1] > t0)
                 & (t[1:-1] <= T_MAX))[0] + 1
    q = np.abs(z[j]) / (A * np.exp(sigma * (t[j] - t0)))
    print(f"envelope sigma {sigma:+.4f}: peak / envelope {q.min():.4f} to {q.max():.4f} ({len(j)} peaks)")
    te = np.linspace(t0, T_MAX, 200)
    return te, A * np.exp(sigma * (te - t0))


def draw():
    r, runs, kp, lines, limit = data()
    fig = hs.figure(62)
    a = hs.axes(fig, 13, 10.5, 76, 45)
    b = hs.axes(fig, 105, 10.5, 47, 45)
    sig = lambda v: rf"$\sigma$ = {hs.mtext(v, '{:+.3f}')} s$^{{-1}}$"

    # ---------------------------------------------------------------- (a) the reversal in the time domain
    t = r["t"]
    m = t <= T_MAX
    hs.zero_line(a)
    a.plot(t[m], 1e3 * r["z_noair"][m], **{**hs.ROLE["noair_trace"], "color": hs.TXT2, "lw": 0.5})
    a.plot(t[m], 1e3 * r["z"][m], **{**hs.ROLE["3d"], "lw": 0.8})
    # the traces are thin; an envelope has the line style that the same root has in (b)
    env = {}
    for k, z, s, sty in (("no air", r["z_noair"], r["sigma_noair"], hs.ROLE["noair"]),
                         ("air", r["z"], r["sigma_root"], hs.ROLE["3d"])):
        te, e = env[k] = envelope(t, 1e3 * z, s)
        for sg in (1, -1):
            a.plot(te, sg * e, **{**sty, "zorder": 8})
    a.set_xlim(0, T_MAX); a.set_ylim(-0.70, 0.70)
    a.xaxis.set_major_locator(MultipleLocator(0.5)); a.yaxis.set_major_locator(MultipleLocator(0.2))
    a.set_xlabel("Time after kick (s)"); a.set_ylabel("Heave $u$ (mm)")
    hs.title(a, "a", "Heave after a kick")
    hs.label(a, 1.0, 1.0, f"no air: grows, {sig(r['sigma_noair'])}", coords="axes", ha="right", va="top",
             dx=-7, dy=-5.5)
    hs.label(a, 1.0, 0.0, f"3D, M2: decays, {sig(r['sigma_cpl'])}", c=hs.C3D, coords="axes", ha="right",
             va="bottom", dx=-7, dy=6)
    te, e = env["no air"]
    hs.label(a, 0.64, 0.56, r"envelopes: roots of $\chi(s)$", c=hs.TXT2, fs=hs.FS_N, ha="right",
             leader=(0.72, np.interp(0.72, te, e)))

    # ---------------------------------------------------------------- (b) every run against the root
    k = kp / 1e3
    hs.zero_line(b)
    b.set_xlim(*KP_LIM); b.set_ylim(-0.72, 0.56)
    hd = {}
    for name, role in (("no air", hs.ROLE["noair"]), ("ROM", hs.ROLE["rom_cmp"]), ("M1", hs.mesh_role("M1", "M2")),
                       ("M2", hs.mesh_role("M2", "M2"))):
        hd[name], = b.plot(k, lines[name], **role)
    for name, c, mk in (("ROM", hs.CROM, "s"), ("M1", hs.mesh_colour("M1", "M2"), "o"), ("M2", hs.C3D, "o")):
        hs.dots(b, runs[name][0] / 1e3, runs[name][1], c, marker=mk, ms=hs.MS_REF)
    for name, s, dy in (("no air", "no air", 0), ("M2", "3D, M2", 5), ("M1", "3D, M1", -3), ("ROM", "ROM", -7)):
        hs.end_label(b, hd[name], s, dy=dy, dx=8.5, c=hs.INK if name == "M1" else None,
                     leader=(KP_LIM[1], lines[name][-1]))
    for name in ("no air", "M2"):
        b.plot(limit[name] / 1e3, 0, ls="none", marker="|", ms=10, mec=hs.INK, mew=0.6, zorder=8)
    hs.label(b, limit["no air"] / 1e3, 0, f"{limit['no air'] / 1e3:.1f}", ha="right", va="bottom", dx=-1.5, dy=2)
    hs.value(b, limit["M2"] / 1e3, 0, f"{limit['M2'] / 1e3:.1f}", ha="right", va="bottom", dx=-1.5, dy=2)
    hs.halfplanes(b, "grows", "decays", x=0.02, ha="left")
    hs.label(b, 1.0, 0.0, "lines: roots of $\\chi(s)$\nsymbols: coupled runs", c=hs.TXT2, fs=hs.FS_N, coords="axes",
             ha="right", va="bottom", dx=-7, dy=6)
    b.xaxis.set_major_locator(MultipleLocator(10)); b.yaxis.set_major_locator(MultipleLocator(0.2))
    b.set_xlabel("$K_p$ (kV/m)"); b.set_ylabel(r"Growth rate $\sigma$ (s$^{-1}$)")
    hs.title(b, "b", "Growth rate")
    return hs.save(fig, "fig13_coupled_check", strict=True)


if __name__ == "__main__":
    hs.setup()
    draw()
