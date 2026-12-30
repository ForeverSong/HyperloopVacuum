"""Two-way coupled 3D runs with heave and pitch (run_2dof.coupled, cases c2_*) against the roots of the
heave-pitch determinant with the 2 x 2 air transfer matrix of the same mesh (pitch_levels.modes).

  python code/gpu/compare_coupled2.py LEVEL [LEVEL ...]     fit of the coupled responses against the roots
  python code/gpu/compare_coupled2.py test LEVEL            the fit on a made-up response with the predicted roots

Fit.  z(t) and rm theta(t) from 0.1 s after the kick to the end are fitted together with two oscillations that
have the same two roots in both signals, one real exponential and an offset per signal: five non-linear
parameters (two growth rates, two frequencies, one decay rate), the amplitudes by linear least squares
(variable projection). The complex amplitude ratio theta/z of each oscillation is the mode shape.
The run c2h_kp<Kp> (pitch held at zero) must reproduce cpl_kp<Kp> of run_coupled.py: printed when both exist.
Writes results_raw/gpu/coupled2_<level>.csv.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import pitch_levels as pl                        # noqa: E402

GPU = pl.GPU
RM = np.sqrt(pl.L_POD ** 2 / 12)
T_FROM = 0.1


def basis(x, par):
    s1, w1, s2, w2, lam = par
    return np.stack((np.exp(s1 * x) * np.cos(w1 * x), np.exp(s1 * x) * np.sin(w1 * x),
                     np.exp(s2 * x) * np.cos(w2 * x), np.exp(s2 * x) * np.sin(w2 * x),
                     np.exp(lam * x), np.ones_like(x)), 1)


def fit_two(x, z, th, starts, lam0=-1.0):
    """Roots s1, s2 (complex, Im > 0, sorted by frequency), theta/z of each and the relative residual."""
    from scipy.optimize import least_squares
    Y = np.stack((z, RM * th), 1)
    sc = np.sqrt((Y ** 2).mean(0))

    def resid(par):
        B = basis(x, par)
        A = np.linalg.lstsq(B, Y, rcond=None)[0]
        return ((B @ A - Y) / sc).ravel()
    best = None
    for l0 in (lam0, -3.0, -0.3, -10.0):
        p0 = [starts[0].real, starts[0].imag, starts[1].real, starts[1].imag, l0]
        r = least_squares(resid, p0, x_scale=[0.1, 1.0, 0.1, 1.0, 1.0], xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if best is None or r.cost < best.cost:
            best = r
    par = best.x
    A = np.linalg.lstsq(basis(x, par), Y, rcond=None)[0]
    out = []
    for k in (0, 1):
        s = complex(par[2 * k], par[2 * k + 1])
        az = A[2 * k, 0] - 1j * A[2 * k + 1, 0]          # Re(a e^{s x}) = e^{sg x}(Re a cos - Im a sin)
        at = (A[2 * k, 1] - 1j * A[2 * k + 1, 1]) / RM
        out.append((s, at / az, abs(az)))
    out.sort(key=lambda q: q[0].imag)
    return out, float(np.sqrt(np.mean(best.fun ** 2))), float(par[4])


def cases(level):
    d = os.path.join(GPU, level)
    out = []
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        m = re.fullmatch(r"c2_kp(\d+(?:\.\d+)?)(?:_j(\d+))?", n)
        if m and os.path.exists(os.path.join(d, n, "run.json")):
            out.append((n, 1e3 * float(m.group(1)), float(m.group(2)) / 10 if m.group(2) else 1.0))
    return sorted(out, key=lambda c: (c[2], c[1]))


def boundary(f, K, C, K0, J, lo=42e3, hi=60e3):
    """Gain at which the least damped oscillatory root of the determinant crosses the axis (1 atm)."""
    from scipy.optimize import brentq
    return brentq(lambda kp: max(s.real for s, _ in pl.modes(f, K, C, K0, pl.PATM, kp, J=J)), lo, hi, xtol=1.0)


def heave_only_check(level):
    d = os.path.join(GPU, level)
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        m = re.fullmatch(r"c2h_kp(\d+(?:\.\d+)?)", n)
        old = os.path.join(d, f"cpl_kp{m.group(1)}", "coupled.npz") if m else ""
        if m and os.path.exists(os.path.join(d, n, "coupled.npz")) and os.path.exists(old):
            a, b = np.load(os.path.join(d, n, "coupled.npz")), np.load(old)
            k = min(a["t"].size, b["t"].size)
            print(f"  {n} (pitch held) against cpl_kp{m.group(1)} of run_coupled.py over {k} steps: time steps "
                  f"{'identical' if np.array_equal(a['t'][:k], b['t'][:k]) else 'differ'}, largest |z difference| "
                  f"{np.abs(a['z'][:k] - b['z'][:k]).max():.1e} m of {np.abs(b['z'][:k]).max():.1e} m")


def analyse(level):
    f, K, C, K0, p, mot = pl.identify_level(level, verbose=False)
    J0 = pl.M * pl.L_POD ** 2 / 12
    print(f"\n{level} mesh: coupled 3D runs with heave and pitch against the heave-pitch determinant with the 2 x 2 air "
          f"transfer matrix of the same mesh; 1 atm, Kd = {pl.KD / 1e3:g} kV s/m")
    heave_only_check(level)
    rows = []
    print("   case            J ratio  Kp |  growth rate (1/s): run  roots |  frequency (Hz): run   roots |  |theta rm/z|: run  roots | "
          "fit residual")
    for name, Kp, jr in cases(level):
        d = np.load(os.path.join(GPU, level, name, "coupled.npz"))
        tk = float(d["t_kick"])
        w = d["t"] - tk >= T_FROM
        x, z, th = (d["t"][w] - tk)[::20], d["z"][w][::20], d["th"][w][::20]
        pred = pl.modes(f, K, C, K0, pl.PATM, Kp, J=jr * J0)
        if len(pred) != 2:
            print(f"   {name}: {len(pred)} predicted roots, skipped")
            continue
        fit, rms, lam = fit_two(x, z, th, [pred[0][0], pred[1][0]])
        for k in (0, 1):
            (s, v, amp), (sp, vp) = fit[k], pred[k]
            print(f"   {name:15s} {jr:5.2f}  {Kp / 1e3:4.0f} | {s.real:+16.4f} {sp.real:+8.4f} | {s.imag / 2 / np.pi:17.4f} {sp.imag / 2 / np.pi:8.4f} |"
                  f" {abs(v) * RM:14.3f} {abs(vp) * RM:6.3f} | {rms:.2%}" + (f"  (z amplitude {1e3 * amp:.3f} mm)" if k == 0 else f"  ({1e3 * amp:.3f} mm)"))
            rows.append((jr, Kp, k + 1, s.real, sp.real, s.imag / 2 / np.pi, sp.imag / 2 / np.pi, abs(v) * RM, abs(vp) * RM, rms, x[-1]))
    for jr in sorted({r[0] for r in rows}):
        r = [q for q in rows if q[0] == jr]
        kps = sorted({q[1] for q in r})
        sg = [max(q[3] for q in r if q[1] == kp) for kp in kps]          # least damped mode of each run
        if len(kps) > 1 and min(sg) < 0 < max(sg):
            i = max(k for k in range(len(sg) - 1) if sg[k] < 0 <= sg[k + 1])
            kb = kps[i] - sg[i] * (kps[i + 1] - kps[i]) / (sg[i + 1] - sg[i])
            print(f"   J ratio {jr:g}: upper boundary of the stable range: coupled runs (linear between {kps[i] / 1e3:g} and "
                  f"{kps[i + 1] / 1e3:g} kV/m) {kb / 1e3:.2f} kV/m, determinant {boundary(f, K, C, K0, jr * J0) / 1e3:.2f} kV/m")
        elif len(kps) > 0:
            print(f"   J ratio {jr:g}: least damped growth rates {', '.join(f'{v:+.4f}' for v in sg)} at "
                  f"{', '.join(f'{v / 1e3:g}' for v in kps)} kV/m; determinant boundary {boundary(f, K, C, K0, jr * J0) / 1e3:.2f} kV/m")
    if rows:
        np.savetxt(os.path.join(GPU, f"coupled2_{level}.csv"), np.array(rows), delimiter=",", comments="# ",
                   header="J_ratio,Kp,mode,sigma_run,sigma_roots,f_run_Hz,f_roots_Hz,shape_run,shape_roots,fit_residual,t_fit_s  "
                          "(shape: |theta rm / z|; roots: heave-pitch determinant with H continued to first order)")
    return rows


def test(level):
    """The fit on a made-up response: the two predicted modes started by a heave kick, a real exponential, noise."""
    f, K, C, K0, p, mot = pl.identify_level(level, verbose=False)
    J0 = pl.M * pl.L_POD ** 2 / 12
    rng = np.random.default_rng(1)
    for Kp, jr in ((44e3, 1.0), (48e3, 1.0), (48e3, 1.5)):
        pred = pl.modes(f, K, C, K0, pl.PATM, Kp, J=jr * J0)
        (s1, v1), (s2, v2) = pred
        # z(0) = 0, theta(0) = 0, z'(0) = 0.02, theta'(0) = 0 for z = Re(a1 e^{s1 t} + a2 e^{s2 t}), theta = Re(v1 a1 .. + v2 a2 ..)
        cols = []
        for a in (1.0, 1j):
            for k in (0, 1):
                e = np.zeros(2, complex)
                e[k] = a
                cols.append([(e[0] + e[1]).real, (v1 * e[0] + v2 * e[1]).real,
                             (s1 * e[0] + s2 * e[1]).real, (s1 * v1 * e[0] + s2 * v2 * e[1]).real])
        c = np.linalg.solve(np.array(cols).T, [0.0, 0.0, 0.02, 0.0])
        a1, a2 = c[0] + 1j * c[2], c[1] + 1j * c[3]
        x = np.arange(T_FROM, 1.65, 1.2e-4)
        z = (a1 * np.exp(s1 * x) + a2 * np.exp(s2 * x)).real + 2e-6 * np.exp(-4.0 * x)
        th = (v1 * a1 * np.exp(s1 * x) + v2 * a2 * np.exp(s2 * x)).real + 1e-7 * np.exp(-4.0 * x)
        for noise in (0.0, 1e-3, 1e-2):
            zn = z + noise * np.abs(z).max() * rng.standard_normal(x.size)
            tn = th + noise * np.abs(th).max() * rng.standard_normal(x.size)
            fit, rms, lam = fit_two(x, zn, tn, [s1 * (1 + 0.01j) - 0.05, s2 * (1 - 0.01j) + 0.05])
            print(f"  Kp {Kp / 1e3:.0f}, J ratio {jr:g}, noise {noise:g}: " + ";  ".join(
                f"sigma {s.real:+.4f} (true {t.real:+.4f}), f {s.imag / 2 / np.pi:.4f} ({t.imag / 2 / np.pi:.4f}), shape {abs(v) * RM:.3f} ({abs(tv) * RM:.3f})"
                for (s, v, _), (t, tv) in zip(fit, pred)) + f"   residual {rms:.1e}")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test(sys.argv[2])
    else:
        for lv in sys.argv[1:]:
            analyse(lv)
