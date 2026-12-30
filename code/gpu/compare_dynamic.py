"""Dynamic heave derivatives K(f), C(f) from the forced-heave pair (osc - ref), GPU against OpenFOAM.

The identification is that of code/cfd3d/post3d.py (least squares on the nine forcing frequencies
over the 1 s window after the ramp), applied to both codes' force histories.

  python code/gpu/compare_dynamic.py coarse          (table; also written to results_raw/gpu/<level>/dynamic.csv)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402

FAC = 2.0                                        # half domain


def motion_z(mot, t):
    tau = np.asarray(t, float) - mot["t0"]
    win = np.where(tau <= 0, 0.0, np.where(tau < mot["ramp"], 0.5 * (1 - np.cos(np.pi * np.clip(tau, 0, None) / mot["ramp"])), 1.0))
    s = np.zeros_like(tau)
    for f, a, ph in zip(mot["freqs"], mot["amps"], mot["phases"]):
        s += a * np.sin(2 * np.pi * f * tau + ph)
    return win * s


def identify(t, F, F_ref, z, freqs, t_fit):
    m = (t >= t_fit[0]) & (t <= t_fit[1])
    tt = t[m]
    cols = [np.ones_like(tt), tt - tt.mean()]
    for f in freqs:
        cols += [np.cos(2 * np.pi * f * tt), np.sin(2 * np.pi * f * tt)]
    X = np.stack(cols, axis=1)
    cF = np.linalg.lstsq(X, (F - F_ref)[m], rcond=None)[0]
    cz = np.linalg.lstsq(X, z[m], rcond=None)[0]
    return (cF[2::2] - 1j * cF[3::2]) / (cz[2::2] - 1j * cz[3::2])


def derivatives(mot, p, to, Fo, tr, Fr, t_fit=None):
    """K/p and C/p at the forcing frequencies. Without t_fit the window is the 1 s that starts at the end of
    the ramp, as in post3d.py: this is what the comparison with OpenFOAM uses, but it still contains the
    response to the start of the motion (damping too low at 2-10 Hz); summary_levels.dynamic_level
    passes a later window."""
    if t_fit is None:
        t_fit = (mot["t0"] + mot["ramp"], mot["t0"] + mot["ramp"] + 1.0)
    H = identify(to, Fo, np.interp(to, tr, Fr), motion_z(mot, to), mot["freqs"], t_fit)
    w = 2 * np.pi * np.array(mot["freqs"])
    return -H.real / p, -H.imag / w / p


def gpu_forces(level, case, tag=""):
    g = np.load(os.path.join(ROOT, "results_raw", "gpu", level, case + tag, "forces.npz"))
    return g["t"], FAC * g["F"][:, 2]


def foam_forces(level, case):
    fn = os.path.join(HERE, "ref", level, case, "force.dat")
    if not os.path.exists(fn):
        return None
    t, F = foam_io.read_forces(fn)
    t, i = np.unique(t, return_index=True)
    return t, FAC * F[i, 2]


def main(level, tag=""):
    md = json.load(open(os.path.join(HERE, "ref", level, "euler_osc", "case.json")))
    mot, p = md["motion"], md["p"]
    to, Fo = gpu_forces(level, "euler_osc", tag)
    tr, Fr = gpu_forces(level, "euler_ref", tag)
    Kg, Cg = derivatives(mot, p, to, Fo, tr, Fr)
    of_o, of_r = foam_forces(level, "euler_osc"), foam_forces(level, "euler_ref")
    rows = []
    if of_o is not None:
        Ko, Co = derivatives(mot, p, *of_o, *of_r)
        print(f"forced heave, {level} mesh: GPU {len(to)} and {len(tr)} force samples, OpenFOAM {len(of_o[0])} and {len(of_r[0])}")
        print(f"{'f (Hz)':>7s} {'K/p OpenFOAM':>13s} {'K/p GPU':>10s} {'diff':>8s} {'C/p OpenFOAM':>13s} {'C/p GPU':>10s} {'diff':>8s}")
        for f, ko, kg, co, cg in zip(mot["freqs"], Ko, Kg, Co, Cg):
            print(f"{f:7.1f} {ko:13.4f} {kg:10.4f} {100 * (kg / ko - 1):+7.3f}% {co:13.5f} {cg:10.5f} {100 * (cg / co - 1):+7.3f}%")
            rows.append((f, ko, kg, co, cg))
        for nm, (ta, Fa), (tb, Fb) in (("osc", of_o, (to, Fo)), ("ref", of_r, (tr, Fr))):
            n = min(len(ta), len(tb))
            dt = np.abs(tb[:n] - ta[:n]).max() if len(ta) == len(tb) else float("nan")
            e = np.abs(np.interp(ta, tb, Fb) - Fa)
            print(f"  {nm}: Fz difference GPU - OpenFOAM: largest {e.max():.3e} N, rms {np.sqrt(np.mean(e ** 2)):.3e} N "
                  f"(largest |Fz| {np.abs(Fa).max():.1f} N); largest difference of the sample times {dt:.2e} s")
        d = (np.interp(of_o[0], to, Fo) - np.interp(of_o[0], tr, Fr)) - (of_o[1] - np.interp(of_o[0], *of_r))
        sig = of_o[1] - np.interp(of_o[0], *of_r)
        m = of_o[0] > mot["t0"] + mot["ramp"]
        print(f"  force due to the motion (osc - ref) after the ramp: rms {np.sqrt(np.mean(sig[m] ** 2)):.4f} N, "
              f"rms difference GPU - OpenFOAM {np.sqrt(np.mean(d[m] ** 2)):.2e} N")
    else:
        print(f"forced heave, {level} mesh (no OpenFOAM reference at this level)")
        print(f"{'f (Hz)':>7s} {'K/p (m)':>10s} {'C/p (m s)':>10s}")
        for f, kg, cg in zip(mot["freqs"], Kg, Cg):
            print(f"{f:7.1f} {kg:10.4f} {cg:10.5f}")
            rows.append((f, np.nan, kg, np.nan, cg))
    out = os.path.join(ROOT, "results_raw", "gpu", level, f"dynamic{tag}.csv")
    with open(out, "w") as fh:
        fh.write("f_Hz,K_over_p_OpenFOAM_m,K_over_p_GPU_m,C_over_p_OpenFOAM_ms,C_over_p_GPU_ms\n")
        for r in rows:
            fh.write(",".join(f"{v:.8g}" for v in r) + "\n")
    return rows


if __name__ == "__main__":
    main(*sys.argv[1:3])
