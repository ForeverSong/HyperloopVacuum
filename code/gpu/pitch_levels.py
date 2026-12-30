"""Heave-pitch check: the 2 x 2 air transfer matrix from the runs of run_2dof.py and the stability of a vehicle
with heave and pitch.

  python code/gpu/pitch_levels.py [LEVEL ...]          (default: the levels that have the runs)

Air.  Coordinates z (heave of the mid-length point of the pod axis, up) and theta (pitch about the y axis through
that point, nose up); generalised forces F (vertical force) and Mq (moment about the same axis). Whole pod, per
unit tube pressure:
    [F, Mq]^T = H(s) [z, theta]^T,    H_ij(i w) = -K_ij(w) - i w C_ij(w).
H_zz, H_qz from the heave run p2_heave, H_zq, H_qq from the pitch run p2_pitch, each minus the run at rest p2_ref,
fitted as the forced-heave runs (summary_levels: from 0.1 s after the ramp to the end). K_ij(0) from the static
pairs p2_zp/p2_zm and p2_tp/p2_tm (0.5-0.6 s).
Checks printed: H_zz against the forced-heave pair of the level (same motion, must agree to round-off); the pitch
about a second centre (p2_pitch_b, where it was run) against the superposition of the heave and pitch runs.

Vehicle.  Rigid body of mass M and pitch inertia J about the centre, carried by magnets that are spread evenly
over the length Lm, each with the PD gap control of the manuscript acting on its own gap. With
Z(s) = [kap (Kp + Kd s) - kD a] / (s + a), the magnet force per unit heave of the single-magnet model, the magnets
give the force -Z z and the moment -Z rm^2 theta, rm^2 = Lm^2 / 12, and the two modes obey
    (M s^2 + Z - p H_zz) z - p H_zq theta = 0,     -p H_qz z + (J s^2 + rm^2 Z - p H_qq) theta = 0.
Defaults: J = M L^2 / 12 (mass spread evenly over the pod length L) and Lm = L, for which the two modes have the
same roots without air. The air forces are the Euler forces of the level times the pressure (no ROM, no
viscous correction), as in the coupled 3D runs. Stable Kp range at Kd = 20 kV s/m by the argument principle on the
contour of the manuscript (results_raw/Gdata.npz), for heave alone, pitch alone and both coupled.
Writes results_raw/gpu/pitch_<level>.csv.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import compare_dynamic as cdyn                   # noqa: E402
import summary_levels as sl                      # noqa: E402
from hyperloop_tube_ems.ems_coupling import M, kap, kD, a_c   # noqa: E402

GPU = os.path.join(ROOT, "results_raw", "gpu")
PATM, KD, L_POD = 101325.0, 20e3, 20.0
FAC = 2.0                                        # half model -> whole pod


def have(level, case):
    return os.path.exists(os.path.join(GPU, level, case, "run.json"))


def load(level, case):
    g = np.load(os.path.join(GPU, level, case, "forces.npz"))
    return g["t"], FAC * g["F"][:, 2], FAC * g["M"], g["q"]


def identify_level(level, verbose=True):
    """f, K[i][j](f), C[i][j](f), K0[i][j] per unit pressure; i = force (0: F, 1: Mq), j = motion (0: z, 1: theta)."""
    md = json.load(open(os.path.join(HERE, "ref", level, "p2_heave", "case.json")))
    mot, p = md["motion"], md["p"]
    f = np.array(mot["freqs"])
    w = 2 * np.pi * f
    tr, Fr, Mr, _ = load(level, "p2_ref")
    K, C = np.zeros((2, 2, f.size)), np.zeros((2, 2, f.size))
    runs = {0: "p2_heave", 1: "p2_pitch"}
    t_fit = None
    for j, case in runs.items():
        t, F, Mq, q = load(level, case)
        t_fit = (mot["t0"] + mot["ramp"] + sl.T_SKIP, min(t[-1], tr[-1]))
        for i, (y, yr) in enumerate(((F, Fr), (Mq, Mr))):
            H = cdyn.identify(t, y, np.interp(t, tr, yr), q, mot["freqs"], t_fit)
            K[i, j], C[i, j] = -H.real / p, -H.imag / w / p
    K0 = np.full((2, 2), np.nan)
    for j, (cp, cm) in enumerate((("p2_zp", "p2_zm"), ("p2_tp", "p2_tm"))):
        if have(level, cp) and have(level, cm):
            mdp = json.load(open(os.path.join(HERE, "ref", level, cp, "case.json")))
            q0, (t0, t1) = mdp["p2"]["q0"], mdp["t_avg"]
            a, b = load(level, cp), load(level, cm)
            for i in (0, 1):
                ya = a[1 + i][(a[0] >= t0) & (a[0] <= t1)].mean()
                yb = b[1 + i][(b[0] >= t0) & (b[0] <= t1)].mean()
                K0[i, j] = -(ya - yb) / (2 * q0) / p
    if verbose:
        print(f"\n{level}: fit over {t_fit[0]:.2f}-{t_fit[1]:.2f} s; whole pod, per unit tube pressure")
        names = (("K_zz (m)", "C_zz (m s)"), ("K_zq (m2/rad)", "C_zq (m2 s/rad)"), ("K_qz (m2)", "C_qz (m2 s)"),
                 ("K_qq (m3/rad)", "C_qq (m3 s/rad)"))
        idx = ((0, 0), (0, 1), (1, 0), (1, 1))
        print("  f (Hz)        " + " ".join(f"{v:>9g}" for v in np.r_[0.0, f]))
        for (i, j), (nk, nc) in zip(idx, names):
            print(f"  {nk:14s}" + " ".join(f"{v:9.3f}" for v in np.r_[K0[i, j], K[i, j]]))
            print(f"  {nc:14s}" + " " * 10 + " ".join(f"{v:9.4f}" for v in C[i, j]))
        if np.isfinite(K0).all():
            print(f"  static: the heave force acts {-K0[1, 0] / K0[0, 0]:+.2f} m from the centre (x - x_c; aft is positive), "
                  f"the pitch force {-K0[1, 1] / K0[0, 1]:+.2f} m")
        if sl.have_dyn(level):                   # the forced-heave pair of the level: same motion, same code path
            _, Ks, Cs, _ = sl.dynamic_level(level)
            print(f"  H_zz against the forced-heave pair of the level: K within {np.abs(K[0, 0] / Ks - 1).max():.1e}, "
                  f"C within {np.abs(C[0, 0] / Cs - 1).max():.1e}")
    return f, K, C, K0, p, mot


def superposition_check(level, f, K, C, p, mot):
    """Pitch about a centre dx further aft = pitch about the centre + heave dx * theta."""
    if not have(level, "p2_pitch_b"):
        return
    mdb = json.load(open(os.path.join(HERE, "ref", level, "p2_pitch_b", "case.json")))
    dx = mdb["p2"]["centre"][0] - json.load(open(os.path.join(HERE, "ref", level, "p2_pitch", "case.json")))["p2"]["centre"][0]
    w = 2 * np.pi * f
    Hm = -K - 1j * w * C                         # per unit pressure
    tr, Fr, Mr, _ = load(level, "p2_ref")
    t, F, Mq, q = load(level, "p2_pitch_b")
    # the reference moment of p2_ref is about the first centre: about the second it is Mr + dx Fr
    t_fit = (mot["t0"] + mot["ramp"] + sl.T_SKIP, min(t[-1], tr[-1]))
    HF = cdyn.identify(t, F, np.interp(t, tr, Fr), q, mot["freqs"], t_fit) / p
    HM = cdyn.identify(t, Mq, np.interp(t, tr, Mr + dx * Fr), q, mot["freqs"], t_fit) / p
    # In the rotation about the second centre the first centre rises by dx theta. The moment of the heave run is
    # taken about the centre that heaves with the pod; about the fixed second centre the steady drag D0 then adds
    # dx theta D0 (first order in theta).
    g = np.load(os.path.join(GPU, level, "p2_ref", "forces.npz"))
    m_ = (g["t"] >= t_fit[0]) & (g["t"] <= t_fit[1])
    D0 = FAC * g["F"][m_, 0].mean() / p
    pF = Hm[0, 1] + dx * Hm[0, 0]
    pM = Hm[1, 1] + dx * Hm[1, 0] + dx * (Hm[0, 1] + dx * Hm[0, 0]) + dx * D0
    print(f"  superposition check, pitch about a centre {dx:g} m further aft (|run - predicted| / |predicted| per frequency):")
    print("     force : " + " ".join(f"{abs(a - b) / abs(b):8.1e}" for a, b in zip(HF, pF)))
    print("     moment: " + " ".join(f"{abs(a - b) / abs(b):8.1e}" for a, b in zip(HM, pM)))


# ---------------------------------------------------------------------------------------------- stability
_G = {}


def contour():
    """Imaginary axis and arc of the manuscript (results_raw/Gdata.npz), with the axis refined between 25 and
    95 rad/s (step 5e-4 rad/s) and continued from 0.02 rad/s down to zero. The determinant of the two modes has
    two roots close to each other near both stability boundaries (the oscillatory pair at the upper one, the
    two real roots through the origin at the lower one); on the grid of the manuscript (step 0.1 rad/s near
    56 rad/s, start at 0.02 rad/s) the phase of two such roots is not resolved, and the count is wrong by one
    over a few tenths of a kV/m."""
    if not _G:
        d = np.load(os.path.join(ROOT, "results_raw", "Gdata.npz"))
        _G.update(Om=np.unique(np.r_[0.0, np.geomspace(1e-8, 0.02, 400), d["Om"], np.linspace(25.0, 95.0, 140001)]),
                  s_arc=d["s_arc"])
    return _G["Om"], _G["s_arc"]


def H_on_contour(f, Kt, Ct, K0, p):
    """One entry of H on the imaginary axis and on the arc: pchip in frequency, added mass above the last
    frequency (as make_figs.H_tables)."""
    from scipy.interpolate import PchipInterpolator
    Om, s_arc = contour()
    om_t = np.r_[0.0, 2 * np.pi * f]
    Kp_, Cp_ = np.r_[K0, Kt], np.r_[Ct[0], Ct]
    w_max = om_t[-1]
    ma = -(Kp_[-1] - Kp_[0]) / w_max ** 2
    fK, fC = PchipInterpolator(om_t, Kp_), PchipInterpolator(om_t, Cp_)
    Kw = np.where(Om <= w_max, fK(np.minimum(Om, w_max)), Kp_[0] - ma * Om ** 2)
    Cw = np.where(Om <= w_max, fC(np.minimum(Om, w_max)), Cp_[-1])
    return p * (-Kw - 1j * Om * Cw), p * (-Kp_[0] - Cp_[-1] * s_arc - ma * s_arc ** 2)


def stable_range(f, K, C, K0, p, mode="coupled", J=None, rm2=None, kp=np.arange(0.0, 200.001e3, 100.0), Kd=KD,
                 trim=1.0):
    """Stable Kp interval of the heave-pitch vehicle at Kd. mode: "heave", "pitch" (one equation alone) or
    "coupled". Number of unstable roots by the argument principle, as ems_coupling.count_unstable.
    trim: fraction of the weight that the magnets carry (1 - static lift / weight) when the current is
    re-trimmed at the same gap: kap -> kap sqrt(trim), kD -> kD trim (trim_check.py)."""
    J = M * L_POD ** 2 / 12 if J is None else J
    rm2 = L_POD ** 2 / 12 if rm2 is None else rm2
    kap_, kD_ = kap * np.sqrt(trim), kD * trim
    Om, s_arc = contour()
    Hi, Ha = {}, {}
    for i in (0, 1):
        for j in (0, 1):
            Hi[i, j], Ha[i, j] = (H_on_contour(f, K[i, j], C[i, j], K0[i, j], p) if p > 0
                                  else (np.zeros(Om.size, complex), np.zeros(s_arc.size, complex)))
    out = np.zeros(kp.size)
    worst = 0.0
    for part, (s, H) in enumerate(((1j * Om, Hi), (s_arc, Ha))):
        for i0 in range(0, kp.size, 40):
            N = kap_ * (kp[i0:i0 + 40, None] + Kd * s[None, :]) - kD_ * a_c
            A = (s + a_c) * (M * s ** 2 - H[0, 0]) + N
            B = (s + a_c) * (J * s ** 2 - H[1, 1]) + rm2 * N
            D = A if mode == "heave" else B if mode == "pitch" else A * B - (s + a_c) ** 2 * H[0, 1] * H[1, 0]
            dph = np.angle(D[:, 1:] / D[:, :-1])              # phase increments, each within (-pi, pi]
            worst = max(worst, float(np.abs(dph).max()))
            out[i0:i0 + 40] += (-2.0 if part == 0 else 1.0) * dph.sum(1)
    n = np.round(out / (2 * np.pi))
    st = kp[n == 0]
    if worst > 2.0:
        print(f"      (largest phase step on the contour {worst:.2f} rad: a root lies within the grid spacing of the axis)")
    return (st.min(), st.max()) if st.size else (np.nan, np.nan)


def stability(level, f, K, C, K0, rows):
    lo0, hi0 = stable_range(f, K, C, K0, 0.0, "heave")
    W0 = hi0 - lo0
    print(f"  stable Kp range at Kd = {KD / 1e3:.0f} kV s/m (kV/m); without air {lo0 / 1e3:.1f}-{hi0 / 1e3:.1f} for both modes "
          f"(J = M L^2/12, magnets over the whole length)")
    print(f"  {'p (Pa)':>9s}   {'heave alone':>16s}  {'pitch alone':>16s}  {'coupled':>16s}   change of width: heave alone, coupled")
    for p in (1e3, 1e4, 10 ** 4.5, 10 ** 4.75, PATM):
        r = {m: stable_range(f, K, C, K0, p, m) for m in ("heave", "pitch", "coupled")}
        wd = {m: 100 * ((r[m][1] - r[m][0]) / W0 - 1) for m in r}
        print(f"  {p:9.0f}   " + "  ".join(f"{r[m][0] / 1e3:7.1f}-{r[m][1] / 1e3:<8.1f}" for m in ("heave", "pitch", "coupled"))
              + f"   {wd['heave']:+7.2f}%  {wd['coupled']:+7.2f}%", flush=True)
        rows.append([level, p] + [v / 1e3 for m in ("heave", "pitch", "coupled") for v in r[m]] + [wd["heave"], wd["pitch"], wd["coupled"]])
    print("  1 atm, coupled, other inertia and magnet distributions (J / (M L^2/12), Lm / L):")
    for jr, lr in ((0.5, 1.0), (2.0, 1.0), (1.0, 0.7), (1.0, 0.85)):
        r = stable_range(f, K, C, K0, PATM, "coupled", J=jr * M * L_POD ** 2 / 12, rm2=(lr * L_POD) ** 2 / 12)
        r0 = stable_range(f, K, C, K0, 0.0, "coupled", J=jr * M * L_POD ** 2 / 12, rm2=(lr * L_POD) ** 2 / 12)
        print(f"     J ratio {jr:g}, Lm/L {lr:g}: {r[0] / 1e3:.1f}-{r[1] / 1e3:.1f} kV/m (without air {r0[0] / 1e3:.1f}-{r0[1] / 1e3:.1f}), "
              f"width {100 * ((r[1] - r[0]) / (r0[1] - r0[0]) - 1):+.1f}% against no air", flush=True)


def modes(f, K, C, K0, p, Kp, J=None, rm2=None, Kd=KD, trim=1.0):
    """Oscillatory roots of the heave-pitch determinant, with every H_ij continued to first order off the
    imaginary axis, H(sigma + i w) = H(i w) + sigma dH/d(i w) (as compare_coupled.continued for one mode).
    Returns a list of (root, theta/z) with Im root > 0, sorted by frequency; theta/z is the complex ratio of
    pitch [rad] to heave [m] in the mode."""
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import root
    J = M * L_POD ** 2 / 12 if J is None else J
    rm2 = L_POD ** 2 / 12 if rm2 is None else rm2
    kap_, kD_ = kap * np.sqrt(trim), kD * trim
    om_t = np.r_[0.0, 2 * np.pi * f]
    cur = {(i, j): (PchipInterpolator(om_t, np.r_[K0[i, j], K[i, j]]), PchipInterpolator(om_t, np.r_[C[i, j, 0], C[i, j]]))
           for i in (0, 1) for j in (0, 1)}

    def Hs(i, j, sg, w):
        fK, fC = cur[i, j]
        H = -float(fK(w)) - 1j * w * float(fC(w))
        dH = 1j * float(fK.derivative()(w)) - float(fC(w)) - w * float(fC.derivative()(w))
        return p * (H + sg * dH)

    def parts(s):
        sg, w = s.real, abs(s.imag)
        N = kap_ * (Kp + Kd * s) - kD_ * a_c
        A = (s + a_c) * (M * s * s - Hs(0, 0, sg, w)) + N
        B = (s + a_c) * (J * s * s - Hs(1, 1, sg, w)) + rm2 * N
        return A, B, (s + a_c) * Hs(0, 1, sg, w), (s + a_c) * Hs(1, 0, sg, w)

    def fun(x):
        A, B, c01, c10 = parts(complex(x[0], x[1]))
        D = A * B - c01 * c10
        return [D.real / 1e19, D.imag / 1e19]

    starts = []
    for mass in (M, J / rm2):                    # oscillatory roots of each mode without air
        r = np.roots([mass, a_c * mass, kap_ * Kd, kap_ * Kp - kD_ * a_c])
        starts += [complex(x) for x in r if x.imag > 1.0]
    found = []
    for s0 in starts:
        for ds in (0.0, -0.3, 0.3, -0.6):
            for dw in (0.0, -1.0, 1.0, -2.5, 2.5):
                r = root(fun, [s0.real + ds, s0.imag + dw], tol=1e-13)
                s = complex(r.x[0], r.x[1])
                if r.success and 20.0 < s.imag < 120.0 and abs(complex(*fun(r.x))) < 1e-6 \
                        and all(abs(s - q) > 1e-5 for q in found):
                    found.append(s)
    out = []
    for s in sorted(found, key=lambda q: q.imag):
        A, B, c01, c10 = parts(s)
        out.append((s, A / c01 if abs(c01) > 0 else np.nan))
    return out


def exact_range(f, K, C, K0, p, J=None, rm2=None, Kd=KD, trim=1.0, mode="coupled"):
    """Stable Kp interval without the gain grid (a check of stable_range, and for small pressures where the
    change is below the grid step). Lower end: a real root passes through s = 0,
        [N0 + a p K0_zz] [rm2 N0 + a p K0_qq] - a^2 p^2 K0_zq K0_qz = 0,   N0 = kap Kp - kD a  (largest root);
    upper end: the least damped oscillatory root of modes() crosses the imaginary axis."""
    from scipy.optimize import brentq
    J = M * L_POD ** 2 / 12 if J is None else J
    rm2 = L_POD ** 2 / 12 if rm2 is None else rm2
    kap_, kD_ = kap * np.sqrt(trim), kD * trim
    K0 = np.array(K0, float)
    Kx = K0.copy()
    if mode == "heave":
        n0 = [-a_c * p * K0[0, 0]]
    elif mode == "pitch":
        n0 = [-a_c * p * K0[1, 1] / rm2]
    else:
        n0 = np.roots([rm2, a_c * p * (K0[1, 1] + rm2 * K0[0, 0]), a_c ** 2 * p ** 2 * (K0[0, 0] * K0[1, 1] - K0[0, 1] * K0[1, 0])])
    lo = (max(np.real(n0)) + kD_ * a_c) / kap_

    def worst(kp):
        if mode == "coupled":
            return max(s.real for s, _ in modes(f, K, C, K0, p, kp, J=J, rm2=rm2, Kd=Kd, trim=trim))
        return single_mode(f, K, C, K0, p, kp, mode, J=J, rm2=rm2, Kd=Kd, trim=trim).real
    hi = brentq(worst, 30e3, 75e3, xtol=0.5)
    return lo, hi


def single_mode(f, K, C, K0, p, Kp, mode, J=None, rm2=None, Kd=KD, trim=1.0):
    """Oscillatory root of one mode alone ("heave" or "pitch", no cross terms), H continued to first order."""
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import root
    J = M * L_POD ** 2 / 12 if J is None else J
    rm2 = L_POD ** 2 / 12 if rm2 is None else rm2
    kap_, kD_ = kap * np.sqrt(trim), kD * trim
    i, mass, g_ = (0, M, 1.0) if mode == "heave" else (1, J, rm2)
    om_t = np.r_[0.0, 2 * np.pi * f]
    fK, fC = PchipInterpolator(om_t, np.r_[K0[i, i], K[i, i]]), PchipInterpolator(om_t, np.r_[C[i, i, 0], C[i, i]])

    def fun(x):
        sg, w = x
        s = complex(sg, w)
        H = p * (-float(fK(w)) - 1j * w * float(fC(w))
                 + sg * (1j * float(fK.derivative()(w)) - float(fC(w)) - w * float(fC.derivative()(w))))
        v = (s + a_c) * (mass * s * s - H) + g_ * (kap_ * (Kp + Kd * s) - kD_ * a_c)
        return [v.real / 1e9, v.imag / 1e9]
    r0 = np.roots([mass / g_, a_c * mass / g_, kap_ * Kd, kap_ * Kp - kD_ * a_c])
    s0 = [complex(x) for x in r0 if x.imag > 1.0][0]
    r = root(fun, [s0.real, s0.imag], tol=1e-13)
    return complex(r.x[0], r.x[1])


def print_modes(level, f, K, C, K0):
    J0 = M * L_POD ** 2 / 12
    rm = np.sqrt(L_POD ** 2 / 12)
    print("  oscillatory roots at 1 atm (H continued off the axis): growth rate (1/s), frequency (Hz), |theta rm / z|")
    for jr, kps in ((1.0, (30e3, 40e3, 44e3, 46e3, 48e3, 52e3)), (1.5, (44e3, 48e3, 52e3))):
        for Kp in kps:
            ms = modes(f, K, C, K0, PATM, Kp, J=jr * J0)
            print(f"     J ratio {jr:g}, Kp {Kp / 1e3:.0f} kV/m: " + ";  ".join(
                f"sigma {s.real:+.4f}, f {s.imag / 2 / np.pi:.4f}, {abs(v) * rm:.2f}" for s, v in ms), flush=True)


def static_lift(level, p):
    """Lift of the pod at rest per unit pressure (whole pod), mean over the fit window of p2_ref."""
    t, F, _, _ = load(level, "p2_ref")
    return F[(t >= 0.45) & (t <= t[-1])].mean() / p


def inertia_scan(level, f, K, C, K0, F0):
    """1 atm, coupled: stable Kp range against the pitch inertia (the frequency ratio of the pitch and heave
    modes without air is 1 / sqrt(J ratio) for magnets over the whole length), with the magnets at their vacuum
    operating point and re-trimmed for the static lift F0. Writes results_raw/gpu/pitch_scan_<level>.csv."""
    from hyperloop_tube_ems.ems_coupling import g as _g
    J0 = M * L_POD ** 2 / 12
    trim = 1.0 - F0 * PATM / (M * _g)
    lo0, hi0 = 11.9e3, 41.0e3
    print(f"  1 atm, coupled, against the pitch inertia; static lift {F0 * PATM / 1e3:.1f} kN, the magnets carry {100 * trim:.1f}% of the weight when re-trimmed")
    print("   J ratio  f ratio   not re-trimmed: range   width    re-trimmed: range    width   vacuum range inside")
    rows = []
    for jr in np.r_[0.25, 0.4, 0.5, 0.6, 0.7, 0.8, np.arange(0.90, 1.1001, 0.02), 1.2, 1.35, 1.5, 2.0, 3.0, 4.0]:
        a = stable_range(f, K, C, K0, PATM, "coupled", J=jr * J0)
        b = stable_range(f, K, C, K0, PATM, "coupled", J=jr * J0, trim=trim)
        wa, wb = (100 * ((x[1] - x[0]) / (hi0 - lo0) - 1) for x in (a, b))
        inside = b[0] <= lo0 + 1e-6 and b[1] >= hi0 - 1e-6
        print(f"   {jr:6.2f}  {1 / np.sqrt(jr):6.3f}      {a[0] / 1e3:5.1f}-{a[1] / 1e3:5.1f}   {wa:+6.1f}%        {b[0] / 1e3:5.1f}-{b[1] / 1e3:5.1f}   {wb:+6.1f}%   "
              f"{'yes' if inside else 'NO'}", flush=True)
        rows.append((jr, a[0] / 1e3, a[1] / 1e3, wa, b[0] / 1e3, b[1] / 1e3, wb, float(inside)))
    np.savetxt(os.path.join(GPU, f"pitch_scan_{level}.csv"), np.array(rows), delimiter=",", comments="# ",
               header="J_ratio,Kp_lo,Kp_hi,widening_pct,Kp_lo_trimmed,Kp_hi_trimmed,widening_trimmed_pct,vacuum_range_inside  "
                      "(1 atm, coupled heave and pitch, Kd = 20 kV s/m, magnets over the whole length, kV/m)")
    print("  re-trimmed, against the tube pressure (J ratio 1 and 1.5): coupled range, vacuum range inside")
    for p in (1e4, 10 ** 4.5, 10 ** 4.75, PATM):
        tr = 1.0 - F0 * p / (M * _g)
        out = []
        for jr in (1.0, 1.5):
            b = stable_range(f, K, C, K0, p, "coupled", J=jr * J0, trim=tr)
            out.append(f"{b[0] / 1e3:5.1f}-{b[1] / 1e3:5.1f} {'yes' if (b[0] <= lo0 + 1e-6 and b[1] >= hi0 - 1e-6) else 'NO '}")
        print(f"   {p:9.0f} Pa   " + "    ".join(out), flush=True)


F_RATIOS = np.r_[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995,
                 1.0, 1.005, 1.01, 1.015, 1.02, 1.025, 1.03, 1.035, 1.04, 1.045, 1.05, 1.06, 1.07, 1.08, 1.1, 1.15, 1.2,
                 1.3, 1.4, 1.5, 1.75, 2.0]


def frequency_scan(level, f, K, C, K0, F0):
    """1 atm, coupled: stable Kp range against the frequency ratio of the pitch and heave modes,
    f_theta / f_z = sqrt(M rm^2 / J) (J varied, magnets over the whole length), with the magnets at their vacuum
    operating point and re-trimmed for the static lift F0. For the figure of the manuscript.
    Writes results_raw/gpu/pitch_fscan_<level>.csv."""
    from hyperloop_tube_ems.ems_coupling import g as _g
    J0 = M * L_POD ** 2 / 12
    trim = 1.0 - F0 * PATM / (M * _g)
    kp = np.arange(5e3, 65.001e3, 100.0)
    rows = []
    print(f"  1 atm, coupled, against the frequency ratio (re-trimmed: the magnets carry {100 * trim:.1f}% of the weight)")
    for fr in F_RATIOS:
        a = stable_range(f, K, C, K0, PATM, "coupled", J=J0 / fr ** 2, kp=kp)
        b = stable_range(f, K, C, K0, PATM, "coupled", J=J0 / fr ** 2, kp=kp, trim=trim)
        rows.append((fr, 1 / fr ** 2, a[0] / 1e3, a[1] / 1e3, b[0] / 1e3, b[1] / 1e3))
        print(f"   {fr:6.3f}   {a[0] / 1e3:5.1f}-{a[1] / 1e3:5.1f}    {b[0] / 1e3:5.1f}-{b[1] / 1e3:5.1f}", flush=True)
    np.savetxt(os.path.join(GPU, f"pitch_fscan_{level}.csv"), np.array(rows), delimiter=",", comments="# ",
               header="f_ratio,J_ratio,Kp_lo,Kp_hi,Kp_lo_trimmed,Kp_hi_trimmed  (1 atm, coupled heave and pitch, "
                      "Kd = 20 kV s/m, magnets over the whole length, kV/m; without air 11.9-41.0 at every ratio)")


def main(levels, scan=False):
    for level in levels:
        if not all(have(level, c) for c in ("p2_ref", "p2_heave", "p2_pitch")):
            print(f"{level}: runs not finished")
            continue
        f, K, C, K0, p, mot = identify_level(level)
        superposition_check(level, f, K, C, p, mot)
        if not np.isfinite(K0).all():
            print("  static pairs not finished: K(0) taken as K(2 Hz) + (K(2 Hz) - K(3 Hz)) 4/5 (quadratic in frequency)")
            K0 = np.where(np.isfinite(K0), K0, K[:, :, 0] + (K[:, :, 0] - K[:, :, 1]) * 4.0 / 5.0)
        if scan == "modes":
            print_modes(level, f, K, C, K0)
            continue
        if scan == "fscan":
            frequency_scan(level, f, K, C, K0, static_lift(level, p))
            continue
        if scan:
            inertia_scan(level, f, K, C, K0, static_lift(level, p))
            continue
        rows = []
        stability(level, f, K, C, K0, rows)
        with open(os.path.join(GPU, f"pitch_{level}.csv"), "w") as fh:
            fh.write("# derivatives per unit tube pressure, whole pod: f_Hz, then K and C of zz, zq, qz, qq\n")
            fh.write("f_Hz," + ",".join(f"{a}_{b}" for b in ("zz", "zq", "qz", "qq") for a in ("K", "C")) + "\n")
            fh.write("0," + ",".join(f"{K0[i, j]:.8g},nan" for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))) + "\n")
            for k, fk in enumerate(f):
                fh.write(f"{fk:g}," + ",".join(f"{K[i, j, k]:.8g},{C[i, j, k]:.8g}" for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))) + "\n")
            fh.write("# stable Kp range (kV/m) at Kd = 20 kV s/m and change of its width against no air (%)\n")
            fh.write("level,p_Pa,heave_lo,heave_hi,pitch_lo,pitch_hi,coupled_lo,coupled_hi,dW_heave_pct,dW_pitch_pct,dW_coupled_pct\n")
            for r in rows:
                fh.write(r[0] + "," + ",".join(f"{v:.6g}" for v in r[1:]) + "\n")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("scan", "modes", "fscan")]
    what = "modes" if "modes" in sys.argv[1:] else "fscan" if "fscan" in sys.argv[1:] else "scan" in sys.argv[1:]
    main(args or [l for l in ("coarse", "medium", "h05", "h035") if have(l, "p2_pitch")], scan=what)
