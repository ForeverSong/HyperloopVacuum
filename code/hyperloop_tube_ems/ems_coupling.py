"""
EMS vehicle stability with a frequency-dependent aerodynamic transfer function.

Vehicle equation (Laplace domain):  m(s) z = F_magnet,   m(s) = M s^2 - H(s),
where H(s) is the aerodynamic force per unit heave (F_aero = H z). The
previous quasi-steady model used H(s) = mu s - k_a (mu: galloping-type
negative damping, k_a: gap 'suction' stiffness, k_a < 0).

Characteristic function (as in hyperloop_shell_air_stability.py):
  chi(s) = (s + a) m(s) + [1 + G(s) m(s)] [kappa (Kp + Kd s) - k_Delta a]
with G the guideway receptance at the contact point (G = 0: rigid guideway).
"""
import numpy as np

# EMS parameters of the base papers (as in hyperloop_shell_air_stability.py)
M, Cem, Dss, Rc, g = 7650.0, 0.05, 0.015, 9.71, 9.81
kap = np.sqrt(M * g / Cem)
kD = 2 * M * g / Dss
a_c = Rc * Dss / (2 * Cem)
Kp_min = Rc * np.sqrt(M * g / Cem)


def rational_basis(s, lags):
    s = np.asarray(s, complex)
    cols = [np.ones_like(s), s, s * s] + [s / (s + b) for b in lags]
    return np.stack(cols, axis=-1)


def roger_fit(omega, H, lags, H0=None, w0=10.0):
    """Real coefficients of H(s) = A0 + A1 s + A2 s^2 + sum_j Aj s / (s + b_j),
    least-squares fit to H(i omega); H0 (static value) is added with weight w0."""
    s = 1j * np.asarray(omega, float)
    X = rational_basis(s, lags)
    y = np.asarray(H, complex)
    if H0 is not None:
        X = np.vstack([X, w0 * rational_basis(np.array([0.0 + 0.0j]), lags)])
        y = np.concatenate([y, [w0 * H0]])
    Xr = np.vstack([X.real, X.imag])
    yr = np.concatenate([y.real, y.imag])
    coef, *_ = np.linalg.lstsq(Xr, yr, rcond=None)
    return coef


def H_rational(s, coef, lags):
    return rational_basis(s, lags) @ coef


def count_unstable(KP, KD, Om, Gi, s_arc, Ga, Hi=None, Ha=None, chunk=400):
    """Number of roots of chi in the right half plane (argument principle on the
    imaginary axis s = i Om, Om >= 0, and the arc s_arc), for each (Kp, Kd)."""
    sI = 1j * Om
    Hi = np.zeros_like(sI) if Hi is None else Hi
    Ha = np.zeros_like(s_arc) if Ha is None else Ha
    mI = M * sI ** 2 - Hi
    mA = M * s_arc ** 2 - Ha
    A0i, Bi = (sI + a_c) * mI, 1 + Gi * mI
    A0a, Ba = (s_arc + a_c) * mA, 1 + Ga * mA
    kp = KP.ravel()
    kdv = KD.ravel()
    out = np.empty(kp.size)
    for i0 in range(0, kp.size, chunk):
        kp_ = kp[i0:i0 + chunk, None]
        kd_ = kdv[i0:i0 + chunk, None]
        ci = A0i[None] + Bi[None] * (kap * (kp_ + kd_ * sI[None]) - kD * a_c)
        ca = A0a[None] + Ba[None] * (kap * (kp_ + kd_ * s_arc[None]) - kD * a_c)
        du = np.unwrap(np.angle(ci), axis=1)
        du = du[:, -1] - du[:, 0]
        da = np.unwrap(np.angle(ca), axis=1)
        da = da[:, -1] - da[:, 0]
        out[i0:i0 + chunk] = (da - 2 * du) / (2 * np.pi)
    return np.round(out).reshape(KP.shape)


def d_curve(Om, Gi, Hi):
    """D-decomposition curve: (Kp, Kd) on the boundary for real frequency Om."""
    s = 1j * Om
    m = M * s ** 2 - Hi
    Psi = (kD * a_c - (s + a_c) * m / (1 + Gi * m)) / kap
    with np.errstate(divide="ignore", invalid="ignore"):
        return Psi.real, Psi.imag / Om
