"""
Steel tube as a Sanders thin cylindrical shell, for the moving-load receptance
at the crown (EMS rail position).

Per circumferential order n: u = U cos(n th), v = V sin(n th), w = W cos(n th),
all times exp(-i k x). Contents:
  * Sanders membrane + bending stiffness (Hermitian energy form, derived with sympy);
  * vacuum prestress: follower external pressure p (net, outside minus inside),
    including the axial compression of a closed-end tube;
  * smeared ring stiffeners (Baruch-Singer): ring area A, second moment I about
    the ring's own centroid, eccentricity e of the centroid (outwards positive)
    and spacing L, smeared over the shell surface; strain at the ring centroid
    eps_theta + e kappa_theta; mass smeared as well;
  * smeared support (spring kfound and dashpot cfound per metre of tube),
    acting on the n = 1 (beam) harmonic only;
  * moving-load receptance at the crown, G(s) = (1/2pi) int H(k, s) dk, by
    residues (closing in the upper half plane), vectorised over s.
Smearing assumes wavelengths much longer than the ring spacing.
"""
import numpy as np
import sympy as sp

E_S, NU, RHO_S = 210e9, 0.3, 7850.0

_k = sp.symbols("k", real=True)
_n, _R, _h, _E, _nu = sp.symbols("n R h E nu", real=True)
_I = sp.I
_Kmem = _E * _h / (1 - _nu ** 2)
_Dben = _E * _h ** 3 / (12 * (1 - _nu ** 2))
_a_x = [-_I * _k, 0, 0]
_a_th = [0, _n / _R, 1 / _R]
_a_g = [-_n / _R, -_I * _k, 0]
_b_x = [0, 0, _k ** 2]
_b_th = [0, _n / _R ** 2, _n ** 2 / _R ** 2]
_b_t = [_n / (4 * _R ** 2), -sp.Rational(3, 4) * _I * _k / _R, -_I * _k * _n / _R]
_cj = sp.conjugate
COEF = {}
for _i in range(3):
    for _j in range(3):
        _mem = (_cj(_a_x[_i]) * _a_x[_j] + _cj(_a_th[_i]) * _a_th[_j]
                + _nu * (_cj(_a_x[_i]) * _a_th[_j] + _cj(_a_th[_i]) * _a_x[_j])
                + (1 - _nu) / 2 * _cj(_a_g[_i]) * _a_g[_j])
        _ben = (_cj(_b_x[_i]) * _b_x[_j] + _cj(_b_th[_i]) * _b_th[_j]
                + _nu * (_cj(_b_x[_i]) * _b_th[_j] + _cj(_b_th[_i]) * _b_x[_j])
                + 2 * (1 - _nu) * _cj(_b_t[_i]) * _b_t[_j])
        _poly = sp.Poly(sp.expand(_Kmem * _mem + _Dben * _ben), _k)
        COEF[(_i, _j)] = [sp.lambdify((_n, _R, _h, _E, _nu), c, "numpy") for c in _poly.all_coeffs()]


def _pad(a, L):
    a = np.atleast_2d(a)
    return a if a.shape[1] == L else np.concatenate([np.zeros((a.shape[0], L - a.shape[1]), complex), a], axis=1)


def _add(*arrs):
    L = max(np.atleast_2d(x).shape[1] for x in arrs)
    N = max(np.atleast_2d(x).shape[0] for x in arrs)
    out = np.zeros((N, L), complex)
    for x in arrs:
        out = out + _pad(x, L)
    return out


def _mul(a, b):
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    N = max(a.shape[0], b.shape[0])
    la, lb = a.shape[1], b.shape[1]
    out = np.zeros((N, la + lb - 1), complex)
    for i in range(la):
        out[:, i:i + lb] += a[:, i:i + 1] * b
    return out


def _polyval(c, x):
    y = np.zeros(x.shape, complex)
    for j in range(c.shape[1]):
        y = y * x + c[:, j:j + 1]
    return y


def _roots(c):
    while np.all(np.abs(c[:, 0]) < 1e-300) and c.shape[1] > 1:
        c = c[:, 1:]
    d = c.shape[1] - 1
    Cm = np.zeros((c.shape[0], d, d), complex)
    Cm[:, 0, :] = -c[:, 1:] / c[:, :1]
    Cm[:, np.arange(1, d), np.arange(0, d - 1)] = 1.0
    return np.linalg.eigvals(Cm), c


class Tube:
    """Steel tube, radius R, wall h, optional smeared rings dict(A, I, e, L)."""

    def __init__(self, R, h, rings=None, kfound=0.0, cfound=0.0, E=E_S, nu=NU, rho=RHO_S):
        self.R, self.h, self.E, self.nu, self.rho = float(R), float(h), E, nu, rho
        self.rings = rings
        self.kfound, self.cfound = float(kfound), float(cfound)
        self.mass = rho * (h + (rings["A"] / rings["L"] if rings else 0.0))   # per unit area
        self._cache = {}

    def K_coeffs(self, nn, p=0.0, c_ax=1.0):
        """Polynomial coefficients in k (highest first): elastic, prestress, foundation."""
        R, h, E, nu = self.R, self.h, self.E, self.nu
        Kc = [[np.array([complex(f(nn, R, h, E, nu)) for f in COEF[(i, j)]]) for j in range(3)]
              for i in range(3)]
        if self.rings:
            A, Ir, e, L = (self.rings[q] for q in ("A", "I", "e", "L"))
            if self.rings.get("eff_width"):
                # lower-bound variant: only the effective shell width L_e = 1.56 sqrt(R h)
                # acts with the ring; emulated by reducing the eccentricity so that the
                # composite moment A e^2 A_s / (A_s + A) uses A_s = L_e h instead of L h
                Le = min(L, 1.56 * np.sqrt(R * h))
                f_e = (Le * h / (Le * h + A)) / (L * h / (L * h + A))
                e = e * np.sqrt(f_e)
            c = np.array([0.0, nn / R + e * nn / R ** 2, 1 / R + e * nn ** 2 / R ** 2])
            d = np.array([0.0, nn / R ** 2, nn ** 2 / R ** 2])
            for i in range(3):
                for j in range(3):
                    Kc[i][j] = Kc[i][j].copy()
                    Kc[i][j][-1] += E * A / L * c[i] * c[j] + E * Ir / L * d[i] * d[j]
        Kp = [[np.zeros(1, complex) for _ in range(3)] for _ in range(3)]
        Kp[2][2] = np.array([-c_ax * p * R / 2, 0, p / R * (1 - nn ** 2)], dtype=complex)
        Kf = [[np.zeros(1, complex) for _ in range(3)] for _ in range(3)]
        if nn == 1 and self.kfound:
            kf = self.kfound / (4 * np.pi * R)
            Kf[1][1] = np.array([kf], complex); Kf[2][2] = np.array([kf], complex)
            Kf[1][2] = np.array([-kf], complex); Kf[2][1] = np.array([-kf], complex)
        return Kc, Kp, Kf

    def Kmat(self, nn, kk, p=0.0):
        Kc, Kp, Kf = self.K_coeffs(nn, p)
        kk = np.atleast_1d(kk)
        Km = np.zeros(kk.shape + (3, 3), complex)
        for i in range(3):
            for j in range(3):
                Km[..., i, j] = np.polyval(Kc[i][j], kk) + np.polyval(Kp[i][j], kk) + np.polyval(Kf[i][j], kk)
        if nn == 0:
            Km = Km[..., [0, 2]][..., [0, 2], :]
        return Km

    def branches(self, nn, kk, p=0.0):
        Km = self.Kmat(nn, kk, p)
        ev = np.linalg.eigvalsh(0.5 * (Km + np.conj(np.swapaxes(Km, -1, -2))))
        w2 = ev / self.mass
        return np.sqrt(np.clip(w2, 0, None)), w2

    def crit_speed(self, nn, p=0.0, nbr=2,
                   kgrid=np.concatenate([np.linspace(1e-3, 0.05, 200), np.geomspace(0.05, 30, 3000)])):
        w, _ = self.branches(nn, kgrid, p)
        c = w[:, :nbr] / kgrid[:, None]
        j = np.unravel_index(np.nanargmin(c), c.shape)
        return c[j], kgrid[j[0]], w[j] / (2 * np.pi)

    def buckling_pressure(self, nn, kgrid=np.geomspace(1e-4, 30, 4000)):
        """Lowest net external pressure making K(k) singular for order n (min over k)."""
        Kc, Kp1, Kf = self.K_coeffs(nn, p=1.0)
        best = np.inf
        Km = self.Kmat(nn, kgrid, 0.0)
        Kp = np.zeros_like(Km)
        dp = np.polyval(Kp1[2][2], kgrid)
        if nn == 0:
            Kp[..., 1, 1] = dp
        else:
            Kp[..., 2, 2] = dp
        for i in range(len(kgrid)):
            # generalised eigenproblem K x = -p Kp x: smallest positive p
            A, B = Km[i].real, -Kp[i].real
            if np.allclose(B, 0):
                continue
            ev = np.linalg.eigvals(np.linalg.solve(A, B)) if np.linalg.cond(A) < 1e14 else []
            ev = np.real(ev[np.abs(np.imag(ev)) < 1e-9 * np.abs(ev).max()]) if len(ev) else []
            ev = [1 / v for v in ev if v > 0]
            if ev:
                best = min(best, min(ev))
        return best

    def _lam_coeffs(self, nn, p):
        key = (nn, p)
        if key not in self._cache:
            Kc, Kp, Kf = self.K_coeffs(nn, p)
            R = self.R

            def resc(c):
                c = np.asarray(c, complex)
                m = np.arange(len(c) - 1, -1, -1)
                return c / R ** m
            self._cache[key] = ([[resc(Kc[i][j]) for j in range(3)] for i in range(3)],
                                [[resc(Kp[i][j]) for j in range(3)] for i in range(3)],
                                [[resc(Kf[i][j]) for j in range(3)] for i in range(3)])
        return self._cache[key]

    def H33_int(self, nn, s_arr, V, p, zeta):
        """(1/2 pi) * integral over real k of the radial receptance of order n."""
        s_arr = np.asarray(s_arr, complex)
        N = len(s_arr)
        R = self.R
        Kc, Kp, Kf = self._lam_coeffs(nn, p)
        D1 = np.stack([np.full(N, 1j * V / R), s_arr], axis=1)
        damp = np.stack([np.full(N, 1j * zeta * V / R), 1 + zeta * s_arr], axis=1)
        D2 = _mul(D1, D1)
        idx = [0, 2] if nn == 0 else [0, 1, 2]
        A = {}
        for i in idx:
            for j in idx:
                e = _add(_mul(Kc[i][j][None, :], damp), Kp[i][j][None, :], Kf[i][j][None, :])
                if nn == 1 and self.cfound and (i, j) in [(1, 1), (2, 2), (1, 2), (2, 1)]:
                    e = _add(e, (self.cfound / (4 * np.pi * R) * (1 if i == j else -1)) * D1)
                if i == j:
                    e = _add(e, self.mass * D2)
                A[(i, j)] = e
        if nn == 0:
            det = _add(_mul(A[(0, 0)], A[(2, 2)]), -_mul(A[(0, 2)], A[(2, 0)]))
            cof = A[(0, 0)]
        else:
            m11 = _add(_mul(A[(1, 1)], A[(2, 2)]), -_mul(A[(1, 2)], A[(2, 1)]))
            m12 = _add(_mul(A[(1, 0)], A[(2, 2)]), -_mul(A[(1, 2)], A[(2, 0)]))
            m13 = _add(_mul(A[(1, 0)], A[(2, 1)]), -_mul(A[(1, 1)], A[(2, 0)]))
            det = _add(_mul(A[(0, 0)], m11), -_mul(A[(0, 1)], m12), _mul(A[(0, 2)], m13))
            cof = _add(_mul(A[(0, 0)], A[(1, 1)]), -_mul(A[(0, 1)], A[(1, 0)]))
        rts, det = _roots(det)
        ddet = det[:, :-1] * np.arange(det.shape[1] - 1, 0, -1)[None, :]
        res = _polyval(cof, rts) / _polyval(ddet, rts)
        res = np.where(rts.imag > 0, res, 0.0)
        return 1j * res.sum(axis=1) / R

    def G_crown(self, s_arr, V, p, zeta=1e-4, Nn=30, b=0.30):
        """Receptance at the crown for a load spread over arc width b, moving at V."""
        th0 = b / (2 * self.R)
        tot = np.zeros(len(np.atleast_1d(s_arr)), complex)
        for nn in range(Nn + 1):
            eps = 1.0 if nn == 0 else 2.0
            sinc = 1.0 if nn == 0 else np.sin(nn * th0) / (nn * th0)
            tot += eps * sinc / (2 * np.pi * self.R) * self.H33_int(nn, s_arr, V, p, zeta)
        return tot
