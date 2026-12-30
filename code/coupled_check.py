"""
Two-way coupled time-domain check of the transfer-function approach.

The stability analysis of the paper inserts the air force H(s), identified from
prescribed (forced) heave, into the characteristic function chi(s) of the
vehicle. Here the reduced-order air model is instead integrated in time
together with the vehicle and its PD-controlled magnet (rigid guideway), so that
the pod moves under the air force it generates. After a small velocity kick the
heave response is fitted with damped exponentials and compared with the roots of
chi(s) obtained with the identified H(s).

Vehicle and magnet on a rigid guideway (G = 0), from chi(s) of Eq. (1):
    M z'' = F_air - F_m,   F_m = kap*Kd*z + c1*q,   q' = -a*q + z,
    c1 = kap*Kp - kD*a - kap*Kd*a,
which reproduces F_m = [kap (Kp + Kd s) - kD a] / (s + a) z.

Usage:
    python code/coupled_check.py predict     roots of chi(s) for the chosen gains
    python code/coupled_check.py run         coupled ROM runs (about 40 min)
    python code/coupled_check.py analyse     fit of the responses against the roots
"""
import os
import sys
import pickle
import numpy as np
from numpy.polynomial import polynomial as P

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hyperloop_tube_ems.aero_rom as ar          # noqa: E402
import hyperloop_tube_ems.run_batches as rb       # noqa: E402
from hyperloop_tube_ems.ems_coupling import M, kap, kD, a_c   # noqa: E402

OUT = os.path.join(ROOT, "results_raw", "coupled")
P_TUBE = 101325.0                     # largest air effect of the paper
KD = 20e3                             # V s/m, as in Table 6
KPS = (30e3, 48e3, 60e3)              # inside both ranges / stable only with air / beyond the boundary
T_KICK, V_KICK, T_END = 0.5, 0.02, 2.5
LAGS = (2 * np.pi * 4.0, 2 * np.pi * 20.0)


# ---------------------------------------------------------------- identified H(s), base case
def identified_H(p=P_TUBE):
    """Static stiffness and forced-heave transfer function of the base case (sweep run b05)."""
    S = pickle.load(open(os.path.join(ROOT, "results_raw", "sweep", "b05_static.pkl"), "rb"))
    D = pickle.load(open(os.path.join(ROOT, "results_raw", "sweep", "b05_dynamic.pkl"), "rb"))
    i = list(S["p_inf"][::2]).index(p)
    m = (S["t"] > 0.6) & (S["t"] <= 0.8)
    K0 = -(S["Fz"][m, 2 * i].mean() - S["Fz"][m, 2 * i + 1].mean()) / (2 * rb.DELTA)
    H = ar.identify(D["t"], D["Fz"][:, 2 * i + 1], D["Fz"][:, 2 * i], D["z"][:, 2 * i + 1], rb.FREQS, rb.T_FIT)
    return K0, 2 * np.pi * rb.FREQS, H


def rational_fit(K0, om, H, lags=LAGS, w0=3.0):
    """H(s) = A0 + A1 s + A2 s^2 + sum_j B_j s/(s + b_j), real coefficients; least squares in
    relative error (each frequency weighted by 1/|H|), static value with weight w0."""
    def basis(s):
        s = np.asarray(s, complex)
        return np.stack([np.ones_like(s), s, s * s] + [s / (s + b) for b in lags], axis=-1)
    wt = np.r_[1.0 / np.abs(H), w0 / abs(K0)]
    X = np.vstack([basis(1j * om), basis(np.array([0j]))]) * wt[:, None]
    y = np.concatenate([H, [-K0]]) * wt
    coef = np.linalg.lstsq(np.vstack([X.real, X.imag]), np.concatenate([y.real, y.imag]), rcond=None)[0]
    return coef, basis


def pk_root(Kp, Kd, K0, om, H, s0):
    """Oscillatory root of chi(s) by the p-k iteration: H(s) ~ -K(w) - C(w) s with K, C
    interpolated (pchip, as in the stability analysis) at w = Im s."""
    from scipy.interpolate import PchipInterpolator
    om_t = np.r_[0.0, om]
    fK = PchipInterpolator(om_t, np.r_[K0, -H.real])
    fC = PchipInterpolator(om_t, np.r_[-H.imag[0] / om[0], -H.imag / om])
    s = s0
    for _ in range(50):
        w = abs(s.imag)
        K, C = float(fK(w)), float(fC(w))
        # (s + a)(M s^2 + C s + K) + kap (Kp + Kd s) - kD a = 0
        poly = P.polyadd(P.polymul([a_c, 1.0], [K, C, M]), [kap * Kp - kD * a_c, kap * Kd])
        r = P.polyroots(poly)
        s_new = r[np.argmin(np.abs(r - s))]
        if abs(s_new - s) < 1e-10:
            break
        s = s_new
    return s


def chi_poly(Kp, Kd, coef=None, lags=LAGS):
    """Numerator polynomial of chi(s) (rigid guideway), ascending powers."""
    if coef is None:
        D = np.array([1.0]); NH = np.array([0.0])
    else:
        D = np.array([1.0])
        for b in lags:
            D = P.polymul(D, [b, 1.0])
        NH = P.polymul([coef[0], coef[1], coef[2]], D)
        for j, b in enumerate(lags):
            other = np.array([1.0])
            for k, bk in enumerate(lags):
                if k != j:
                    other = P.polymul(other, [bk, 1.0])
            NH = P.polyadd(NH, coef[3 + j] * P.polymul([0.0, 1.0], other))
    mD = P.polysub(P.polymul([0.0, 0.0, M], D), NH)             # (M s^2 - H) D
    return P.polyadd(P.polymul([a_c, 1.0], mD), P.polymul([kap * Kp - kD * a_c, kap * Kd], D))


def roots(Kp, Kd, coef=None):
    r = P.polyroots(chi_poly(Kp, Kd, coef))
    return r[np.argsort(-r.real)]


def predict():
    K0, om, H = identified_H()
    coef, basis = rational_fit(K0, om, H)
    Hf = basis(1j * om) @ coef
    print(f"p = {P_TUBE:g} Pa: K0/p = {K0 / P_TUBE:.3f} m; rational fit, max relative error "
          f"{np.max(np.abs(Hf - H) / np.abs(H)):.3%}")
    for Kp in KPS:
        for lab, c in (("no air", None), ("air H(s)", coef)):
            r = roots(Kp, KD, c)
            osc = r[r.imag > 1.0]
            print(f"Kp = {Kp / 1e3:4.0f} kV/m, {lab:8s}: " +
                  ", ".join(f"{z.real:+.3f}{z.imag:+.2f}j" for z in r[:5]) +
                  ("" if not osc.size else f"   -> oscillatory pair sigma = {osc[0].real:+.3f} 1/s, f = {osc[0].imag / 2 / np.pi:.2f} Hz"))
        s0 = roots(Kp, KD, None)
        s_pk = pk_root(Kp, KD, K0, om, H, s0[s0.imag > 1.0][0])
        print(f"                p-k iteration:  sigma = {s_pk.real:+.3f} 1/s, f = {s_pk.imag / 2 / np.pi:.3f} Hz")
    # upper boundary of the stable range by p-k (compare Table 6: 54.6 kV/m at 1 atm)
    from scipy.optimize import brentq
    s0 = roots(50e3, KD, None)
    g = lambda kp: pk_root(kp, KD, K0, om, H, roots(kp, KD, None)[roots(kp, KD, None).imag > 1.0][0]).real
    print(f"p-k upper boundary at Kd = {KD / 1e3:.0f} kV s/m: {brentq(g, 45e3, 70e3) / 1e3:.2f} kV/m")
    return coef


# ---------------------------------------------------------------- coupled ROM run
class CoupledSolver(ar.BatchSolver):
    """BatchSolver in which configs with key 'Kp' carry the vehicle equation; config 0 is the reference."""

    def __init__(self, configs, **kw):
        super().__init__(configs, **kw)
        self.cpl = np.array([("Kp" in c) for c in self.cfg])
        self.Kp = np.array([c.get("Kp", 0.0) for c in self.cfg])
        self.Kd = np.array([c.get("Kd", 0.0) for c in self.cfg])
        self.y = np.zeros((self.B, 3))        # z, z', q
        self._zz = (np.zeros(self.B), np.zeros(self.B))

    def motion(self, t):
        z, zd = self._zz
        return z[:, None, None], zd[:, None, None]

    def f(self, y, Fa):
        z, zd, q = y.T
        c1 = kap * self.Kp - kD * a_c - kap * self.Kd * a_c
        Fm = kap * self.Kd * z + c1 * q
        acc = np.where(self.cpl, (Fa - Fm) / M, 0.0)
        return np.stack([zd, acc, np.where(self.cpl, -a_c * q + z, 0.0)], axis=1)

    def run(self, t_end, t_kick=T_KICK, v_kick=V_KICK):
        U, t, y = self.U, self.t, self.y
        self._zz = (y[:, 0], y[:, 1])
        g, dAdt, _, _ = self.geometry(t)
        Q = U * g["A"][None]
        rec = {k: [] for k in ("t", "Fz", "z", "zd", "q")}
        kicked, nstep = False, 0
        while t < t_end - 1e-12:
            if not kicked and t >= t_kick:
                y[self.cpl, 1] += v_kick
                kicked = True
                self._zz = (y[:, 0], y[:, 1])
                g, dAdt, _, _ = self.geometry(t)
            rho, u, w, p = self.prim(U)
            c = np.sqrt(ar.GAM * p / rho)
            rate = ((np.abs(u) + c) / self.dx
                    + (np.abs(w) + c) * (g["S"][:, :-1] + g["S"][:, 1:]) / g["A"])
            dt = min(self.cfl / float(rate.max()), t_end - t)
            Fz0, _ = self.forces(p, g)
            # stage 1 (flow and vehicle together, SSP-RK2 as in BatchSolver.run)
            L0 = self.rhs(U, g, dAdt)
            k0 = self.f(y, Fz0 - Fz0[0])
            Q1, y1 = Q + dt * L0, y + dt * k0
            self._zz = (y1[:, 0], y1[:, 1])
            g1, dAdt1, _, _ = self.geometry(t + dt)
            U1 = Q1 / g1["A"][None]
            _, _, _, p1 = self.prim(U1)
            Fz1, _ = self.forces(p1, g1)
            L1 = self.rhs(U1, g1, dAdt1)
            k1 = self.f(y1, Fz1 - Fz1[0])
            Q = 0.5 * Q + 0.5 * (Q1 + dt * L1)
            y = 0.5 * y + 0.5 * (y1 + dt * k1)
            self._zz = (y[:, 0], y[:, 1])
            g, dAdt, _, _ = self.geometry(t + dt)
            U = Q / g["A"][None]
            t += dt
            nstep += 1
            _, _, _, p = self.prim(U)
            Fz, _ = self.forces(p, g)
            rec["t"].append(t); rec["Fz"].append(Fz); rec["z"].append(y[:, 0].copy())
            rec["zd"].append(y[:, 1].copy()); rec["q"].append(y[:, 2].copy())
            if nstep % 5000 == 0:
                print(f"  t = {t:.3f} s, z = {1e3 * y[1:, 0]} mm", flush=True)
        self.U, self.t, self.y = U, t, y
        out = {k: np.array(v) for k, v in rec.items()}
        out["nstep"] = nstep
        return out


def run():
    os.makedirs(OUT, exist_ok=True)
    geo = ar.PodTube(beta=0.5, e0=0.138)
    base = dict(geo=geo, p=P_TUBE, friction=True, cross_flow="full")
    cfgs = [dict(base)] + [dict(base, Kp=Kp, Kd=KD) for Kp in KPS]
    out = CoupledSolver(cfgs).run(T_END)
    out.update(Kp=np.array(KPS), Kd=KD, p=P_TUBE, t_kick=T_KICK, v_kick=V_KICK)
    pickle.dump(out, open(os.path.join(OUT, "coupled_1atm.pkl"), "wb"))
    print("coupled run done,", out["nstep"], "steps", flush=True)


# ---------------------------------------------------------------- comparison
def linear_response(Kp, Kd, coef, t, v_kick=V_KICK):
    """Response of the linear model with the rational H(s) to the same kick (state space)."""
    from scipy.integrate import solve_ivp
    lags = LAGS
    A0, A1, A2 = coef[:3]
    B = coef[3:]
    # air: F = A0 z + A1 z' + A2 z'' + sum_j B_j x_j,  x_j' = -b_j x_j + z'
    c1 = kap * Kp - kD * a_c - kap * Kd * a_c

    def rhs(_, s):
        z, zd, q = s[:3]
        x = s[3:]
        acc = (A0 * z + A1 * zd + B @ x - kap * Kd * z - c1 * q) / (M - A2)
        return np.r_[zd, acc, -a_c * q + z, -np.array(lags) * x + zd]
    sol = solve_ivp(rhs, (0, t[-1]), np.r_[0.0, v_kick, 0.0, 0.0, 0.0], t_eval=t, rtol=1e-9, atol=1e-12)
    return sol.y[0]


def analyse():
    K0, om, H = identified_H()
    coef, _ = rational_fit(K0, om, H)
    from scipy.optimize import least_squares
    d = pickle.load(open(os.path.join(OUT, "coupled_1atm.pkl"), "rb"))
    t = d["t"]
    m = t > d["t_kick"]
    tt = t[m] - d["t_kick"]
    w = tt >= 0.1                         # fit after the fast real roots (-25, -126 1/s) have died out
    res = []
    for j, Kp in enumerate(d["Kp"]):
        z = d["z"][m, j + 1]
        zl = linear_response(Kp, d["Kd"], coef, tt)                 # linear model with H(s)
        z0 = linear_response(Kp, d["Kd"], np.zeros(3 + len(LAGS)), tt)   # no air
        s0 = roots(Kp, d["Kd"], None)
        s_pk = pk_root(Kp, d["Kd"], K0, om, H, s0[s0.imag > 1.0][0])
        real = roots(Kp, d["Kd"], coef)
        real = real[np.abs(real.imag) < 1e-6]
        lam0 = real[np.argmax(real.real)].real

        def model(par, x=tt[w]):
            s_, w_, A, Bc, C, lam, D0 = par
            return np.exp(s_ * x) * (A * np.cos(w_ * x) + Bc * np.sin(w_ * x)) + C * np.exp(lam * x) + D0
        fit = least_squares(lambda p_: model(p_) - z[w], [s_pk.real, s_pk.imag, 0.0, 3e-4, 0.0, lam0, 0.0],
                            x_scale=[0.1, 1.0, 1e-4, 1e-4, 1e-4, 0.1, 1e-5])
        s_f, w_f = fit.x[:2]
        err = np.sqrt(np.mean((z - zl) ** 2)) / np.sqrt(np.mean(zl ** 2))
        res.append(dict(Kp=Kp, sigma_pk=s_pk.real, f_pk=s_pk.imag / 2 / np.pi, sigma_cpl=s_f,
                        f_cpl=w_f / 2 / np.pi, rms_diff=err, sigma_noair=s0[s0.imag > 1.0][0].real,
                        t=tt, z=z, z_lin=zl, z_noair=z0))
        print(f"Kp = {Kp / 1e3:.0f} kV/m: chi(s) with H(s) (p-k): sigma = {s_pk.real:+.3f} 1/s, f = {s_pk.imag / 2 / np.pi:.3f} Hz;"
              f"  coupled ROM: sigma = {s_f:+.3f} 1/s, f = {w_f / 2 / np.pi:.3f} Hz;"
              f"  no air: sigma = {s0[s0.imag > 1.0][0].real:+.3f} 1/s;  rms difference coupled vs linear {err:.2%}")
    pickle.dump(res, open(os.path.join(OUT, "coupled_1atm_analysis.pkl"), "wb"))
    return res


if __name__ == "__main__":
    {"predict": predict, "run": run, "analyse": analyse}[sys.argv[1]]()
