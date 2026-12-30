"""
Reduced-order model of the air around a pod moving in a tube (pod frame).

The tube cross-section is split into angular sectors about the fixed point
P0 = (0, e0), the pod's static centre (half domain 0 <= phi <= pi; the vertical
plane is a symmetry plane). In each sector the gas is described by
sector-averaged density, axial velocity u, circumferential velocity w and total
energy -- the bulk-flow description used for annular seals. Neighbouring
sectors exchange mass, momentum and energy through their radial interfaces
(circumferential flow). Walls: the pod surface (at rest in this frame, heaving
with z(t)) and the tube wall (moving axially at wall_speed, V by default).

Numerics: finite volumes, HLLC fluxes, MUSCL reconstruction (minmod) of the
primitive variables, SSP-RK2 time stepping. A batch of configurations shares
one grid and one time step. The pod geometry is expanded to second order in
the heave displacement about the static position zs.

Left out by design: radial structure inside a sector, curvature (centrifugal)
terms, heat transfer, rarefaction (Kn < 0.01 in the cases run here).
"""
from __future__ import annotations

import numpy as np

GAM = 1.4
RGAS = 287.05


def mu_sutherland(T):
    """Dynamic viscosity of air [Pa s] (Sutherland's law)."""
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


def stretched_edges(x_a, x_b, dx, x_min, x_max, growth=1.04):
    """Cell edges: uniform dx on [x_a, x_b], geometric stretching outside."""
    n = int(round((x_b - x_a) / dx))
    core = x_a + dx * np.arange(n + 1)
    left, d, x = [], dx, core[0]
    while x > x_min:
        d *= growth
        x -= d
        left.append(x)
    right, d, x = [], dx, core[-1]
    while x < x_max:
        d *= growth
        x += d
        right.append(x)
    return np.concatenate([np.array(left[::-1]), core, np.array(right)])


class PodTube:
    """Circular pod with elliptic nose and tail in a circular tube.

    R: tube radius; beta: blockage ratio (pod / tube area); e0: static upward
    offset of the pod centre; L: pod length; L_nose, L_tail: lengths of the
    elliptic nose and tail.
    """

    def __init__(self, R=1.1554, beta=0.5, e0=0.0, L=20.0, L_nose=2.5, L_tail=3.0):
        self.R, self.beta, self.e0 = float(R), float(beta), float(e0)
        self.r_p = self.R * np.sqrt(self.beta)
        self.L, self.Ln, self.Lt = float(L), float(L_nose), float(L_tail)
        self.top_gap = self.R - self.r_p - self.e0
        if self.top_gap <= 0:
            raise ValueError("pod touches the tube")

    def radius(self, x):
        x = np.asarray(x, float)
        r = np.zeros_like(x)
        Ln, Lt, L, rp = self.Ln, self.Lt, self.L, self.r_p
        m = (x > 0) & (x < Ln)
        r[m] = rp * np.sqrt(1.0 - ((Ln - x[m]) / Ln) ** 2)
        m = (x >= Ln) & (x <= L - Lt)
        r[m] = rp
        m = (x > L - Lt) & (x < L)
        r[m] = rp * np.sqrt(np.maximum(1.0 - ((x[m] - (L - Lt)) / Lt) ** 2, 0.0))
        return r

    def sectors(self, x, z, phi_e, nq=8):
        """Sector geometry at axial stations x for heave z (pod centre at e0 + z).

        Returns A (sector area), S (radial height of each sector edge),
        l_pod / l_tube (wetted pod / tube arc length per sector) and fz
        (vertical pressure force on the pod per unit length and unit
        pressure, half domain)."""
        x = np.asarray(x, float)
        r = self.radius(x)
        R, e0 = self.R, self.e0
        g, wq = np.polynomial.legendre.leggauss(nq)
        dphi = np.diff(phi_e)
        phq = 0.5 * (phi_e[:-1] + phi_e[1:])[:, None] + 0.5 * dphi[:, None] * g[None, :]

        def d_tube(ph):
            return -e0 * np.cos(ph) + np.sqrt(R * R - (e0 * np.sin(ph)) ** 2)

        def s_pod(ph, rr):
            disc = rr * rr - (z * np.sin(ph)) ** 2
            s = z * np.cos(ph) + np.sqrt(np.maximum(disc, 0.0))
            return np.where((rr > 0) & (disc > 0), np.maximum(s, 0.0), 0.0)

        dq = d_tube(phq)[:, :, None]
        sq = s_pod(phq[:, :, None], r[None, None, :])
        A = 0.25 * dphi[:, None] * np.sum(wq[None, :, None] * (dq ** 2 - sq ** 2), axis=1)
        de = d_tube(phi_e)[:, None]
        se = s_pod(phi_e[:, None], r[None, :])
        S = de - se
        sin_e, cos_e = np.sin(phi_e)[:, None], np.cos(phi_e)[:, None]
        psi = np.where(se > 0, np.arctan2(se * sin_e, se * cos_e - z), phi_e[:, None] + 0.0 * se)
        l_pod = r[None, :] * np.diff(psi, axis=0)
        fz = -r[None, :] * np.diff(np.sin(psi), axis=0)
        alpha = np.arctan2(de * sin_e, e0 + de * cos_e)
        l_tube = R * np.diff(alpha, axis=0) * np.ones_like(A)
        return dict(A=A, S=S, l_pod=l_pod, l_tube=l_tube, fz=fz)


def _minmod(a, b):
    return np.where(a * b > 0.0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)


def muscl(q, xc, xf, axis):
    """Left/right face states from cell values with 2 ghost cells per side.

    q: values with n + 4 entries along `axis`; xc: their positions (n + 4);
    xf: face positions (n + 1). Returns (qL, qR), n + 1 entries along axis."""
    q = np.moveaxis(q, axis, -1)
    dq = np.diff(q, axis=-1) / np.diff(xc)
    s = _minmod(dq[..., :-1], dq[..., 1:])
    qL = q[..., 1:-2] + s[..., :-1] * (xf - xc[1:-2])
    qR = q[..., 2:-1] - s[..., 1:] * (xc[2:-1] - xf)
    return np.moveaxis(qL, -1, axis), np.moveaxis(qR, -1, axis)


def hllc(rL, uL, vL, pL, rR, uR, vR, pR):
    """HLLC flux per unit area; u normal, v tangential.

    Returns array (4, ...): mass, normal momentum, tangential momentum, energy."""
    cL = np.sqrt(GAM * pL / rL)
    cR = np.sqrt(GAM * pR / rR)
    EL = pL / (GAM - 1.0) + 0.5 * rL * (uL * uL + vL * vL)
    ER = pR / (GAM - 1.0) + 0.5 * rR * (uR * uR + vR * vR)
    SL = np.minimum(uL - cL, uR - cR)
    SR = np.maximum(uL + cL, uR + cR)
    dL = rL * (SL - uL)
    dR = rR * (SR - uR)
    SM = (pR - pL + uL * dL - uR * dR) / (dL - dR)
    FL = np.stack([rL * uL, rL * uL * uL + pL, rL * uL * vL, (EL + pL) * uL])
    FR = np.stack([rR * uR, rR * uR * uR + pR, rR * uR * vR, (ER + pR) * uR])
    fL = dL / (SL - SM)
    fR = dR / (SR - SM)
    UsL = np.stack([fL, fL * SM, fL * vL, fL * (EL / rL + (SM - uL) * (SM + pL / dL))])
    UsR = np.stack([fR, fR * SM, fR * vR, fR * (ER / rR + (SM - uR) * (SM + pR / dR))])
    UL = np.stack([rL, rL * uL, rL * vL, EL])
    UR = np.stack([rR, rR * uR, rR * vR, ER])
    return np.where(SL >= 0, FL,
                    np.where(SM >= 0, FL + SL * (UsL - UL),
                             np.where(SR > 0, FR + SR * (UsR - UR), FR)))


def multisine(t, t0, ramp, freqs, amps, phases):
    """Heave z(t) and dz/dt: sum of sines switched on at t0 with a cosine ramp."""
    tau = t - t0
    if tau <= 0:
        return 0.0, 0.0
    if tau < ramp:
        win = 0.5 * (1.0 - np.cos(np.pi * tau / ramp))
        dwin = 0.5 * np.pi / ramp * np.sin(np.pi * tau / ramp)
    else:
        win, dwin = 1.0, 0.0
    om = 2.0 * np.pi * np.asarray(freqs)
    arg = om * tau + np.asarray(phases)
    s = np.sum(np.asarray(amps) * np.sin(arg))
    ds = np.sum(np.asarray(amps) * om * np.cos(arg))
    return win * s, dwin * s + win * ds


class BatchSolver:
    """A batch of pod-in-tube configurations on one grid.

    Each config is a dict with keys
      geo         PodTube
      p           tube pressure [Pa]
      zs          static heave offset [m] (default 0)
      cross_flow  'full' | 'tube_only' (sectors walled off along the pod) | 'none'
      friction    bool (wall friction along the pod; default True)
      cf_const    constant skin-friction coefficient (default None: correlation)
      V           pod speed for this config (default: the solver's V)
      wall_speed  axial speed of the tube wall in the pod frame (default: the config's V)
      motion      None or dict(t0, ramp, freqs, amps, phases) for forced heave
    """

    def __init__(self, configs, nphi=8, dx=0.125, x_core=(-6.0, 26.0), x_min=-700.0,
                 x_max=300.0, growth=1.04, cfl=0.45, T_inf=293.15, V=300.0,
                 Re_tr=5e5, dz=1e-3, nq=8):
        self.cfg = list(configs)
        self.B = B = len(self.cfg)
        self.nphi = nphi
        self.V, self.T_inf, self.cfl, self.Re_tr = float(V), float(T_inf), float(cfl), float(Re_tr)
        xe = stretched_edges(x_core[0], x_core[1], dx, x_min, x_max, growth)
        self.xe, self.xc, self.dx = xe, 0.5 * (xe[1:] + xe[:-1]), np.diff(xe)
        self.nx = nx = len(self.xc)
        d0, d1 = self.dx[0], self.dx[-1]
        self.xce = np.concatenate([[self.xc[0] - 2 * d0, self.xc[0] - d0], self.xc,
                                   [self.xc[-1] + d1, self.xc[-1] + 2 * d1]])
        self.phi_e = np.linspace(0.0, np.pi, nphi + 1)
        self.kc = np.arange(-2, nphi + 2, dtype=float)
        self.kf = np.arange(0, nphi + 1, dtype=float) - 0.5

        keys = ("A", "S", "l_pod", "l_tube", "fz")
        G0 = {k: [] for k in keys + ("Af",)}
        G1 = {k: [] for k in keys + ("Af",)}
        G2 = {k: [] for k in keys + ("Af",)}
        radii = []
        for c in self.cfg:
            geo, zs = c["geo"], float(c.get("zs", 0.0))
            gc = [geo.sectors(self.xc, zs + s * dz, self.phi_e, nq) for s in (-1, 0, 1)]
            gf = [geo.sectors(self.xe, zs + s * dz, self.phi_e, nq)["A"] for s in (-1, 0, 1)]
            for k in keys:
                m, o, p = gc[0][k], gc[1][k], gc[2][k]
                G0[k].append(o)
                G1[k].append((p - m) / (2 * dz))
                G2[k].append((p - 2 * o + m) / dz ** 2)
            G0["Af"].append(gf[1])
            G1["Af"].append((gf[2] - gf[0]) / (2 * dz))
            G2["Af"].append((gf[2] - 2 * gf[1] + gf[0]) / dz ** 2)
            radii.append(geo.radius(self.xc))
        self.G0 = {k: np.array(v) for k, v in G0.items()}
        self.G1 = {k: np.array(v) for k, v in G1.items()}
        self.G2 = {k: np.array(v) for k, v in G2.items()}
        self.r = np.array(radii)
        in_pod = self.r > 0
        self.xn = np.maximum(self.xc, 0.0)[None, None, :]

        closed = np.zeros((B, nphi + 1, nx), bool)
        for b, c in enumerate(self.cfg):
            mode = c.get("cross_flow", "full")
            if mode == "tube_only":
                closed[b, 1:-1, :] = in_pod[b][None, :]
            elif mode == "none":
                closed[b, 1:-1, :] = True
        self.closed = closed
        self.fric = (np.array([bool(c.get("friction", True)) for c in self.cfg])[:, None, None]
                     & in_pod[:, None, :])
        self.any_fric = bool(self.fric.any())
        self.cf_const = np.array([np.nan if c.get("cf_const") is None else float(c["cf_const"])
                                  for c in self.cfg])[:, None, None]
        self.Vin = np.array([float(c.get("V", V)) for c in self.cfg])[:, None, None]
        self.wall_speed = np.array([float(c.get("wall_speed", c.get("V", V))) for c in self.cfg])[:, None, None]
        self.p_inf = np.array([float(c["p"]) for c in self.cfg])[:, None, None]
        self.rho_inf = self.p_inf / (RGAS * self.T_inf)

        rho0 = np.broadcast_to(self.rho_inf, (B, nphi, nx))
        self.U = np.stack([rho0, rho0 * self.Vin, 0.0 * rho0,
                           self.p_inf / (GAM - 1.0) + 0.5 * rho0 * self.Vin ** 2]).astype(float)
        self.t = 0.0

    # ------------------------------------------------------------------ geometry
    def motion(self, t):
        z = np.zeros(self.B)
        zd = np.zeros(self.B)
        for b, c in enumerate(self.cfg):
            m = c.get("motion")
            if m:
                z[b], zd[b] = multisine(t, m["t0"], m["ramp"], m["freqs"], m["amps"], m["phases"])
        return z[:, None, None], zd[:, None, None]

    def geometry(self, t):
        z, zd = self.motion(t)
        g = {k: self.G0[k] + z * self.G1[k] + 0.5 * z * z * self.G2[k] for k in self.G0}
        dAdt = (self.G1["A"] + z * self.G2["A"]) * zd
        return g, dAdt, z[:, 0, 0], zd[:, 0, 0]

    # ------------------------------------------------------------------ physics
    def prim(self, U):
        rho = np.maximum(U[0], 1e-12)
        u = U[1] / rho
        w = U[2] / rho
        p = (GAM - 1.0) * (U[3] - 0.5 * rho * (u * u + w * w))
        p = np.maximum(p, 1e-6 * self.p_inf)
        return rho, u, w, p

    def cf(self, rho, U, mu, Dh):
        Rex = rho * U * self.xn / mu + 1.0
        ReD = rho * U * Dh / mu + 1.0
        lam = np.maximum(0.664 / np.sqrt(Rex), 24.0 / ReD)
        turb = np.maximum(0.0592 * Rex ** -0.2, 24.0 / ReD)
        c = np.minimum(np.where(Rex < self.Re_tr, lam, turb), 0.05)
        return np.where(np.isnan(self.cf_const), c, self.cf_const)

    def rhs(self, U, g, dAdt):
        B, nphi, nx = self.B, self.nphi, self.nx
        rho, u, w, p = self.prim(U)

        # ---- axial fluxes: 2 ghost cells, inflow (Dirichlet) upstream, zero gradient downstream
        def ext_x(q, q_in):
            left = np.broadcast_to(q_in, (B, nphi, 2))
            return np.concatenate([left, q, q[:, :, -1:], q[:, :, -1:]], axis=2)

        er = ext_x(rho, self.rho_inf)
        eu = ext_x(u, self.Vin)
        ew = ext_x(w, 0.0)
        ep = ext_x(p, self.p_inf)
        rL, rR = muscl(er, self.xce, self.xe, 2)
        uL, uR = muscl(eu, self.xce, self.xe, 2)
        wL, wR = muscl(ew, self.xce, self.xe, 2)
        pL, pR = muscl(ep, self.xce, self.xe, 2)
        bad = (rL <= 0) | (rR <= 0) | (pL <= 0) | (pR <= 0)
        if bad.any():
            rL = np.where(bad, er[..., 1:-2], rL); rR = np.where(bad, er[..., 2:-1], rR)
            uL = np.where(bad, eu[..., 1:-2], uL); uR = np.where(bad, eu[..., 2:-1], uR)
            wL = np.where(bad, ew[..., 1:-2], wL); wR = np.where(bad, ew[..., 2:-1], wR)
            pL = np.where(bad, ep[..., 1:-2], pL); pR = np.where(bad, ep[..., 2:-1], pR)
        Fx = hllc(rL, uL, wL, pL, rR, uR, wR, pR) * g["Af"][None]
        div = (Fx[..., 1:] - Fx[..., :-1]) / self.dx

        # ---- circumferential fluxes: symmetry planes at phi = 0 and pi
        def ext_p(q, odd):
            s = -1.0 if odd else 1.0
            return np.concatenate([s * q[:, 1::-1, :], q, s * q[:, :-3:-1, :]], axis=1)

        er, eu, ew, ep = ext_p(rho, False), ext_p(u, False), ext_p(w, True), ext_p(p, False)
        rL, rR = muscl(er, self.kc, self.kf, 1)
        uL, uR = muscl(eu, self.kc, self.kf, 1)
        wL, wR = muscl(ew, self.kc, self.kf, 1)
        pL, pR = muscl(ep, self.kc, self.kf, 1)
        bad = (rL <= 0) | (rR <= 0) | (pL <= 0) | (pR <= 0)
        if bad.any():
            rL = np.where(bad, er[:, 1:-2], rL); rR = np.where(bad, er[:, 2:-1], rR)
            uL = np.where(bad, eu[:, 1:-2], uL); uR = np.where(bad, eu[:, 2:-1], uR)
            wL = np.where(bad, ew[:, 1:-2], wL); wR = np.where(bad, ew[:, 2:-1], wR)
            pL = np.where(bad, ep[:, 1:-2], pL); pR = np.where(bad, ep[:, 2:-1], pR)
        Fp = hllc(rL, wL, uL, pL, rR, wR, uR, pR)[[0, 2, 1, 3]]
        if self.closed.any():
            z0 = np.zeros_like(pL)
            Fm = np.where(self.closed[None], np.stack([z0, z0, pL, z0]), Fp)
            Fq = np.where(self.closed[None], np.stack([z0, z0, pR, z0]), Fp)
        else:
            Fm = Fq = Fp
        S = g["S"][None]
        div = div + (Fm * S)[:, :, 1:, :] - (Fq * S)[:, :, :-1, :]

        # ---- sources: wall pressure, moving pod wall, friction
        src = np.zeros_like(U)
        src[1] = p * (g["Af"][..., 1:] - g["Af"][..., :-1]) / self.dx
        src[2] = p * (g["S"][:, 1:, :] - g["S"][:, :-1, :])
        src[3] = -p * dAdt
        if self.any_fric:
            T = p / (rho * RGAS)
            mu = mu_sutherland(T)
            lp, lt = g["l_pod"], g["l_tube"]
            Dh = 4.0 * g["A"] / np.maximum(lp + lt, 1e-12)
            Up = np.sqrt(u * u + w * w) + 1e-9
            ur = u - self.wall_speed
            Ut = np.sqrt(ur * ur + w * w) + 1e-9
            tp = 0.5 * rho * self.cf(rho, Up, mu, Dh) * Up * lp * self.fric
            tt = 0.5 * rho * self.cf(rho, Ut, mu, Dh) * Ut * lt * self.fric
            src[1] -= tp * u + tt * ur
            src[2] -= (tp + tt) * w
            src[3] -= tt * ur * self.wall_speed
        return src - div

    # ------------------------------------------------------------------ driver
    def forces(self, p, g):
        """Vertical force on the pod and pressure drag (full pod), per config."""
        Fz = 2.0 * np.sum(p * g["fz"] * self.dx, axis=(1, 2))
        Dp = -2.0 * np.sum(p * (g["Af"][..., 1:] - g["Af"][..., :-1]), axis=(1, 2))
        return Fz, Dp

    def run(self, t_end, snap_times=(), x_front=-1.0, verbose=False):
        U = self.U
        t = self.t
        g, dAdt, z, zd = self.geometry(t)
        Q = U * g["A"][None]
        i_front = int(np.searchsorted(self.xc, x_front))
        rec = {k: [] for k in ("t", "Fz", "Dp", "z", "zd", "p_front", "x_shock")}
        snaps = []
        snap_times = sorted(snap_times)
        nstep = 0
        while t < t_end - 1e-12:
            rho, u, w, p = self.prim(U)
            c = np.sqrt(GAM * p / rho)
            rate = ((np.abs(u) + c) / self.dx
                    + (np.abs(w) + c) * (g["S"][:, :-1] + g["S"][:, 1:]) / g["A"])
            dt = min(self.cfl / float(rate.max()), t_end - t)
            L0 = self.rhs(U, g, dAdt)
            Q1 = Q + dt * L0
            g1, dAdt1, z1, zd1 = self.geometry(t + dt)
            U1 = Q1 / g1["A"][None]
            L1 = self.rhs(U1, g1, dAdt1)
            Q = 0.5 * Q + 0.5 * (Q1 + dt * L1)
            U = Q / g1["A"][None]
            t += dt
            g, dAdt = g1, dAdt1
            nstep += 1
            rho, u, w, p = self.prim(U)
            Fz, Dp = self.forces(p, g)
            pm = np.sum(p * g["A"], axis=1) / np.sum(g["A"], axis=1)
            pf = pm[:, i_front]
            thr = self.p_inf[:, 0, 0] + 0.5 * (pf - self.p_inf[:, 0, 0])
            above = pm[:, :i_front] > thr[:, None]
            xs = np.where(above.any(axis=1), self.xc[np.argmax(above, axis=1)], np.nan)
            rec["t"].append(t); rec["Fz"].append(Fz); rec["Dp"].append(Dp)
            rec["z"].append(z1); rec["zd"].append(zd1); rec["p_front"].append(pf); rec["x_shock"].append(xs)
            while snap_times and t >= snap_times[0] - 1e-12:
                snap_times.pop(0)
                snaps.append(dict(t=t, rho=rho.copy(), u=u.copy(), w=w.copy(), p=p.copy(),
                                  A=g["A"].copy()))
            if verbose and nstep % 2000 == 0:
                print(f"  t = {t:.4f} s, steps = {nstep}, dt = {dt:.2e}", flush=True)
        self.U, self.t = U, t
        out = {k: np.array(v) for k, v in rec.items()}
        out["snaps"] = snaps
        out["nstep"] = nstep
        return out


def identify(t, F, F_ref, z, freqs, t_fit):
    """Complex aerodynamic transfer function H = F/z at each forcing frequency.

    Least squares fit of (F - F_ref) and z on cos/sin at each frequency plus a
    linear drift, over the window t_fit. Returns H (complex), with the
    convention F = H z, so that stiffness K = -Re H and damping C = -Im H / omega."""
    m = (t >= t_fit[0]) & (t <= t_fit[1])
    tt = t[m]
    cols = [np.ones_like(tt), tt - tt.mean()]
    for f in freqs:
        cols += [np.cos(2 * np.pi * f * tt), np.sin(2 * np.pi * f * tt)]
    X = np.stack(cols, axis=1)
    cF = np.linalg.lstsq(X, (F - F_ref)[m], rcond=None)[0]
    cz = np.linalg.lstsq(X, z[m], rcond=None)[0]
    PF = cF[2::2] - 1j * cF[3::2]
    Pz = cz[2::2] - 1j * cz[3::2]
    return PF / Pz
