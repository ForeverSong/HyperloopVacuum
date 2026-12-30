#!/usr/bin/env python3
"""
post3d.py -- forces and probes of the 3D tube-air runs, compared with the ROM.

  python3 post3d.py summary CASE [CASE ...]
        force history, shock position and speed, pressure ahead of the nose,
        cost per cell and time step
  python3 post3d.py static --plus CASE --minus CASE [--zero CASE] [--csv out.csv]
        static heave stiffness K = -(F(+zs) - F(-zs)) / (2 zs), window means
  python3 post3d.py dynamic --osc CASE --ref CASE [--csv out.csv]
        K(omega), C(omega) with the ROM's identify() (F = H z, K = -Re H, C = -Im H / omega)

Each case directory holds case.json, written by make_case.py. Forces are for
the full pod (the half-domain force times 2). Only numpy is needed.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

import numpy as np

# ROM values (tables/aero_static_stiffness.csv, aero_dynamic_derivatives.csv;
# R = 1.1554 m, beta = 0.5, e0 = 0.138 m, 300 m/s, 293.15 K, 'full' cross-flow)
ROM = {
    "euler": dict(K_over_p=-4.412836, F0_over_p=0.489449, p_front=2.026465),
    "laminar": dict(K_over_p=-4.430377, F0_over_p=0.490316, p_front=2.058902),   # viscous, 100 Pa
}
ROM_DYN_EULER = {  # f_Hz: (K/p [m], C/p [m s]), inviscid full
    2.0: (-4.729529, 0.043081), 3.0: (-4.878690, 0.047748), 5.0: (-5.822684, 0.049570),
    7.0: (-7.149166, 0.050940), 10.0: (-10.023696, 0.052526), 14.0: (-15.719496, 0.055550),
    20.0: (-29.278353, 0.064276), 28.0: (-58.427679, 0.090574), 40.0: (-153.157588, 0.179298),
}
ROM_DYN_LAM100 = {  # viscous full p = 100
    2.0: (-4.705443, 0.059286), 3.0: (-4.931089, 0.060214), 5.0: (-5.798280, 0.060006),
    7.0: (-7.120560, 0.059046), 10.0: (-10.070335, 0.057664), 14.0: (-16.075873, 0.058098),
    20.0: (-30.386882, 0.065209), 28.0: (-62.268594, 0.087579), 40.0: (-168.770928, 0.202369),
}

_num = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def meta(case):
    with open(os.path.join(case, "case.json")) as f:
        return json.load(f)


def _read_series(files):
    """Rows of numbers from OpenFOAM .dat files (parentheses ignored), sorted by time,
    duplicates from restarts removed (later file wins)."""
    rows = {}
    for fn in sorted(files, key=lambda s: float(os.path.basename(os.path.dirname(s)) or 0)):
        with open(fn) as f:
            for line in f:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                vals = [float(v) for v in _num.findall(line)]
                if vals:
                    rows[vals[0]] = vals
    if not rows:
        raise FileNotFoundError(f"no data in {files}")
    t = np.array(sorted(rows))
    n = min(len(rows[k]) for k in t)
    return t, np.array([rows[k][:n] for k in t])


def forces(case):
    """Time, vertical force and axial force on the whole pod [N].

    force.dat (OpenFOAM v1806 and later): time, total (3), pressure (3), viscous (3).
    forces.dat (older): time, pressure (3), viscous (3), porous (3), ..."""
    fac = meta(case).get("force_factor", 2.0)
    files = glob.glob(os.path.join(case, "postProcessing", "forces", "*", "force.dat"))
    if files:
        t, a = _read_series(files)
        return t, fac * a[:, 3], fac * a[:, 1]
    files = glob.glob(os.path.join(case, "postProcessing", "forces", "*", "forces.dat"))
    t, a = _read_series(files)
    return t, fac * (a[:, 3] + a[:, 6]), fac * (a[:, 1] + a[:, 4])


def probes(case, field="p"):
    """Time, values (n_t x n_probes) and probe locations (n_probes x 3) as written.

    OpenFOAM leaves out probes that it cannot find in the mesh, so callers select
    probes by location, not by position in the input list."""
    files = glob.glob(os.path.join(case, "postProcessing", "probes", "*", field))
    t, a = _read_series(files)
    locs = []
    with open(sorted(files)[0]) as f:
        for line in f:
            if not line.startswith("#"):
                break
            m = re.match(r"#\s*Probe\s+\d+\s*\(([^)]*)\)", line)
            if m:
                locs.append([float(v) for v in m.group(1).split()])
    locs = np.array(locs)
    return t, a[:, 1:1 + len(locs)], locs


def window(t, y, t0, t1):
    m = (t >= t0) & (t <= t1)
    if m.sum() < 4:
        raise ValueError(f"fewer than 4 samples in [{t0}, {t1}] (run ends at {t[-1]:.4f} s)")
    tm, ym = t[m], y[m]
    half = tm < 0.5 * (t0 + t1)
    return float(ym.mean()), float(ym[~half].mean() - ym[half].mean())


def shock(case):
    """Shock position x_s(t) from the axis probes and its speed relative to the pod."""
    md = meta(case)
    t, P, L = probes(case)
    sel = (np.abs(L[:, 1] - 0.05) < 1e-6) & (np.abs(L[:, 2]) < 1e-6) & (L[:, 0] < -1.5)
    order = np.argsort(-L[sel, 0])                 # from the nose outwards
    xs = L[sel, 0][order]
    P = P[:, sel][:, order]
    n = len(xs)
    p1, p2 = md["p"], md["state2"]["p"]
    thr = 0.5 * (p1 + p2)
    above = P > thr
    # most upstream probe that has been reached by the shock
    idx = np.where(above.any(axis=1), n - 1 - np.argmax(above[:, ::-1], axis=1), -1)
    x_s = np.where(idx >= 0, xs[np.clip(idx, 0, n - 1)], np.nan)
    ok = np.isfinite(x_s) & (t > 0.3 * t[-1])
    speed = float(-np.polyfit(t[ok], x_s[ok], 1)[0]) if ok.sum() > 5 else float("nan")
    return t, x_s, speed


def nose_pressure(case):
    """Mean pressure over the cross-section x = -1 m (equal-area probe rings) / tube pressure."""
    md = meta(case)
    t, P, L = probes(case)
    sel = np.abs(L[:, 0] + 1.0) < 1e-6
    return t, P[:, sel].mean(axis=1) / md["p"]


def cost(case):
    """Steps, wall time and core-microseconds per cell and step from the solver log."""
    md = meta(case)
    logs = sorted(glob.glob(os.path.join(case, "log.rhoCentral*")))
    if not logs:
        return {}
    txt = open(logs[-1]).read()
    steps = len(re.findall(r"^Time = ", txt, flags=re.M))
    ex = re.findall(r"ExecutionTime = ([\d.eE+-]+) s", txt)
    owner = os.path.join(case, "constant", "polyMesh", "owner")
    ncell = None
    if os.path.exists(owner):
        with open(owner, "rb") as f:
            head = f.read(2000).decode("latin-1")
        m = re.search(r"nCells:\s*(\d+)", head)
        ncell = int(m.group(1)) if m else None
    m = re.search(r"^nProcs\s*:\s*(\d+)", txt[:5000], flags=re.M)      # ranks actually used
    nproc = int(m.group(1)) if m else (1 if "-parallel" not in txt[:5000] else md.get("nprocs", 1))
    out = dict(steps=steps, wall_s=float(ex[-1]) if ex else float("nan"), cells=ncell, np=nproc)
    if steps and ncell and ex:
        out["core_us_per_cell_step"] = 1e6 * out["wall_s"] * out["np"] / (steps * ncell)
    return out


def summary(case):
    md = meta(case)
    t, Fz, Fx = forces(case)
    t0, t1 = md["t_avg"]
    p = md["p"]
    lines = [f"case {case}: {md['physics']}, p = {p:g} Pa, zs = {md['zs']*1e3:+.2f} mm, "
             f"motion = {md['motion']['kind'] if md['motion'] else 'none'}{' (ref)' if md.get('ref') else ''}",
             f"  last time {t[-1]:.4f} s of {md['t_end']} s"]
    try:
        Fm, drift = window(t, Fz, t0, min(t1, t[-1]))
        Dm, _ = window(t, Fx, t0, min(t1, t[-1]))
        lines.append(f"  Fz mean [{t0:.2f}, {min(t1, t[-1]):.2f}] s = {Fm:.5g} N  (Fz/p = {Fm/p:.5g} m^2, "
                     f"drift {drift/p:+.2e} m^2; ROM F0/p = {ROM[md['physics']]['F0_over_p']:.4f} at zs = 0)")
        lines.append(f"  drag {Dm:.5g} N (drag/p = {Dm/p:.5g} m^2)")
    except ValueError as e:
        lines.append(f"  {e}")
    try:
        ts, xs, us = shock(case)
        lines.append(f"  shock at x = {xs[-1]:.1f} m, speed relative to pod {us:.1f} m/s "
                     f"(1D theory {md['leaky_piston']['Us_rel']:.1f} m/s)")
        tn, pn = nose_pressure(case)
        m = tn >= t0
        if m.any():
            lines.append(f"  pressure at x = -1 m: p/p_tube = {pn[m].mean():.4f} "
                         f"(ROM {ROM[md['physics']]['p_front']:.4f}, 1D theory {md['leaky_piston']['p21']:.4f})")
    except (FileNotFoundError, ValueError) as e:
        lines.append(f"  probes: {e}")
    c = cost(case)
    if c.get("core_us_per_cell_step"):
        lines.append(f"  cost: {c['steps']} steps, {c['cells']} cells, {c['wall_s']:.0f} s wall on {c['np']} "
                     f"ranks = {c['core_us_per_cell_step']:.2f} core-us per cell and step")
    return "\n".join(lines)


def rom_window(t0, t1, col="K_over_p_leaky"):
    """ROM value averaged over the same time window, from rom_reference_Kt.csv (inviscid,
    same initial state as the 3D cases). The ROM's K wanders by about 1 % until ~0.5 s,
    so 3D and ROM are compared over one window."""
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rom_reference_Kt.csv")
    if not os.path.exists(fn):
        return None
    with open(fn) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    hdr = lines[0].strip().split(",")
    d = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]])
    m = (d[:, 0] >= t0) & (d[:, 0] <= t1)
    return float(d[m, hdr.index(col)].mean()) if m.any() else None


def static(plus, minus, zero=None):
    mp, mm = meta(plus), meta(minus)
    assert mp["physics"] == mm["physics"] and mp["p"] == mm["p"], "pair must share physics and pressure"
    t0, t1 = mp["t_avg"]
    tp, Fp, _ = forces(plus)
    tm, Fm, _ = forces(minus)
    t1 = min(t1, tp[-1], tm[-1])
    Fpm, dp = window(tp, Fp, t0, t1)
    Fmm, dm = window(tm, Fm, t0, t1)
    dz = mp["zs"] - mm["zs"]
    K = -(Fpm - Fmm) / dz
    p = mp["p"]
    rom = ROM[mp["physics"]]["K_over_p"]
    if mp["physics"] == "euler":
        rw = rom_window(t0, t1)
        rom = rw if rw is not None else rom
    row = dict(physics=mp["physics"], p_Pa=p, level=mp["mesh"]["level"], h_gap_m=mp["mesh"]["h_gap"],
               window=f"{t0:.3f}-{t1:.3f}", F_plus_N=Fpm, F_minus_N=Fmm, K_N_per_m=K, K_over_p_m=K / p,
               K_over_p_ROM_m=rom, ratio_3D_to_ROM=(K / p) / rom,
               drift_K_rel=abs((dp - dm) / dz) / max(abs(K), 1e-30))
    if zero:
        tz, Fz0, _ = forces(zero)
        row["F0_over_p_m2"] = window(tz, Fz0, t0, min(t1, tz[-1]))[0] / p
        row["F0_over_p_ROM_m2"] = ROM[mp["physics"]]["F0_over_p"]
    return row


def identify(t, F, F_ref, z, freqs, t_fit):
    """Same as hyperloop_tube_ems.aero_rom.identify."""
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


def motion_z(mot, t):
    t = np.asarray(t, float)
    tau = t - mot["t0"]
    win = np.where(tau <= 0, 0.0, np.where(tau < mot["ramp"],
                                           0.5 * (1 - np.cos(np.pi * np.clip(tau, 0, None) / mot["ramp"])), 1.0))
    s = np.zeros_like(t)
    for f, a, ph in zip(mot["freqs"], mot["amps"], mot["phases"]):
        s += a * np.sin(2 * np.pi * f * tau + ph)
    return win * s


def dynamic(osc, ref, t_fit=None):
    mo, mr = meta(osc), meta(ref)
    mot = mo["motion"]
    to, Fo, _ = forces(osc)
    tr, Fr, _ = forces(ref)
    t_end = min(to[-1], tr[-1])
    if t_fit is None:
        start = mot["t0"] + mot["ramp"]
        if mot["kind"] == "multisine":
            t_fit = (start, start + 1.0)
        else:
            per = 1.0 / mot["freqs"][0]
            n = int((t_end - start) / per)
            t_fit = (start, start + n * per)
    if t_fit[1] > t_end + 1e-9:
        raise ValueError(f"fit window ends at {t_fit[1]:.3f} s but the runs end at {t_end:.3f} s")
    Fr_on_o = np.interp(to, tr, Fr)
    z = motion_z(mot, to)
    H = identify(to, Fo, Fr_on_o, z, mot["freqs"], t_fit)
    p = mo["p"]
    rom = ROM_DYN_EULER if mo["physics"] == "euler" else ROM_DYN_LAM100
    rows = []
    for f, h in zip(mot["freqs"], H):
        w = 2 * np.pi * f
        K, C = -h.real, -h.imag / w
        rK, rC = rom.get(float(f), (np.nan, np.nan))
        rows.append(dict(f_Hz=f, K_over_p_m=K / p, C_over_p_ms=C / p, K_over_p_ROM=rK, C_over_p_ROM=rC,
                         t_fit=f"{t_fit[0]:.3f}-{t_fit[1]:.3f}"))
    return rows


def _csv(rows, path):
    keys = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.8g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary"); s.add_argument("cases", nargs="+")
    st = sub.add_parser("static")
    st.add_argument("--plus", required=True); st.add_argument("--minus", required=True)
    st.add_argument("--zero"); st.add_argument("--csv")
    d = sub.add_parser("dynamic")
    d.add_argument("--osc", required=True); d.add_argument("--ref", required=True); d.add_argument("--csv")
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        for c in a.cases:
            print(summary(c))
    elif a.cmd == "static":
        row = static(a.plus, a.minus, a.zero)
        for k, v in row.items():
            print(f"  {k:18s} {v:.6g}" if isinstance(v, float) else f"  {k:18s} {v}")
        if a.csv:
            _csv([row], a.csv)
    else:
        rows = dynamic(a.osc, a.ref)
        print(f"{'f [Hz]':>7s} {'K/p 3D':>10s} {'K/p ROM':>10s} {'C/p 3D':>10s} {'C/p ROM':>10s}")
        for r in rows:
            print(f"{r['f_Hz']:7.1f} {r['K_over_p_m']:10.4f} {r['K_over_p_ROM']:10.4f} "
                  f"{r['C_over_p_ms']:10.5f} {r['C_over_p_ROM']:10.5f}")
        if a.csv:
            _csv(rows, a.csv)


if __name__ == "__main__":
    main()
