"""Where the heave stiffness and damping at 8.86 Hz arise on the pod, level by level, from the runs with the
force in strips and sectors (run_sections.py; cases sec_ref and sec_sine of make_section_cases.py).

  python code/gpu/sections_levels.py [LEVEL ...]        (default: every level whose two runs are finished)
  python code/gpu/sections_levels.py LEVEL --pair=REF,SINE      (another pair with sections, e.g. the laminar
                                                                 lam_ref_mu050,lam_sine_mu050; report only)

Every time series (a bin of the pod, a bin of the tube wall, a cell of a line across the gap) is fitted as the
total force is in sine_levels.py: forced minus reference run, constant + linear trend + one sine, from 0.1 s
after the ramp to the end. K = -Re H, C = -Im H / omega, per unit tube pressure, whole pod (twice the half
model). Printed:
  totals        with the wall pressure of the solver (cell value) and with the pressure extrapolated to the
                wall; the first must repeat sine_levels.py. Force on the tube wall between the ends of the pod.
  regions       nose 0-2.5 m, throat 2.5-6 m, parallel section 6-17 m, tail 17-20 m (as Fig. 10 of the paper)
  sectors       C per sector over 2.5-17 m against the shape cos^2(psi) / H(psi)
  levels        difference of C between two levels per region and per sector, against the wall term
                (gamma / a) (h_s / 2) cos^2(psi) / H of wall_term_scaling.py
  lines         out-of-phase and in-phase pressure per unit heave velocity and heave across the gap
Writes results_raw/gpu/sections_<level>.csv (strips) and sections_summary.csv.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import compare_dynamic as cdyn                   # noqa: E402

GPU = os.path.join(ROOT, "results_raw", "gpu")
LEVELS = ("coarse", "medium", "h05", "h035")
WALL_LEVELS = ("cw1", "cw2", "cw3")              # coarse with thinner cells on the pod (make_wall_level.sh)
REGIONS = (("nose", 0.0, 2.5), ("throat", 2.5, 6.0), ("parallel", 6.0, 17.0), ("tail", 17.0, 20.0))
GAM, A_SOUND = 1.4, 343.2


def done(level):
    return all(os.path.exists(os.path.join(GPU, level, c, "run.json")) for c in ("sec_ref", "sec_sine"))


def interp_cols(t_new, t_old, Y):
    Y2 = Y.reshape(len(t_old), -1)
    out = np.empty((len(t_new), Y2.shape[1]))
    for j in range(Y2.shape[1]):
        out[:, j] = np.interp(t_new, t_old, Y2[:, j])
    return out.reshape((len(t_new),) + Y.shape[1:])


def transfer(t, D, z, f, t_fit):
    """Complex amplitude ratio D / z at frequency f for every column of D (first axis: time)."""
    m = (t >= t_fit[0]) & (t <= t_fit[1])
    tt = t[m]
    X = np.stack([np.ones_like(tt), tt - tt.mean(), np.cos(2 * np.pi * f * tt), np.sin(2 * np.pi * f * tt)], 1)
    cz = np.linalg.lstsq(X, z[m], rcond=None)[0]
    D2 = D[m].reshape(m.sum(), -1)
    cF = np.linalg.lstsq(X, D2, rcond=None)[0]
    H = (cF[2] - 1j * cF[3]) / (cz[2] - 1j * cz[3])
    return H.reshape(D.shape[1:])


def level(lv, skip=0.10, pair=("sec_ref", "sec_sine")):
    md = json.load(open(os.path.join(HERE, "ref", lv, pair[1], "case.json")))
    mot, p = md["motion"], md["p"]
    s = np.load(os.path.join(GPU, lv, pair[1], "sections.npz"))
    r = np.load(os.path.join(GPU, lv, pair[0], "sections.npz"))
    t = s["t"]
    f = mot["freqs"][0]
    w = 2 * np.pi * f
    z = cdyn.motion_z(mot, t)
    win = (mot["t0"] + mot["ramp"] + skip, min(t[-1], r["t"][-1]))
    # levels of make_wall_level.sh: the cells next to the pod are split `passes` times at `fraction`
    wl = md["mesh"].get("wall_layers")
    h_s = float(s["h_s"]) * (wl["fraction"] ** wl["passes"] if wl else 1.0)
    name = lv if pair == ("sec_ref", "sec_sine") else f"{lv}_{pair[1]}"
    out = dict(level=name, f=f, p=p, x_edges=s["x_edges"], ns=int(s["n_sectors"]), h_s=h_s, e0=float(s["e0"]),
               r_pod=float(s["r_pod"]), R=float(s["R"]), area_z=s["area_z"], window=win, base=wl["of"] if wl else lv)
    for key in ("pod_cell", "pod_ext", "tube", "total_cell", "total_ext"):
        H = transfer(t, s[key] - interp_cols(t, r["t"], r[key]), z, f, win)
        out["K_" + key] = -cdyn.FAC * H.real / p
        out["C_" + key] = -cdyn.FAC * H.imag / w / p
    Hp = transfer(t, s["line_p"] - interp_cols(t, r["t"], r["line_p"]), z, f, win)
    out["line_K"], out["line_C"] = -Hp.real / p, -Hp.imag / w / p      # pressure per unit heave and heave velocity, / p_tube
    out["line_id"], out["line_xyz"], out["x_lines"] = s["line_id"], s["line_xyz"], s["x_lines"]
    return out


def gap(psi, o):
    e0, R, rp = o["e0"], o["R"], o["r_pod"]
    return -e0 * np.cos(psi) + np.sqrt(R ** 2 - (e0 * np.sin(psi)) ** 2) - rp


def sector_shape(o):
    """Integral of cos^2(psi) / H over each sector, both halves of the pod, times the pod radius [-]."""
    ns = o["ns"]
    val = np.zeros(ns)
    for i in range(ns):
        ps = np.linspace(i * np.pi / ns, (i + 1) * np.pi / ns, 201)
        val[i] = 2 * o["r_pod"] * np.trapezoid(np.cos(ps) ** 2 / gap(ps, o), ps)
    return val


def report(o):
    xe = o["x_edges"]
    xc = 0.5 * (xe[1:] + xe[:-1])
    print(f"\n{o['level']}: f = {o['f']} Hz, fit {o['window'][0]:.2f}-{o['window'][1]:.2f} s, surface cell {o['h_s']:.4f} m")
    print(f"  totals            K/p (m)    C/p (m s)")
    print(f"  wall cell      {float(o['K_total_cell']):10.4f} {float(o['C_total_cell']):11.5f}")
    print(f"  extrapolated   {float(o['K_total_ext']):10.4f} {float(o['C_total_ext']):11.5f}")
    print(f"  tube wall      {o['K_tube'].sum():10.4f} {o['C_tube'].sum():11.5f}   (force of the gas on the tube between x = 0 and 20 m)")
    print(f"  {'region':10s} {'K cell':>9s} {'K ext':>9s} {'K tube':>9s}   {'C cell':>9s} {'C ext':>9s} {'C tube':>9s}")
    reg = {}
    for name, a, b in REGIONS:
        m = (xc > a) & (xc < b)
        reg[name] = [o[k][m].sum() for k in ("K_pod_cell", "K_pod_ext", "K_tube", "C_pod_cell", "C_pod_ext", "C_tube")]
        v = reg[name]
        print(f"  {name:10s} {v[0]:9.4f} {v[1]:9.4f} {v[2]:9.4f}   {v[3]:9.5f} {v[4]:9.5f} {v[5]:9.5f}")
    o["regions"] = reg
    m = (xc > 2.5) & (xc < 17.0)
    cs = o["C_pod_cell"][m].sum(0)
    ce = o["C_pod_ext"][m].sum(0)
    sh = sector_shape(o)
    print(f"  sectors over 2.5-17 m (psi from the top): C cell, C ext (1e-3 m s), shape r oint cos^2/H of the sector")
    for i in range(o["ns"]):
        print(f"    {180 / o['ns'] * i:5.0f}-{180 / o['ns'] * (i + 1):3.0f} deg  {1e3 * cs[i]:8.3f} {1e3 * ce[i]:8.3f}   {sh[i]:7.3f}")
    o["C_sector"], o["C_sector_ext"], o["shape"] = cs, ce, sh
    for i in range(len(o["x_lines"])):
        for j, side in enumerate(("top", "bottom")):
            sel = o["line_id"] == 2 * i + j
            zc = o["line_xyz"][sel, 2]
            od = np.argsort(zc)
            print(f"  line x = {o['x_lines'][i]:.0f} m, {side} gap, from low z to high z: pressure per heave velocity (1e-3 s/m, / p_tube): "
                  + " ".join(f"{1e3 * v:.3f}" for v in o["line_C"][sel][od]))
            print(f"  {'':34s} pressure per heave (1/m, / p_tube): " + " ".join(f"{v:.3f}" for v in o["line_K"][sel][od]))
    with open(os.path.join(GPU, f"sections_{o['level']}.csv"), "w") as fh:
        fh.write("x_m,K_cell,K_ext,K_tube,C_cell,C_ext,C_tube\n")
        for i in range(len(xc)):
            fh.write(f"{xc[i]:.4f}," + ",".join(f"{o[k][i].sum():.8g}" for k in ("K_pod_cell", "K_pod_ext", "K_tube", "C_pod_cell", "C_pod_ext", "C_tube")) + "\n")


def compare(a, b):
    """Difference of the damping between two levels (a coarser than b) against the wall term."""
    xe = a["x_edges"]
    xc = 0.5 * (xe[1:] + xe[:-1])
    dh = 0.5 * (a["h_s"] - b["h_s"])
    print(f"\n{a['level']} minus {b['level']}: C/p of the wall cell by region, and the wall term (gamma/a) d(h_s/2) L r oint cos^2/H")
    Itot = a["shape"].sum()
    for name, x0, x1 in REGIONS:
        d = a["regions"][name][3] - b["regions"][name][3]
        de = a["regions"][name][4] - b["regions"][name][4]
        pred = GAM / A_SOUND * dh * (x1 - x0) * Itot
        print(f"  {name:10s} dC cell {d:9.5f}   dC ext {de:9.5f}   wall term over this length {pred:9.5f}")
    m = (xc > 2.5) & (xc < 17.0)
    print(f"  total      dC cell {float(a['C_total_cell'] - b['C_total_cell']):9.5f}   dC ext {float(a['C_total_ext'] - b['C_total_ext']):9.5f}")
    print("  sectors over 2.5-17 m: dC cell, dC ext, wall term (1e-3 m s)")
    for i in range(a["ns"]):
        pred = GAM / A_SOUND * dh * 14.5 * a["shape"][i]
        print(f"    {180 / a['ns'] * i:5.0f}-{180 / a['ns'] * (i + 1):3.0f} deg  {1e3 * (a['C_sector'][i] - b['C_sector'][i]):8.3f} "
              f"{1e3 * (a['C_sector_ext'][i] - b['C_sector_ext'][i]):8.3f} {1e3 * pred:8.3f}")


def wall_series(res):
    """Levels that differ only in the thickness of the cells on the pod: damping against that thickness."""
    for base in sorted(set(o["base"] for o in res if o["base"] != o["level"])):
        ser = sorted((o for o in res if o["base"] == base), key=lambda o: -o["h_s"])
        if len(ser) < 2:
            continue
        print(f"\ncells on the pod only ({base} and the levels made from it): C/p (m s) at {ser[0]['f']} Hz")
        print(f"  {'level':8s} {'wall cell (mm)':>14s} {'K/p total':>10s} {'C/p total':>10s} {'nose':>9s} {'throat':>9s} {'parallel':>9s} {'tail':>9s} {'behind nose':>12s}")
        h = np.array([o["h_s"] for o in ser])
        cols = []
        for o in ser:
            r = o["regions"]
            beh = r["throat"][3] + r["parallel"][3] + r["tail"][3]
            cols.append((float(o["C_total_cell"]), r["nose"][3], r["throat"][3], r["parallel"][3], r["tail"][3], beh))
            print(f"  {o['level']:8s} {1e3 * o['h_s']:14.2f} {float(o['K_total_cell']):10.4f} " + " ".join(f"{v:9.5f}" for v in cols[-1][:5]) + f" {beh:12.5f}")
        c = np.array(cols)
        A = np.stack([np.ones_like(h), h], 1)
        co = np.linalg.lstsq(A, c, rcond=None)[0]
        print(f"  {'line, h -> 0':8s} {'0':>14s} {'':10s} " + " ".join(f"{v:9.5f}" for v in co[0, :5]) + f" {co[0, 5]:12.5f}")
        print(f"  {'slope (s)':8s} {'':14s} {'':10s} " + " ".join(f"{v:9.4f}" for v in co[1, :5]) + f" {co[1, 5]:12.4f}")
        if len(ser) >= 3:
            print("  largest deviation from the line: " + " ".join(f"{np.abs(A @ co[:, j] - c[:, j]).max():.5f}" for j in range(6)))
        wall = GAM / A_SOUND * 0.5 * 20.0 * ser[0]["shape"].sum()
        print(f"  slope of the wall term (gamma / a) (1/2) L r oint cos^2/H over the whole pod: {wall:.4f} s")


def main(levels):
    pair = next((tuple(a.split("=", 1)[1].split(",")) for a in levels if a.startswith("--pair=")), None)
    levels = [a for a in levels if not a.startswith("--")]
    if pair:                                         # another pair of runs with sections, e.g. a laminar one
        for lv in levels or ["coarse"]:
            report(level(lv, pair=pair))
        return
    levels = levels or [l for l in LEVELS + WALL_LEVELS if done(l)]
    res = []
    for lv in levels:
        o = level(lv)
        report(o)
        res.append(o)
    uni = [o for o in res if o["base"] == o["level"]]
    for a, b in zip(uni[:-1], uni[1:]):
        compare(a, b)
    if len(uni) >= 3:
        compare(uni[0], uni[-1])
    wall_series(res)
    if res:
        with open(os.path.join(GPU, "sections_summary.csv"), "w") as fh:
            fh.write("level,h_s_m,K_total_cell,C_total_cell,K_total_ext,C_total_ext,K_tube,C_tube,"
                     + ",".join(f"C_{n}_cell,C_{n}_ext" for n, _, _ in REGIONS) + "\n")
            for o in res:
                fh.write(f"{o['level']},{o['h_s']:.5f},{float(o['K_total_cell']):.8g},{float(o['C_total_cell']):.8g},"
                         f"{float(o['K_total_ext']):.8g},{float(o['C_total_ext']):.8g},{o['K_tube'].sum():.8g},{o['C_tube'].sum():.8g},"
                         + ",".join(f"{o['regions'][n][3]:.8g},{o['regions'][n][4]:.8g}" for n, _, _ in REGIONS) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
