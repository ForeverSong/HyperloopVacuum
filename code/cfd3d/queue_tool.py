#!/usr/bin/env python3
"""
queue_tool.py -- helper of 6_queue.sh: read queue.txt, report progress, collect results.

  python3 queue_tool.py next QUEUE WORK     first run of QUEUE still to do, as one tab-separated line:
                                            name, level, physics, run|continue, make_case.py options
  python3 queue_tool.py eta CASE            progress of a running case
  python3 queue_tool.py results WORK OUT    every run under WORK (~/hl3d): status, static stiffness
                                            pairs, forced-heave derivatives, summaries -> OUT

queue.txt: one run per line, "name level physics options", options from
zs= p= limiter= maxco= motion=multisine|sine ref freq= amp= tend=. Lines starting with # are
comments. The case is WORK/level/name; the mesh is WORK/level/mesh_level.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LEVELS = ("smoke", "coarse", "medium", "fine")
PHYSICS = ("euler", "laminar")
LIMITERS = ("vanLeer", "Minmod", "vanAlbada")
FLOAT_OPTS = {"zs": "--zs", "p": "--p", "maxco": "--max-co", "freq": "--freq", "amp": "--amp", "tend": "--t-end",
              "V": "--V"}
NAME = re.compile(r"^[A-Za-z0-9_]{1,40}$")


# ----------------------------------------------------------------------------- case state
def solver_log(case):
    """log.rhoCentralFoam, or log.rhoCentralDyMFoam where that solver exists (older versions)."""
    logs = glob.glob(os.path.join(case, "log.rhoCentral*Foam"))
    return max(logs, key=os.path.getmtime) if logs else None


def log_tail(case, nbytes=6000):
    fn = solver_log(case)
    if not fn:
        return ""
    with open(fn, "rb") as f:
        f.seek(max(0, os.path.getsize(fn) - nbytes))
        return f.read().decode(errors="replace")


def last_time(case):
    m = re.findall(r"^Time = (\S+)", log_tail(case), re.M)
    return float(m[-1]) if m else None


def written_times(case):
    out = []
    for d in glob.glob(os.path.join(case, "processor0", "*")):
        try:
            out.append(float(os.path.basename(d)))
        except ValueError:
            pass
    return sorted(t for t in out if t > 0)


def state(case):
    if not os.path.isdir(case):
        return "new"
    if os.path.exists(os.path.join(case, ".failed")):
        return "failed"
    if re.search(r"^End\s*$", log_tail(case), re.M):
        return "finished"
    if solver_log(case):
        return "partial"
    return "new"


# ----------------------------------------------------------------------------- queue
def parse_line(line):
    """(name, level, physics, [make_case options]) or raises ValueError."""
    f = line.split()
    if len(f) < 3:
        raise ValueError("needs at least: name level physics")
    name, level, phys, opts = f[0], f[1], f[2], f[3:]
    if not NAME.match(name):
        raise ValueError(f"name {name!r}: letters, digits and _ only")
    if level not in LEVELS:
        raise ValueError(f"level {level!r}: one of {', '.join(LEVELS)}")
    if phys not in PHYSICS:
        raise ValueError(f"physics {phys!r}: euler or laminar")
    args = []
    for o in opts:
        k, _, v = o.partition("=")
        if k in FLOAT_OPTS:
            x = float(v)
            if k == "maxco" and not 0.01 <= x <= 0.5:
                raise ValueError("maxco must be within 0.01-0.5")
            args += [FLOAT_OPTS[k], repr(x)]
        elif k == "limiter":
            if v not in LIMITERS:
                raise ValueError(f"limiter {v!r}: one of {', '.join(LIMITERS)}")
            args += ["--limiter", v]
        elif k == "motion":
            if v not in ("multisine", "sine"):
                raise ValueError("motion: multisine or sine")
            args += ["--motion", v]
        elif o == "ref":
            args += ["--ref"]
        else:
            raise ValueError(f"unknown option {o!r}")
    return name, level, phys, args


def cmd_next(queue, work):
    with open(queue) as f:
        lines = f.read().splitlines()
    for i, line in enumerate(lines, 1):
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        try:
            name, level, phys, args = parse_line(s)
        except ValueError as e:
            print(f"queue.txt line {i} skipped: {e}", file=sys.stderr)
            continue
        case = os.path.join(work, level, name)
        st = state(case)
        if st in ("finished", "failed"):
            continue
        mode = "continue" if (st == "partial" and written_times(case)) else "run"
        print("\t".join([name, level, phys, mode, " ".join(args)]))
        return


def cmd_eta(case):
    try:
        with open(os.path.join(case, "case.json")) as f:
            t_end = float(json.load(f)["t_end"])
    except (OSError, KeyError, ValueError):
        t_end = None
    tail = log_tail(case, 150000)
    # pairs (Time, ExecutionTime) of the steps in the tail: local rate, valid for continued runs too
    steps = re.findall(r"^Time = (\S+)\s*$.*?^ExecutionTime = (\S+) s", tail, re.M | re.S)
    if not steps:
        print("starting")
        return
    t = float(steps[-1][0])
    msg = f"t = {t:.4f} s" + (f" of {t_end:g} s" if t_end else "")
    if t_end and len(steps) > 20:
        (ta, ea), (tb, eb) = steps[0], steps[-1]
        ta, ea, tb, eb = float(ta), float(ea), float(tb), float(eb)
        if eb > ea and tb > ta:
            msg += f", about {(t_end - t) / ((tb - ta) / (eb - ea)) / 3600.0:.1f} h left"
    print(msg)



# ----------------------------------------------------------------------------- pod surface export
def _foam_read(fn):
    with open(fn, "rb") as f:
        data = f.read()
    hdr = data[:4000]
    fmt = "binary" if re.search(rb"format\s+binary", hdr) else "ascii"
    m = re.search(rb"FoamFile\s*\{.*?\}", data, re.S)
    return data, fmt, (m.end() if m else 0)


_LIST = re.compile(rb"(?:\s|//[^\n]*\n|/\*.*?\*/)*(\d+)\s*\(", re.S)


def _read_list(data, fmt, pos, dtype, ncomp=1):
    """Next OpenFOAM list at or after pos; returns (array, position after the list)."""
    m = _LIST.match(data, pos) or re.compile(rb"(\d+)\s*\(").search(data, pos)
    n, j = int(m.group(1)), m.end()
    if fmt == "binary":
        nb = n * ncomp * np.dtype(dtype).itemsize
        a = np.frombuffer(data[j:j + nb], dtype=dtype).copy()
        end = j + nb + 1
    else:
        if ncomp == 1:
            k = data.index(b")", j)
            a = np.array(data[j:k].split(), dtype=dtype)
            end = k + 1
        else:
            k = j
            vals = []
            for _ in range(n):
                a0 = data.index(b"(", k)
                b0 = data.index(b")", a0)
                vals.extend(data[a0 + 1:b0].split())
                k = b0 + 1
            a = np.array(vals, dtype=dtype)
            end = data.index(b")", k) + 1
    return (a.reshape(n, ncomp) if ncomp > 1 else a), end


def _read_faces(fn):
    data, fmt, pos = _foam_read(fn)
    if fmt == "binary" or b"faceCompactList" in data[:4000]:
        off, pos = _read_list(data, fmt, pos, "<i4")
        lab, _ = _read_list(data, fmt, pos, "<i4")
        return off, lab
    # ascii faceList: n( k(a b c) ... )
    m = re.compile(rb"(\d+)\s*\(").search(data, pos)
    n, j = int(m.group(1)), m.end()
    off, lab = [0], []
    for _ in range(n):
        mm = re.compile(rb"\s*(\d+)\s*\(([^)]*)\)").match(data, j)
        ids = [int(v) for v in mm.group(2).split()]
        lab.extend(ids)
        off.append(len(lab))
        j = mm.end()
    return np.array(off), np.array(lab)


def _patch_range(boundary_fn, name):
    txt = open(boundary_fn, errors="replace").read()
    m = re.search(r"\b" + re.escape(name) + r"\s*\{([^}]*)\}", txt)
    nf = int(re.search(r"nFaces\s+(\d+)", m.group(1)).group(1))
    sf = int(re.search(r"startFace\s+(\d+)", m.group(1)).group(1))
    return sf, nf


def _read_scalar_field(fn):
    data, fmt, pos = _foam_read(fn)
    k = data.index(b"internalField", pos)
    m = re.compile(rb"internalField\s+uniform\s+([-+0-9.eE]+)").match(data, k)
    if m:
        return float(m.group(1))
    a, _ = _read_list(data, fmt, data.index(b"List<scalar>", k) + len(b"List<scalar>"), "<f8")
    return a


def pod_surface(case, times):
    """Pod faces of a reconstructed case: centres, area vectors and p averaged over times."""
    pm = os.path.join(case, "constant", "polyMesh")
    data, fmt, pos = _foam_read(os.path.join(pm, "points"))
    pts, _ = _read_list(data, fmt, pos, "<f8", 3)
    off, lab = _read_faces(os.path.join(pm, "faces"))
    data, fmt, pos = _foam_read(os.path.join(pm, "owner"))
    own, _ = _read_list(data, fmt, pos, "<i4")
    sf, nf = _patch_range(os.path.join(pm, "boundary"), "pod")
    C = np.zeros((nf, 3)); S = np.zeros((nf, 3))
    for i in range(nf):
        v = pts[lab[off[sf + i]:off[sf + i + 1]]]
        c0 = v.mean(axis=0)
        a = 0.5 * np.cross(v - c0, np.roll(v, -1, axis=0) - c0).sum(axis=0)
        C[i], S[i] = c0, a
    cells = own[sf:sf + nf]
    ps = []
    for t in times:
        p = _read_scalar_field(os.path.join(case, t, "p"))
        ps.append(np.full(nf, p) if np.isscalar(p) else p[cells])
    return C, S, np.mean(ps, axis=0), np.std(ps, axis=0)


def export_surface(case, m, outdir):
    """Write <outdir>/surface_<level>_<name>.npz for a finished static case (once)."""
    level = m["mesh"].get("level", "x")
    fn = os.path.join(outdir, f"surface_{level}_{os.path.basename(case)}.npz")
    if os.path.exists(fn) and os.path.getmtime(fn) > os.path.getmtime(solver_log(case)):
        return None
    t0, t1 = m["t_avg"]
    have = written_times(case)
    times = [t for t in have if t0 - 1e-9 <= t <= t1 + 1e-9] or have[-1:]
    if not times:
        return None
    names = [os.path.basename(d) for d in glob.glob(os.path.join(case, "processor0", "*"))]
    tnames = [n for n in names if _isnum(n) and float(n) in times]
    missing = [n for n in tnames if not os.path.exists(os.path.join(case, n, "p"))]
    if missing:
        import subprocess
        with open(os.path.join(case, "log.reconstructPar.export"), "w") as lf:
            subprocess.run(["reconstructPar", "-case", case, "-time", ",".join(missing), "-fields", "(p)"],
                           stdout=lf, stderr=subprocess.STDOUT, check=False)
    C, S, p, pstd = pod_surface(case, sorted(tnames, key=float))
    os.makedirs(outdir, exist_ok=True)
    tmp = fn + ".tmp.npz"
    np.savez_compressed(tmp, centres=C.astype(np.float32), area=S.astype(np.float64), p=p, p_std=pstd,
                        times=np.array(sorted(float(t) for t in tnames)), zs=float(m["zs"]),
                        p_tube=float(m["p"]), physics=m["physics"], level=level,
                        limiter=m.get("limiter", "vanLeer"), max_co=float(m.get("max_co", 0.3)))
    os.replace(tmp, fn)
    return fn


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False

# ----------------------------------------------------------------------------- results
def cmd_results(work, out):
    import post3d as P

    cases = []
    for cj in sorted(glob.glob(os.path.join(work, "*", "*", "case.json"))):
        c = os.path.dirname(cj)
        if os.path.basename(os.path.dirname(c)) not in LEVELS:     # skip selftest/, timing runs
            continue
        if os.path.basename(c).startswith(("attempt", "check")) or "/attempt_" in c:
            continue
        try:
            with open(cj) as f:
                m = json.load(f)
        except ValueError:
            continue
        if m.get("kind") != "run":
            continue
        cases.append((c, m))

    def key(m):
        return (m["mesh"].get("level"), m["physics"], float(m["p"]), m.get("limiter", "vanLeer"),
                float(m.get("max_co", 0.3)), float(m.get("V", 300.0)), round(float(m.get("t_end") or 0.0), 3))

    L = [f"3D results, collected {time.strftime('%Y-%m-%d %H:%M')} from {work}", ""]
    L.append("== runs")
    L.append(f"{'case':28s} {'physics':8s} {'p':>6s} {'limiter':8s} {'maxCo':>5s} {'zs mm':>6s} "
             f"{'motion':10s} status")
    for c, m in cases:
        st = state(c)
        lt = last_time(c)
        extra = f" at t = {lt:.4f} s" if (lt is not None and st != "finished") else ""
        mot = (m["motion"]["kind"] + (" ref" if m.get("ref") else "")) if m.get("motion") else "-"
        L.append(f"{os.path.relpath(c, work):28s} {m['physics']:8s} {m['p']:6g} {m.get('limiter', 'vanLeer'):8s} "
                 f"{m.get('max_co', 0.3):5g} {m['zs'] * 1e3:+6.1f} {mot:10s} {st}{extra}")

    done = [(c, m) for c, m in cases if state(c) == "finished"]

    L += ["", "== static stiffness K = -dFz/dz (pairs +zs / -zs, same mesh level, physics and numerics)"]
    groups = {}
    for c, m in done:
        if m.get("motion"):
            continue
        groups.setdefault(key(m), []).append((c, m))
    any_pair = False
    for k, lst in sorted(groups.items(), key=lambda kv: str(kv[0])):
        plus = [c for c, m in lst if m["zs"] > 0]
        minus = [c for c, m in lst if m["zs"] < 0]
        zero = [c for c, m in lst if m["zs"] == 0]
        if not (plus and minus):
            continue
        any_pair = True
        try:
            r = P.static(plus[0], minus[0], zero[0] if zero else None)
            V = k[5]
            q_dyn = 0.5 * (k[2] / (287.05 * 293.15)) * V * V        # dynamic pressure of the tube gas
            if abs(V - 300.0) < 1e-6:
                L.append(f"{k[0]} {k[1]} p={k[2]:g} {k[3]} maxCo {k[4]:g}: K/p = {r['K_over_p_m']:.4f} m, "
                         f"ROM {r['K_over_p_ROM_m']:.4f} m, 3D/ROM = {r['ratio_3D_to_ROM']:.3f}, "
                         f"window {r['window']} s, drift {r['drift_K_rel']:.2%}"
                         + (f"; F0/p = {r['F0_over_p_m2']:.4f} m^2 (ROM {r['F0_over_p_ROM_m2']:.4f})"
                            if "F0_over_p_m2" in r else ""))
            else:   # the ROM reference values are for 300 m/s; compare with aero_stiffness_vs_speed.csv
                L.append(f"{k[0]} {k[1]} p={k[2]:g} {k[3]} maxCo {k[4]:g} V={V:g} m/s, t_end {k[6]:g} s: "
                         f"K/p = {r['K_over_p_m']:.4f} m, K/q = {r['K_N_per_m'] / q_dyn:.3f} m, "
                         f"window {r['window']} s, drift {r['drift_K_rel']:.2%}")
        except Exception as e:                       # noqa: BLE001
            L.append(f"{k}: {e}")
    if not any_pair:
        L.append("(no finished pair yet)")

    L += ["", "== forced heave (osc - ref): K/p [m] and C/p [m s] per frequency"]
    dyn = {}
    for c, m in done:
        if m.get("motion"):
            dyn.setdefault(key(m) + (m["motion"]["kind"],), {})["ref" if m.get("ref") else "osc"] = c
    any_dyn = False
    for k, d in dyn.items():
        if "ref" in d and "osc" in d:
            any_dyn = True
            try:
                rows = P.dynamic(d["osc"], d["ref"])
                L.append(f"{k[0]} {k[1]} {k[3]} maxCo {k[4]:g}, fit window {rows[0]['t_fit']} s")
                L.append(f"{'f [Hz]':>7s} {'K/p 3D':>10s} {'K/p ROM':>10s} {'C/p 3D':>10s} {'C/p ROM':>10s}")
                for r in rows:
                    L.append(f"{r['f_Hz']:7.1f} {r['K_over_p_m']:10.4f} {r['K_over_p_ROM']:10.4f} "
                             f"{r['C_over_p_ms']:10.5f} {r['C_over_p_ROM']:10.5f}")
            except Exception as e:                   # noqa: BLE001
                L.append(f"{k}: {e}")
    if not any_dyn:
        L.append("(no finished ref/osc pair yet)")

    L += ["", "== summaries of finished runs"]
    for c, m in done:
        try:
            L.append(P.summary(c))
        except Exception as e:                       # noqa: BLE001
            L.append(f"{c}: {e}")
    # pod-surface pressure of every finished static run, for the comparison with the ROM sectors
    expdir = os.path.join(os.path.dirname(os.path.abspath(out)), "exports")
    L += ["", "== pod-surface exports (" + expdir + ")"]
    for c, m in done:
        if m.get("motion"):
            continue
        try:
            fn = export_surface(c, m, expdir)
            L.append(f"{os.path.relpath(c, work)}: " + (f"written {os.path.basename(fn)}" if fn else "up to date"))
        except Exception as e:                       # noqa: BLE001
            L.append(f"{os.path.relpath(c, work)}: export failed: {e}")
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(tmp, out)


def main(argv):
    if len(argv) >= 3 and argv[0] == "next":
        cmd_next(argv[1], argv[2])
    elif len(argv) >= 2 and argv[0] == "eta":
        cmd_eta(argv[1])
    elif len(argv) >= 3 and argv[0] == "results":
        try:
            cmd_results(argv[1], argv[2])
        except Exception:                            # noqa: BLE001
            traceback.print_exc()
            return 1
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
