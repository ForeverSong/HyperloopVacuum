"""Pressure on the pod surface from the static pairs of the GPU runs, at every stored time.

  python code/gpu/surface_levels.py LEVEL [CASE_P CASE_M]      default pair: euler_zp5_long, euler_zm5_long if
                                                                finished, else euler_zp5, euler_zm5

The static runs store the cell pressures every 0.05 s (p_<t>.npy). The pressure on a pod face is that of the
cell next to it (slip wall, zero gradient). For every stored time the script gives
  - the stiffness K/p from the face-by-face difference of the +5 and -5 mm runs and its parts: nose (0-2.5 m),
    behind the throat up to the travelling front, the rest of the parallel section, tail (17-20.5 m);
  - the position of the weak shock that travels down the gap (the last steep pressure rise before the tail,
    top and bottom sector, both runs) and the pressure on either side of it.
Why: the second weak shock behind the throat is not steady. It is the starting shock of the gap flow and drifts
aft (x = 5 m at 0.5 s, 15 m at 2.15 s at 300 m/s, beta = 0.5); ahead of it the gap is slightly supersonic
(Mach 1.05, p = 1.07 p_tube), behind it subsonic (Mach 0.97, p = 1.18 p_tube). The sensitivity map of the
manuscript (Fig. 9a) and the split of the stiffness over the pod (Fig. 10) therefore depend on the time at
which they are taken, while the total stiffness does not.
Writes results_raw/gpu/<level>/surface_<case_p>.npz: per time the parts above and the front positions, and the
face data (x, psi, area, mean pressure, sensitivity, stiffness per face) averaged over the window t_avg of the
case, for the figures.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402

GPU = os.path.join(ROOT, "results_raw", "gpu")
DZ = 0.005
SECTORS = (("top", 0.0, 22.5), ("bottom", 157.5, 180.0))


def pod_faces(level, points):
    """Centres, area vectors and owner cells of the pod faces for one set of mesh points."""
    raw = foam_io.read_mesh(os.path.join(HERE, "ref", level, "mesh"), points=points)
    b = [q for q in raw["boundary"] if q["name"] == "pod"][0]
    sf, nf = b["startFace"], b["nFaces"]
    off, lab, pts = raw["face_offsets"], raw["face_labels"], raw["points"]
    C, S = np.zeros((nf, 3)), np.zeros((nf, 3))
    nv = off[sf + 1:sf + nf + 1] - off[sf:sf + nf]
    for k in np.unique(nv):
        idx = np.where(nv == k)[0]
        v = pts[lab[(off[sf + idx])[:, None] + np.arange(k)[None, :]]]
        c0 = v.mean(1)
        C[idx], S[idx] = c0, 0.5 * np.cross(v - c0[:, None], np.roll(v, -1, 1) - c0[:, None]).sum(1)
    return C, S, raw["owner"][sf:sf + nf]


def stored_times(level, case):
    d = os.path.join(GPU, level, case)
    return sorted(m.group(1) for m in (re.fullmatch(r"p_(\d+\.\d+)\.npy", n) for n in os.listdir(d)) if m)


def front(xc, prof, lo=4.4, hi=16.9, slope=0.25):
    """Last steep pressure rise between lo and hi [m]: position of the half-way pressure, pressure before and
    after (nan if there is none)."""
    w = np.where((xc >= lo) & (xc <= hi))[0]
    dp = np.gradient(prof, xc)
    steep = [i for i in w if dp[i] > slope]
    if not steep:
        return np.nan, np.nan, np.nan
    i1 = steep[-1]
    i0 = i1
    while i0 - 1 in steep:
        i0 -= 1
    a = max(i0 - 2, 0)
    b = min(i1 + 2, xc.size - 1)
    pa, pb = prof[a:i0 + 1].min(), prof[i1:b + 1].max()
    mid = 0.5 * (pa + pb)
    k = [i for i in range(a, b) if prof[i] < mid <= prof[i + 1]]
    xs = xc[k[0]] + (mid - prof[k[0]]) / (prof[k[0] + 1] - prof[k[0]]) * (xc[k[0] + 1] - xc[k[0]]) if k else np.nan
    return xs, pa, pb


def analyse(level, cp, cm, verbose=True):
    ref = os.path.join(HERE, "ref", level)
    md = json.load(open(os.path.join(ref, cp, "case.json")))
    p1, e0, h0 = md["p"], md["mesh"]["geo"]["e0"], md["mesh"]["h0"]
    Cp, Sp, cells = pod_faces(level, "points_zp5")
    Cm, Sm, _ = pod_faces(level, "points_zm5")
    x = 0.5 * (Cp[:, 0] + Cm[:, 0])
    psi = np.degrees(np.arctan2(Cp[:, 1], Cp[:, 2] - (e0 + DZ)))
    A = np.linalg.norm(Sp, axis=1)
    dx = 0.4 * h0 + 0.012                        # bins a little wider than the faces (0.5 h0 on the pod)
    xe = np.arange(2.0, 17.5001, dx)
    xc = 0.5 * (xe[1:] + xe[:-1])
    times = [t for t in stored_times(level, cp) if t in stored_times(level, cm)]
    rows, acc = [], []
    t0, t1 = md["t_avg"]
    if verbose:
        print(f"{level} {cp} / {cm}: {x.size} pod faces, {len(times)} stored times, averaging window {t0}-{t1} s")
        print("   t (s)   K/p (m): nose   2.5 m-front   front-17 m    tail    total |  travelling front, top / bottom sector (m):"
              "  +5 mm        -5 mm     | p/p_tube before, after (top, +5 mm)")
    for t in times:
        pp = np.load(os.path.join(GPU, level, cp, f"p_{t}.npy"), mmap_mode="r")[cells] / p1
        pm = np.load(os.path.join(GPU, level, cm, f"p_{t}.npy"), mmap_mode="r")[cells] / p1
        kf = -2.0 * (pp * Sp[:, 2] - pm * Sm[:, 2]) / (2 * DZ)
        fr = []
        for q in (pp, pm):
            for _, a, b in SECTORS:
                sel = (psi >= a) & (psi < b)
                prof = np.histogram(x[sel], xe, weights=(q * A)[sel])[0] / np.histogram(x[sel], xe, weights=A[sel])[0]
                fr.append(front(xc, prof))
        xf = np.nanmean([f[0] for f in fr]) if np.isfinite([f[0] for f in fr]).any() else 17.0
        xa, xb = xf - 0.7, xf + 0.7                # the strip that the front of the two runs sweeps
        parts = [kf[x < 2.5].sum(), kf[(x >= 2.5) & (x < xa)].sum(), kf[(x >= xa) & (x < min(xb, 17.0))].sum(),
                 kf[(x >= min(xb, 17.0)) & (x < 17.0)].sum(), kf[x >= 17.0].sum()]
        rows.append([float(t)] + parts + [kf.sum()] + [f[0] for f in fr] + [fr[0][1], fr[0][2]])
        if t0 - 1e-9 <= float(t) <= t1 + 1e-9:
            acc.append((pp, pm))
        if verbose:
            print(f"   {t}   {parts[0]:+13.3f} {parts[1]:+10.3f} [{parts[2]:+.3f}] {parts[3]:+9.3f} {parts[4]:+9.3f} {kf.sum():+8.3f} |"
                  f" {fr[0][0]:27.2f} / {fr[1][0]:5.2f}  {fr[2][0]:6.2f} / {fr[3][0]:5.2f} | {fr[0][1]:9.3f} {fr[0][2]:6.3f}")
    rows = np.array(rows)
    out = dict(rows=rows, cols="t, K nose, K 2.5 m to front strip, K front strip (+-0.7 m), K strip to 17 m, K tail, K total, "
                               "front top +5, bottom +5, top -5, bottom -5, p before, p after")
    if acc:
        pp, pm = np.mean([a[0] for a in acc], 0), np.mean([a[1] for a in acc], 0)
        out.update(x=x, psi=np.radians(psi), A=A, pbar=0.5 * (pp + pm), s=(pp - pm) / (2 * DZ),
                   kf=-2.0 * (pp * Sp[:, 2] - pm * Sm[:, 2]) / (2 * DZ), n_avg=len(acc), t_avg=np.array([t0, t1]))
        if verbose:
            print(f"   mean of the {len(acc)} stored times in {t0}-{t1} s: K/p from the faces {out['kf'].sum():+.4f} m; "
                  + ", ".join(f"{nm} {out['kf'][(x >= a) & (x < b)].sum():+.3f}" for nm, a, b in
                              (("nose", 0, 2.5), ("2.5-6 m", 2.5, 6.0), ("6-17 m", 6.0, 17.0), ("tail", 17.0, 21.0))))
    np.savez(os.path.join(GPU, level, f"surface_{cp}.npz"), **out)
    return out


if __name__ == "__main__":
    level = sys.argv[1]
    if len(sys.argv) > 3:
        cp, cm = sys.argv[2], sys.argv[3]
    else:
        done = all(os.path.exists(os.path.join(GPU, level, c, "run.json")) for c in ("euler_zp5_long", "euler_zm5_long"))
        cp, cm = ("euler_zp5_long", "euler_zm5_long") if done else ("euler_zp5", "euler_zm5")
    analyse(level, cp, cm)
