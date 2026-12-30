"""Where along the pod the heave damping acts, and where its mesh-dependent part acts, from the force and the
pitching moment of the forced-heave runs with the moment recorded (p2_heave, p2_pitch; results of
pitch_levels.py in results_raw/gpu/pitch_<level>.csv). No new runs.

  python code/gpu/damping_moments.py [LEVEL ...]        (default coarse medium h05)

Conventions of pitch_levels.py: z heave of the mid-length point (x = 10 m), theta nose-up about it, moment
nose-up. A force that acts at x gives the moment (10 - x) F, so a derivative of heave that is spread over the
pod as c(x) has C_zz = int c dx and C_qz = int c (10 - x) dx, and its centre is x = 10 - C_qz / C_zz
(for the stiffness this gives 14.2 m, the centre found from the surface pressure). The same c(x) acting on
the local velocity of a pitching pod gives C_zq = int c (10 - x) dx and C_qq = int c (10 - x)^2 dx.

Printed per frequency:
  centre of the heave damping on each level;
  centre of the part that changes from the first to the last level (d C_qz / d C_zz), and the length of a
  uniform strip with that centre that would give the change of the pitch damping,
  l = sqrt(12 (d C_qq / d C_zz - (10 - x)^2));
  the three-level Richardson values of C_zz and C_qz and the centre of the extrapolated damping.
Writes results_raw/gpu/damping_moments.csv.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import summary_levels as sl                      # noqa: E402

GPU = os.path.join(ROOT, "results_raw", "gpu")
H0 = {"coarse": 0.10, "medium": 0.07, "h05": 0.05, "h035": 0.035}
XC = 10.0


def read(level):
    rows = []
    with open(os.path.join(GPU, f"pitch_{level}.csv")) as fh:
        for ln in fh:
            if ln.startswith("#"):
                if rows:
                    break
                continue
            if ln.startswith("f_Hz"):
                names = ln.strip().split(",")
                continue
            rows.append([float(v) for v in ln.strip().split(",")])
    a = np.array(rows)
    return {n: a[:, i] for i, n in enumerate(names)}


def main(levels):
    D = {l: read(l) for l in levels}
    f = D[levels[0]]["f_Hz"]
    a, b = levels[0], levels[-1]
    k0 = [D[l]["K_qz"][0] / D[l]["K_zz"][0] for l in levels]
    print("centre of the static stiffness, x = 10 - K_qz / K_zz (m): " + ", ".join(f"{l} {XC - r:.2f}" for l, r in zip(levels, k0)))
    print(f"\nheave damping C_zz/p (m s) and its centre x (m); change from {a} to {b}")
    print(f"{'f (Hz)':>7s} " + " ".join(f"{l + ' C_zz':>14s} {'x':>6s}" for l in levels)
          + f"   {'dC_zz %':>8s} {'dC_qz %':>8s} {'dC_zq %':>8s} {'dC_qq %':>8s}   {'x of change':>11s} {'strip l (m)':>11s}")
    out = []
    for i, fi in enumerate(f):
        if i == 0:
            continue
        s = f"{fi:7.1f} "
        for l in levels:
            s += f"{D[l]['C_zz'][i]:14.5f} {XC - D[l]['C_qz'][i] / D[l]['C_zz'][i]:6.2f} "
        d = {k: D[b][k][i] - D[a][k][i] for k in ("C_zz", "C_qz", "C_zq", "C_qq")}
        lever = d["C_qz"] / d["C_zz"]
        r2 = d["C_qq"] / d["C_zz"] - lever ** 2
        strip = np.sqrt(12 * r2) if r2 > 0 else np.nan
        s += "  " + " ".join(f"{100 * d[k] / D[a][k][i]:8.1f}" for k in ("C_zz", "C_qz", "C_zq", "C_qq"))
        s += f"   {XC - lever:11.2f} {strip:11.1f}"
        print(s)
        row = [fi] + [D[l]["C_zz"][i] for l in levels] + [D[l]["C_qz"][i] for l in levels] + [XC - lever, strip]
        if len(levels) >= 3:
            h = [H0[l] for l in levels]
            pz, ez = sl.richardson(h, [D[l]["C_zz"][i] for l in levels])
            pq, eq = sl.richardson(h, [D[l]["C_qz"][i] for l in levels])
            row += [pz, ez, pq, eq, XC - eq / ez]
        out.append(row)
    if len(levels) >= 3:
        print("\nthree-level Richardson: order and value of C_zz and of C_qz, centre of the extrapolated damping")
        for r in out:
            pz, ez, pq, eq, xe = r[-5:]
            print(f"{r[0]:7.1f}   C_zz {pz:5.2f} {ez:8.5f}   C_qz {pq:5.2f} {eq:8.5f}   x = {xe:5.2f} m"
                  f"   (C_qz of {b} is {100 * (D[b]['C_qz'][list(f).index(r[0])] / eq - 1):+.1f} % from its extrapolated value)")
    with open(os.path.join(GPU, "damping_moments.csv"), "w") as fh:
        fh.write("f_Hz," + ",".join(f"C_zz_{l}" for l in levels) + "," + ",".join(f"C_qz_{l}" for l in levels)
                 + ",x_of_change_m,strip_length_m" + (",order_C_zz,C_zz_extr,order_C_qz,C_qz_extr,x_extr_m" if len(levels) >= 3 else "") + "\n")
        for r in out:
            fh.write(",".join(f"{v:.8g}" for v in r) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["coarse", "medium", "h05"])
