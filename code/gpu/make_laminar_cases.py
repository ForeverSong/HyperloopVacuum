"""Laminar cases for the GPU solver (ns_gpu.py), as the laminar OpenFOAM cases of code/cfd3d/make_case.py with
the limiter and Courant number of the Euler runs (Minmod, 0.2): 100 Pa, 300 m/s, Sutherland viscosity, no-slip
pod, tube wall moving at V, adiabatic walls.

  python code/gpu/make_laminar_cases.py LEVEL [LEVEL ...]

Writes code/gpu/ref/<level>/
  lam_zp5, lam_zm5     static +5 and -5 mm, to 0.6 s  (OpenFOAM counterpart on the coarse mesh: lamM_zp5, lamM_zm5
                       in ~/hl3d/coarse; K/p = -3.308 m, drag/p = 3.99 m^2, pressure ratio ahead of the nose 2.271)
  lam_ref, lam_sine    pod at rest and single sine at 8.86 Hz, 3.5 mm, to 1.35 s  (Euler counterpart: euler_ref and
                       sineb_osc; on levels without sineb_osc the table of sinea_osc is scaled by ten)
and prints the lines for results_raw/gpu/queue.txt.
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402


def copy_case(ref, src, dst, **change):
    s, d = os.path.join(ref, src), os.path.join(ref, dst)
    md = json.load(open(os.path.join(s, "case.json")))
    md.update(physics="laminar", laminar_of=src, **change)
    for k in ("long_of", "t_end_short"):
        md.pop(k, None)
    os.makedirs(d, exist_ok=True)
    json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
    return s, d, md


def make(level):
    ref = os.path.join(HERE, "ref", level)
    lines = []
    for src, dst in (("euler_zp5", "lam_zp5"), ("euler_zm5", "lam_zm5")):
        s, d, _ = copy_case(ref, src, dst)
        pf, cd = os.path.join(s, "probes_p"), os.path.join(s, "controlDict")
        if os.path.exists(pf):
            locs = foam_io.read_probes(pf)[0]
            with open(os.path.join(d, "controlDict"), "w") as f:
                f.write("probeLocations\n(\n" + "".join(f"    ({x:.10g} {y:.10g} {z:.10g})\n" for x, y, z in np.asarray(locs)) + ");\n")
        elif os.path.exists(cd):
            shutil.copyfile(cd, os.path.join(d, "controlDict"))
        lines.append(f"static:{level}:{dst}")
    s, d, _ = copy_case(ref, "euler_ref", "lam_ref", t_end=1.35, t_avg=[1.25, 1.35])
    shutil.copyfile(os.path.join(s, "heaveMotion"), os.path.join(d, "heaveMotion"))
    lines.append(f"dynamic:{level}:lam_ref")
    if os.path.exists(os.path.join(ref, "sineb_osc", "case.json")):
        s, d, _ = copy_case(ref, "sineb_osc", "lam_sine", t_end=1.35)
        shutil.copyfile(os.path.join(s, "heaveMotion"), os.path.join(d, "heaveMotion"))
    else:
        from run_dynamic import read_table
        s, d, md = copy_case(ref, "sinea_osc", "lam_sine", t_end=1.35)
        md["motion"]["amps"] = [10.0 * a for a in md["motion"]["amps"]]
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        tt, zz = read_table(os.path.join(s, "heaveMotion"))
        with open(os.path.join(d, "heaveMotion"), "w", newline="\n") as f:
            f.write("(\n" + "".join(f"    ({a:.6f} (0 0 {10.0 * b:.9e}))\n" for a, b in zip(tt, zz)) + ")\n")
    lines.append(f"dynamic:{level}:lam_sine")
    return lines


if __name__ == "__main__":
    out = []
    for lv in sys.argv[1:]:
        out += make(lv)
    print("\n".join(out))
