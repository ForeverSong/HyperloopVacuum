"""Cases for the question where the heave damping arises: the single sine at 8.86 Hz and its reference run,
with the force recorded in strips and sectors (run_sections.py).

  python code/gpu/make_section_cases.py LEVEL [LEVEL ...]

Writes code/gpu/ref/<level>/sec_ref and sec_sine as copies of euler_ref and sinea_osc (Minmod, Courant number
0.2, 0.35 mm, both to 1.35 s) with a "sections" block in case.json, and prints the lines for
results_raw/gpu/queue.txt. The flow of the two runs is that of euler_ref and sinea_osc, so their total force
repeats those runs; sections_levels.py checks it.
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = (("euler_ref", "sec_ref"), ("sinea_osc", "sec_sine"))


def make(level, t_end=1.35):
    ref = os.path.join(HERE, "ref", level)
    lines = []
    for src, dst in PAIRS:
        s, d = os.path.join(ref, src), os.path.join(ref, dst)
        md = json.load(open(os.path.join(s, "case.json")))
        L = md["mesh"]["geo"]["L"]
        md["sections"] = dict(x_edges=[round(float(x), 6) for x in np.linspace(0.0, L, 41)], n_sectors=12,
                              t_sample=2.5e-4, x_lines=[5.0, 10.0, 15.0])
        md["t_end"], md["sections_of"] = t_end, src
        md["t_avg"] = [t_end - 0.1, t_end]
        os.makedirs(d, exist_ok=True)
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        shutil.copyfile(os.path.join(s, "heaveMotion"), os.path.join(d, "heaveMotion"))
        lines.append(f"dynamic:{level}:{dst}")
    return lines


def sine_from(level, src):
    """sinea_osc for a level that has none: the reference case of the level with the motion, the end time and
    the motion table of sinea_osc of the level `src` (the table does not depend on the mesh)."""
    ref = os.path.join(HERE, "ref")
    d = os.path.join(ref, level, "sinea_osc")
    if os.path.exists(os.path.join(d, "case.json")):
        return
    md = json.load(open(os.path.join(ref, level, "euler_ref", "case.json")))
    ms = json.load(open(os.path.join(ref, src, "sinea_osc", "case.json")))
    for k in ("motion", "ref", "t_avg", "t_end"):
        md[k] = ms[k]
    os.makedirs(d, exist_ok=True)
    json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
    shutil.copyfile(os.path.join(ref, src, "sinea_osc", "heaveMotion"), os.path.join(d, "heaveMotion"))
    cd = os.path.join(ref, level, "euler_ref", "controlDict")
    if os.path.exists(cd):
        shutil.copyfile(cd, os.path.join(d, "controlDict"))


if __name__ == "__main__":
    # python make_section_cases.py h035 --sine-from=h05   (a level without sinea_osc takes the motion of another)
    src = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--sine-from=")), None)
    out = []
    for lv in [a for a in sys.argv[1:] if not a.startswith("--")]:
        if src:
            sine_from(lv, src)
        out += make(lv)
    print("\n".join(out))
