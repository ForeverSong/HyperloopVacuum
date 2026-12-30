"""Cases for the time-step check: the reference run and the single sine at 8.86 Hz of a level, repeated with a
smaller Courant number (Minmod, everything else unchanged).

  python code/gpu/make_courant_cases.py LEVEL [max_co]        (default max_co 0.1; the production runs use 0.2)

Writes code/gpu/ref/<level>/co01_ref and co01_sinea (co005_... for 0.05, and so on) as copies of euler_ref and
sinea_osc with "max_co" changed in case.json, and prints the lines for results_raw/gpu/queue.txt.
Analysis: python code/gpu/courant_check.py LEVEL

Why: the time integration is the explicit Euler step of rhoCentralFoam, first order, and the time step follows
the cell size through the Courant number. Its error is therefore first order in the cell size whatever the
limiter. With vanLeer in place of Minmod the damping at 8.86 Hz changes by 5 % on coarse and 1.5 % on medium,
while it falls by 6-10 % from coarse to medium with either limiter (README, "Limiter check"). Halving the
Courant number on a fixed mesh halves the time step and leaves the spatial discretisation alone, so it shows
how much of the mesh dependence of the damping is the time step.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = (("euler_ref", "ref"), ("sinea_osc", "sinea"))


def tag(max_co):
    return "co" + f"{max_co:g}".replace(".", "")


def make(level, max_co=0.1):
    ref = os.path.join(HERE, "ref", level)
    lines = []
    for src, name in PAIRS:
        s, d = os.path.join(ref, src), os.path.join(ref, f"{tag(max_co)}_{name}")
        md = json.load(open(os.path.join(s, "case.json")))
        if md.get("limiter", "Minmod") != "Minmod" or abs(md["max_co"] - 0.2) > 1e-12:
            raise ValueError(f"{level}/{src}: expected the production settings (Minmod, max_co 0.2)")
        md["max_co"], md["courant_of"] = max_co, src
        for k in ("long_of", "t_end_short"):
            md.pop(k, None)
        os.makedirs(d, exist_ok=True)
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        shutil.copyfile(os.path.join(s, "heaveMotion"), os.path.join(d, "heaveMotion"))
        lines.append(f"dynamic:{level}:{tag(max_co)}_{name}")
    return lines


if __name__ == "__main__":
    lv = sys.argv[1]
    co = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    print("\n".join(make(lv, co)))
