"""Laminar forced-heave pairs with the viscosity scaled, to see how the heave derivatives respond to the size
of the wall friction (see README, "Laminar forced heave": on these meshes the wall shear of the laminar runs
is mu U / d_1 with the velocity of the first cell close to that of the core, so the viscosity sets a friction
coefficient rather than a resolved boundary layer).

  python code/gpu/make_friction_cases.py LEVEL SCALE [SCALE ...]      e.g.  coarse 0.5 0.25 1

For every SCALE: code/gpu/ref/<level>/lam_ref_muNNN and lam_sine_muNNN (NNN = 100 SCALE), copies of lam_ref
and lam_sine with "mu_scale" (Sutherland coefficient times SCALE; the conductivity follows, the Prandtl number
stays) and with a "sections" block, so that run_sections.py records the force in strips and sectors and
p, u_z, rho, u_x across the gap. Prints the lines for the queue.

  python code/gpu/laminar_dyn.py LEVEL --pair=lam_ref_mu050,lam_sine_mu050
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def tag(scale):
    return f"mu{int(round(100 * scale)):03d}"


def make(level, scale):
    ref = os.path.join(HERE, "ref", level)
    lines = []
    for src in ("lam_ref", "lam_sine"):
        s, d = os.path.join(ref, src), os.path.join(ref, f"{src}_{tag(scale)}")
        md = json.load(open(os.path.join(s, "case.json")))
        L = md["mesh"]["geo"]["L"]
        md["mu_scale"] = float(scale)
        md["friction_of"] = src
        md["sections"] = dict(x_edges=[round(float(x), 6) for x in np.linspace(0.0, L, 41)], n_sectors=12,
                              t_sample=2.5e-4, x_lines=[5.0, 10.0, 15.0])
        os.makedirs(d, exist_ok=True)
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        shutil.copyfile(os.path.join(s, "heaveMotion"), os.path.join(d, "heaveMotion"))
        lines.append(f"dynamic:{level}:{src}_{tag(scale)}")
    return lines


def make_nine(level, scale):
    """The nine-frequency pair to 2.15 s (euler_ref_long, euler_osc_long) with the laminar terms and the scaled
    viscosity: lam9_ref_muNNN, lam9_osc_muNNN. No sections."""
    ref = os.path.join(HERE, "ref", level)
    lines = []
    for src, dst in (("euler_ref_long", "lam9_ref"), ("euler_osc_long", "lam9_osc")):
        s, d = os.path.join(ref, src), os.path.join(ref, f"{dst}_{tag(scale)}")
        md = json.load(open(os.path.join(s, "case.json")))
        md.update(physics="laminar", laminar_of=src, mu_scale=float(scale))
        for k in ("long_of", "t_end_short"):
            md.pop(k, None)
        os.makedirs(d, exist_ok=True)
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        shutil.copyfile(os.path.join(s, "heaveMotion"), os.path.join(d, "heaveMotion"))
        lines.append(f"dynamic:{level}:{dst}_{tag(scale)}")
    return lines


def make_static(level, scale):
    """The static pair at +5 and -5 mm with the scaled viscosity: lam_zp5_muNNN, lam_zm5_muNNN (copies of
    lam_zp5, lam_zm5)."""
    ref = os.path.join(HERE, "ref", level)
    lines = []
    for src in ("lam_zp5", "lam_zm5"):
        s, d = os.path.join(ref, src), os.path.join(ref, f"{src}_{tag(scale)}")
        md = json.load(open(os.path.join(s, "case.json")))
        md["mu_scale"], md["friction_of"] = float(scale), src
        os.makedirs(d, exist_ok=True)
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        if os.path.exists(os.path.join(s, "controlDict")):
            shutil.copyfile(os.path.join(s, "controlDict"), os.path.join(d, "controlDict"))
        lines.append(f"static:{level}:{src}_{tag(scale)}")
    return lines


if __name__ == "__main__":
    # python make_friction_cases.py LEVEL [nine | static] SCALE ...
    #   nine: the nine-frequency pair to 2.15 s;  static: the +5 / -5 mm pair
    args = sys.argv[2:]
    kind = args[0] if args and args[0] in ("nine", "static") else None
    fn = dict(nine=make_nine, static=make_static).get(kind, make)
    out = []
    for sc in args[1:] if kind else args:
        out += fn(sys.argv[1], float(sc))
    print("\n".join(out))
