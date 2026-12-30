"""Cases with the wall-friction law (wall_friction.py): the Euler cases of a level with a "wall_friction" block,
i.e. slip walls plus the wall shear of the reduced-order model's closure as a source.

  python code/gpu/make_wallfric_cases.py LEVEL KIND P [P ...]

  KIND   sine    wf_ref_<tag>, wf_sine_<tag>    from sec_ref, sec_sine (single sine at 8.86 Hz, 0.35 mm, to 1.35 s,
                                                force recorded in strips and sectors)
         nine    wf9_ref_<tag>, wf9_osc_<tag>   from euler_ref_long, euler_osc_long (nine sines, to 2.15 s)
         static  wf_zp5_<tag>, wf_zm5_<tag>     from euler_zp5, euler_zm5 (+5 and -5 mm, to 0.6 s)
  P      tube pressure (Pa) at which the friction coefficient is evaluated: 101325, 10000, 100, ...
         <tag> is 1atm, 10kPa, 100Pa, or p<P>.

The runs themselves stay at the tube pressure of the Euler cases (100 Pa); with a friction coefficient taken at
the pressure P the equations are similar in the pressure, so forces per unit tube pressure are those at P.
Prints the lines for a queue list.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = dict(sine=(("sec_ref", "wf_ref"), ("sec_sine", "wf_sine")),
             nine=(("euler_ref_long", "wf9_ref"), ("euler_osc_long", "wf9_osc")),
             static=(("euler_zp5", "wf_zp5"), ("euler_zm5", "wf_zm5")))
TAGS = {101325.0: "1atm", 10000.0: "10kPa", 1000.0: "1kPa", 100.0: "100Pa"}


def tag(p):
    return TAGS.get(float(p), f"p{float(p):g}")


def make(level, kind, p, **more):
    ref = os.path.join(HERE, "ref", level)
    lines = []
    for src, dst in KINDS[kind]:
        s, d = os.path.join(ref, src), os.path.join(ref, f"{dst}_{tag(p)}")
        md = json.load(open(os.path.join(s, "case.json")))
        md["wall_friction"] = dict(p=float(p), **more)
        md["friction_of"] = src
        for k in ("long_of", "t_end_short", "sections_of"):
            md.pop(k, None)
        os.makedirs(d, exist_ok=True)
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        for f in ("heaveMotion", "controlDict"):
            if os.path.exists(os.path.join(s, f)):
                shutil.copyfile(os.path.join(s, f), os.path.join(d, f))
        if kind == "static" and not os.path.exists(os.path.join(d, "controlDict")) and os.path.exists(os.path.join(s, "probes_p")):
            import numpy as np
            import foam_io
            locs = foam_io.read_probes(os.path.join(s, "probes_p"))[0]
            with open(os.path.join(d, "controlDict"), "w") as fh:
                fh.write("probeLocations\n(\n" + "".join(f"    ({x:.10g} {y:.10g} {z:.10g})\n" for x, y, z in np.asarray(locs)) + ");\n")
        lines.append(f"{'static' if kind == 'static' else 'dynamic'}:{level}:{dst}_{tag(p)}")
    return lines


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    out = []
    for p in sys.argv[3:]:
        out += make(sys.argv[1], sys.argv[2], float(p))
    print("\n".join(out))
