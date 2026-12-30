"""Cases for a level with thinner cells on the pod (make_wall_level.sh), copied from the level it was made from.

  python code/gpu/make_wall_cases.py NAME SRC PASSES FRACTION       e.g.  cw3 coarse 3 0.5

Writes code/gpu/ref/<NAME>/ euler_zp5, euler_zm5 (static pair), euler_ref, sinea_osc and, where SRC has it,
sineb_osc (single sine at 8.86 Hz, 0.35 and 3.5 mm), then the section cases (make_section_cases.py: sec_ref,
sec_sine) and the laminar cases (make_laminar_cases.py: lam_zp5, lam_zm5, lam_ref, lam_sine), and prints the
lines for the queue. The mesh of NAME differs from SRC only in the cells next to the pod.
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402
import make_laminar_cases                        # noqa: E402
import make_section_cases                        # noqa: E402


def main(name, src, passes="3", fraction="0.5"):
    rs, rd = os.path.join(HERE, "ref", src), os.path.join(HERE, "ref", name)
    wall = dict(of=src, patch="pod", passes=int(passes), fraction=float(fraction))
    lines = []
    for case in ("euler_zp5", "euler_zm5", "euler_ref", "sinea_osc", "sineb_osc"):
        s, d = os.path.join(rs, case), os.path.join(rd, case)
        if not os.path.exists(os.path.join(s, "case.json")):
            continue
        md = json.load(open(os.path.join(s, "case.json")))
        md["mesh"]["level"], md["mesh"]["wall_layers"] = name, wall
        os.makedirs(d, exist_ok=True)
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        if os.path.exists(os.path.join(s, "heaveMotion")):
            shutil.copyfile(os.path.join(s, "heaveMotion"), os.path.join(d, "heaveMotion"))
            lines.append(f"dynamic:{name}:{case}")
        else:                                           # static run: probe locations of the OpenFOAM case
            pf, cd = os.path.join(s, "probes_p"), os.path.join(s, "controlDict")
            if os.path.exists(pf):
                locs = foam_io.read_probes(pf)[0]
                with open(os.path.join(d, "controlDict"), "w") as f:
                    f.write("probeLocations\n(\n" + "".join(f"    ({x:.10g} {y:.10g} {z:.10g})\n" for x, y, z in np.asarray(locs)) + ");\n")
            elif os.path.exists(cd):
                shutil.copyfile(cd, os.path.join(d, "controlDict"))
            lines.append(f"static:{name}:{case}")
    mj = os.path.join(rs, "mesh", "case.json")
    if os.path.exists(mj):
        md = json.load(open(mj))
        md["mesh"]["level"], md["mesh"]["wall_layers"] = name, wall
        json.dump(md, open(os.path.join(rd, "mesh", "case.json"), "w"), indent=2)
    lines += make_section_cases.make(name)
    lines += make_laminar_cases.make(name)
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:5])
