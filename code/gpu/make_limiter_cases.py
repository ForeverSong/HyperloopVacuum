"""Cases for the limiter check: the static pair and the long forced-heave pair of a level, repeated with the
vanLeer limiter (vanLeer for rho and the T-fields, vanLeerV for rhoU) instead of Minmod.

  python code/gpu/make_limiter_cases.py LEVEL [LEVEL ...]
  python code/gpu/make_limiter_cases.py sine LEVEL [LEVEL ...]     single sine at the frequency of the vehicle mode

Writes code/gpu/ref/<level>/vl_zp5, vl_zm5, vl_ref_long, vl_osc_long as copies of euler_zp5, euler_zm5,
euler_ref_long, euler_osc_long with "limiter": "vanLeer" and "limiter_zone" in case.json, and prints the
lines for results_raw/gpu/queue.txt. run_static.py and run_dynamic.py pass the two entries to the solver.

Why a zone: with vanLeer on every face the Euler runs stop at t = 0.028 s, in OpenFOAM and here alike
(code/cfd3d/README_3D.md; here at step 5032 on the coarse mesh). The inviscid flow that leaves the choked gap
turns round the blunt end of the elliptic tail at Mach 3-5, the pressure there falls to 4 % of the tube
pressure and then below zero. Minmod is therefore kept on the faces inside the box ZONE round the end of the
tail (1.5 % of the internal faces of the coarse mesh); every other face takes vanLeer.
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import foam_io                                   # noqa: E402

# x from 0.5 m ahead of the end of the pod (x = 20 m) to 0.5 m behind it, 0.65 m to either side of the pod axis
# (z = e0 = 0.138 m); the pod radius at x = 19.5 m is 0.45 m.  Half domain y >= 0.
ZONE = [[19.5, 20.5, -1.0, 0.65, 0.138 - 0.65, 0.138 + 0.65]]
PAIRS = (("euler_zp5", "vl_zp5", "static"), ("euler_zm5", "vl_zm5", "static"),
         ("euler_ref_long", "vl_ref_long", "dynamic"), ("euler_osc_long", "vl_osc_long", "dynamic"))


def make(level):
    ref = os.path.join(HERE, "ref", level)
    lines = []
    for src, dst, kind in PAIRS:
        s, d = os.path.join(ref, src), os.path.join(ref, dst)
        md = json.load(open(os.path.join(s, "case.json")))
        geo = md["mesh"]["geo"]
        if abs(geo["e0"] - 0.138) > 1e-9 or abs(geo["L"] - 20.0) > 1e-9:
            raise ValueError(f"{level}: the zone is written for the base geometry (e0 = 0.138 m, L = 20 m)")
        md["limiter"], md["limiter_zone"] = "vanLeer", ZONE
        md["limiter_of"] = src
        for k in ("long_of", "t_end_short"):        # the new runs start from t = 0
            md.pop(k, None)
        os.makedirs(d, exist_ok=True)
        json.dump(md, open(os.path.join(d, "case.json"), "w"), indent=2)
        if kind == "dynamic":
            shutil.copyfile(os.path.join(s, "heaveMotion"), os.path.join(d, "heaveMotion"))
        else:                                        # probe locations, in the form run_static.py reads
            pf, cd = os.path.join(s, "probes_p"), os.path.join(s, "controlDict")
            if os.path.exists(pf):
                locs = foam_io.read_probes(pf)[0]
                with open(os.path.join(d, "controlDict"), "w") as f:
                    f.write("probeLocations\n(\n" + "".join(f"    ({x:.10g} {y:.10g} {z:.10g})\n" for x, y, z in np.asarray(locs)) + ");\n")
            elif os.path.exists(cd):
                shutil.copyfile(cd, os.path.join(d, "controlDict"))
        lines.append(f"{kind}:{level}:{dst}")
    return lines


def make_sine(level, amp=0.0035, t_end=2.15):
    """vl_sineb_long: forced heave at 8.86 Hz with 3.5 mm (seven times the amplitude of one line of the nine-sine
    run), to 2.15 s; reference run vl_ref_long. Why: with vanLeer the lift of the pod at rest fluctuates (coarse
    mesh: standard deviation 3.3e-3 p m^2 against 5e-5 to 9e-4 with Minmod, lines of 1e-3 at 4-7 Hz), and this
    does not cancel between the forced and the reference run, so the nine-sine fit is unusable below about 10 Hz.
    One sine of 3.5 mm stands well above it; with Minmod the damping at 3.5 mm equals that at 0.35 mm within 1.4 %."""
    import compare_dynamic as cdyn
    from run_dynamic import read_table
    ref = os.path.join(HERE, "ref", level)
    src, dst = os.path.join(ref, "sinea_osc"), os.path.join(ref, "vl_sineb_long")
    md = json.load(open(os.path.join(src, "case.json")))
    tt, zz = read_table(os.path.join(src, "heaveMotion"))
    za = cdyn.motion_z(md["motion"], tt)
    sign = 1.0 if np.abs(zz - za).max() < np.abs(zz + za).max() else -1.0
    if np.abs(zz - sign * za).max() > 2e-12:
        raise SystemExit(f"{level}/sinea_osc: heave table differs from the formula")
    md["motion"]["amps"] = [amp]
    md.update(t_end=t_end, limiter="vanLeer", limiter_zone=ZONE, limiter_of="sineb_osc")
    dt = tt[1] - tt[0]
    t = dt * np.arange(int(round((t_end + 0.05) / dt)) + 1)
    z = sign * cdyn.motion_z(md["motion"], t)
    os.makedirs(dst, exist_ok=True)
    json.dump(md, open(os.path.join(dst, "case.json"), "w"), indent=2)
    with open(os.path.join(dst, "heaveMotion"), "w", newline="\n") as f:
        f.write("(\n" + "".join(f"    ({a:.6f} (0 0 {b:.9e}))\n" for a, b in zip(t, z)) + ")\n")
    print(f"{level}/vl_sineb_long: {len(t)} rows to {t[-1]:.4f} s, largest |z| {np.abs(z).max():.3e} m", file=sys.stderr)
    return [f"dynamic:{level}:vl_sineb_long"]


if __name__ == "__main__":
    out = []
    args = sys.argv[1:]
    fn = make
    if args[:1] == ["sine"]:
        fn, args = make_sine, args[1:]
    for lv in args:
        out += fn(lv)
    print("\n".join(out))
