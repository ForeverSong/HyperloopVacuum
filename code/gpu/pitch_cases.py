"""Case descriptions of the heave-pitch runs of one mesh level (run_2dof.py; no flow solver is run here).

  python code/gpu/pitch_cases.py LEVEL [--check]

Writes code/gpu/ref/LEVEL/<case>/case.json for
  p2_ref      pod at rest, to the end time of the long forced-heave pair (2.15 s for the base geometry)
  p2_heave    nine-sine heave, 0.5 mm per sine (the motion of euler_osc_long, now with the moment recorded)
  p2_pitch    nine-sine pitch about the mid-length point of the pod axis, 0.5 mm per sine at the ends (5e-5 rad)
  p2_zp, p2_zm    static heave +5 and -5 mm (ramp over 0.02-0.12 s, then held), to 0.6 s
  p2_tp, p2_tm    static pitch +5e-4 and -5e-4 rad (+-5 mm at the ends), to 0.6 s
and with --check also
  p2_pitch_b  the nine-sine pitch about a point 4 m further aft (x = 14 m). A rotation about that point is the
              rotation about the centre plus a heave of 4 m x theta, so its force and moment must follow from
              the heave and pitch runs by superposition (pitch_levels.py checks this).
Everything else (flow state, Courant number, motion) is copied from euler_osc_long of the level.
Add the cases to results_raw/gpu/queue.txt as  dynamic:LEVEL:<case>  (run_dynamic.py passes them to run_2dof.py).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ARM = 10.0                                       # half length of the pod [m]
Q_STATIC = {"heave": 0.005, "pitch": 0.005 / ARM}


def main(level, check=False):
    ref = os.path.join(HERE, "ref", level)
    base = json.load(open(os.path.join(ref, "euler_osc_long", "case.json")))
    geo = base["mesh"]["geo"]
    centre = [0.5 * geo["L"], 0.0, geo["e0"]]
    cases = {"p2_ref": dict(dof="none"),
             "p2_heave": dict(dof="heave", q="multisine"),
             "p2_pitch": dict(dof="pitch", q="multisine"),
             "p2_zp": dict(dof="heave", q="offset", q0=+Q_STATIC["heave"]),
             "p2_zm": dict(dof="heave", q="offset", q0=-Q_STATIC["heave"]),
             "p2_tp": dict(dof="pitch", q="offset", q0=+Q_STATIC["pitch"]),
             "p2_tm": dict(dof="pitch", q="offset", q0=-Q_STATIC["pitch"])}
    if check:
        cases["p2_pitch_b"] = dict(dof="pitch", q="multisine", centre=[centre[0] + 4.0, 0.0, centre[2]])
    for name, p2 in cases.items():
        d = dict(base)
        for k in ("long_of", "t_end_short", "ref", "zs"):
            d.pop(k, None)
        p2.setdefault("centre", centre)
        p2["arm"] = ARM
        d["p2"] = p2
        if p2.get("q") == "offset":
            d["t_end"], d["t_avg"] = 0.6, [0.5, 0.6]
        os.makedirs(os.path.join(ref, name), exist_ok=True)
        json.dump(d, open(os.path.join(ref, name, "case.json"), "w"), indent=2)
        print(f"{level}/{name}: {p2['dof']}, {p2.get('q', '-')}" + (f" q0 {p2['q0']:+g}" if "q0" in p2 else "")
              + f", centre {p2['centre']}, t_end {d['t_end']} s")


def coupled_cases(level, specs):
    """Two-way coupled runs with heave and pitch (run_2dof.coupled):  pitch_cases.py LEVEL coupled 48 44 48:1.5 h48
    Each item is Kp in kV/m, optionally ':' and the pitch inertia J / (M L^2/12); a leading 'h' holds the pitch at
    zero (heave only, must reproduce cpl_kp<Kp> of run_coupled.py). Case names: c2_kp48, c2_kp48_j15, c2h_kp48.
    1 atm, Kd = 20 kV s/m, magnets over the whole length; kick at 0.5 s with a heave velocity of 0.02 m/s (as the
    single-mode coupled runs), end at 2.15 s."""
    ref = os.path.join(HERE, "ref", level)
    base = json.load(open(os.path.join(ref, "euler_osc_long", "case.json")))
    geo = base["mesh"]["geo"]
    for it in ["ref"] + list(specs):
        is_ref = it == "ref"                     # c2_ref: pod at rest from the kick on, force and moment every step
        heave_only = it.startswith("h")
        kp, _, jr = ("0", "", "") if is_ref else it.lstrip("h").partition(":")
        jr = float(jr) if jr else 1.0
        name = "c2_ref" if is_ref else (("c2h" if heave_only else "c2") + f"_kp{float(kp):g}"
                                        + ("" if jr == 1.0 else f"_j{round(10 * jr):d}"))
        d = dict(base)
        for k in ("long_of", "t_end_short", "ref", "zs", "motion"):
            d.pop(k, None)
        d["p2c"] = dict(Kp=1e3 * float(kp), Kd=20e3, J_ratio=jr, Lm_ratio=1.0,
                        dof="ref" if is_ref else "heave" if heave_only else "both",
                        centre=[0.5 * geo["L"], 0.0, geo["e0"]], t_kick=0.5, t_end=2.15, p_target=101325.0,
                        kick=dict(zd=0.02, thd=0.0))
        d["t_end"] = 2.15
        os.makedirs(os.path.join(ref, name), exist_ok=True)
        json.dump(d, open(os.path.join(ref, name, "case.json"), "w"), indent=2)
        print(f"{level}/{name}: " + ("pod at rest (reference)" if is_ref else
                                     f"Kp {kp} kV/m, J ratio {jr:g}, {'heave only' if heave_only else 'heave and pitch'}"))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "coupled":
        coupled_cases(sys.argv[1], sys.argv[3:])
    else:
        main(sys.argv[1], "--check" in sys.argv)
