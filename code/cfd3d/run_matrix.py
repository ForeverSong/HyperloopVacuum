#!/usr/bin/env python3
"""
run_matrix.py -- write the phase-1 cases of the 3D check (the ROM geometry).

  python3 run_matrix.py --level coarse --np 16 --root cases          # office desktop (WSL2)
  python3 run_matrix.py --level medium --np 48 --root cases_medium   # one DelftBlue node

Writes <root>/mesh_<level>/ and these run cases (all share that mesh):

  euler_z0, euler_zp5, euler_zm5   Euler, static heave 0, +5 mm, -5 mm (0.6 s,
                                   averaged over 0.5-0.6 s as in the ROM)
                                   -> K, F0 and the shock; Euler forces scale with
                                      the tube pressure, so these stand for every p
  euler_ref, euler_osc             Euler, the ROM's nine-sine forced heave (1.4 s)
                                   -> K(omega), C(omega), added mass
  lam100_zp5, lam100_zm5           laminar Navier-Stokes, 100 Pa, static +-5 mm
                                   -> the friction closure of the ROM

and two drivers: run_all_local.sh (one after another on this machine) and
submit_delftblue.sh (Slurm; the runs wait for the mesh job).
"""
from __future__ import annotations

import argparse
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_case as mc      # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--level", default="coarse", choices=list(mc.LEVELS))
    ap.add_argument("--np", type=int, default=16)
    ap.add_argument("--root", default="cases")
    ap.add_argument("--sets", default="static,dynamic,laminar",
                    help="comma list of: static, dynamic, laminar")
    ap.add_argument("--dz", type=float, default=0.005)
    a = ap.parse_args(argv)
    sets = set(a.sets.split(","))
    root = a.root
    mesh = os.path.join(root, f"mesh_{a.level}")
    mc.make_mesh_case(mesh, a.level, a.np)
    cases = []

    def run(name, **kw):
        out = os.path.join(root, name)
        mc.make_run_case(out, mesh, nprocs=a.np, **kw)
        cases.append(name)

    if "static" in sets:
        run("euler_z0", physics="euler", zs=0.0)
        run("euler_zp5", physics="euler", zs=+a.dz)
        run("euler_zm5", physics="euler", zs=-a.dz)
    if "dynamic" in sets:
        mot = mc.motion_spec("multisine")
        run("euler_ref", physics="euler", motion=mot, ref=True)
        run("euler_osc", physics="euler", motion=mot)
    if "laminar" in sets:
        run("lam100_zp5", physics="laminar", p=100.0, zs=+a.dz)
        run("lam100_zm5", physics="laminar", p=100.0, zs=-a.dz)

    mname = os.path.basename(mesh)
    mc.write(os.path.join(root, "run_all_local.sh"), textwrap.dedent(f"""\
        #!/bin/bash
        # Mesh, then every run, one after another, on this machine.
        # OpenFOAM (ESI, openfoam.com package) must be in the environment first, e.g.
        #   source /usr/lib/openfoam/openfoam2512/etc/bashrc     (or start the shell with: openfoam2512)
        # Not Ubuntu's own `openfoam` package (v1912): its function objects fail, so no forces are written.
        cd "$(dirname "$0")" || exit 1
        export NP=${{NP:-{a.np}}}
        ( cd {mname} && ./Allrun ) || exit 1
        for c in {' '.join(cases)}; do
            echo "$(date '+%F %T')  $c"
            ( cd "$c" && ./Allrun ) || echo "  $c failed: see $c/log.*"
        done
        """), executable=True)
    mc.write(os.path.join(root, "submit_delftblue.sh"), textwrap.dedent(f"""\
        #!/bin/bash
        # Submit the mesh job and, once it has finished, every run (one node each).
        # Edit slurm_job.sh first (account, partition, OpenFOAM environment).
        cd "$(dirname "$0")" || exit 1
        MJ=$(sbatch --parsable --chdir={mname} --job-name=mesh_{a.level} --time=02:00:00 slurm_job.sh) || exit 1
        echo "mesh job $MJ"
        for c in {' '.join(cases)}; do
            T=24:00:00
            case "$c" in *_osc|*_ref) T=72:00:00;; esac
            J=$(sbatch --parsable --dependency=afterok:$MJ --chdir="$c" --job-name="$c" --time=$T slurm_job.sh)
            echo "$c job $J"
        done
        """), executable=True)
    mc.write(os.path.join(root, "slurm_job.sh"), SLURM_JOB.replace("@NP@", str(a.np)), executable=True)
    print(f"{root}: mesh_{a.level} and {len(cases)} runs: {', '.join(cases)}")


SLURM_JOB = textwrap.dedent("""\
    #!/bin/bash
    #SBATCH --partition=compute-p1
    #SBATCH --nodes=1
    #SBATCH --ntasks=@NP@
    #SBATCH --cpus-per-task=1
    #SBATCH --mem-per-cpu=3800MB
    #SBATCH --account=research-<faculty>-<department>
    #SBATCH --output=slurm-%j.out
    # Runs ./Allrun (or ./$STEP) of the case directory given by sbatch --chdir.
    # Check the partition with `sinfo -s` and your account with `sacctmgr show assoc user=$USER`.

    export NP=$SLURM_NTASKS
    STEP=${STEP:-Allrun}

    # ---- OpenFOAM: one of the two ------------------------------------------------
    # (a) an ESI OpenFOAM module (v2006 or later), if `module spider openfoam` lists one:
    #       module load 2026 cpu openmpi openfoam/<version>
    #       source "$FOAM_BASH"     # or the etc/bashrc path that the module prints
    #     and leave OF_SIF unset.
    # (b) the official ESI image, run with Apptainer on one node (mpirun inside the image):
    #       apptainer pull $HOME/openfoam2512.sif docker://opencfd/openfoam-default:2512
    OF_SIF=${OF_SIF:-$HOME/openfoam2512.sif}
    OF_BASHRC=${OF_BASHRC:-/usr/lib/openfoam/openfoam2512/etc/bashrc}

    if [ -f "$OF_SIF" ]; then
        apptainer exec --bind "$PWD" "$OF_SIF" bash -c "source $OF_BASHRC && cd '$PWD' && NP=$NP ./$STEP"
    else
        ./$STEP
    fi
    """)


if __name__ == "__main__":
    main()
