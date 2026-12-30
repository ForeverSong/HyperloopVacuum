#!/bin/bash
# First time steps of the forced-heave OpenFOAM case with a test motion that starts at t = 0, every
# step written with the mesh points, the mesh flux and the conserved fields. For the step-by-step
# check of the moving-mesh part of the GPU solver. Works on a copy in /tmp/gpuverify; ~/hl3d is
# only read.
# Run from the project root:
#   wsl -e bash -lc "tr -d '\r' < code/gpu/of_steps_dyn.sh | bash -s coarse 4.9e-5 '1 2 3 5 8 12 16 20 25'"
PROJ=$(pwd)
LEVEL=${1:-coarse}
TEND=${2:-4.9e-5}
KEEP=${3:-1 2 3 5 8 12 16 20 25}
source /usr/lib/openfoam/openfoam2606/etc/bashrc
set -e
S=${4:-$HOME/hl3d/$LEVEL/euler_osc}        # source case; e.g. ~/hl3d_visc/coarse/lam_sine for the laminar solver
NAME=${5:-dynsteps}                         # folder of the exported steps in code/gpu/ref/<level>/
W=/tmp/gpuverify/$LEVEL/$NAME
rm -rf "$W"
mkdir -p "$W/constant"
cp -r "$S/0.orig" "$S/system" "$W/"
cp -r "$S/constant/polyMesh" "$W/constant/"
cp "$S"/constant/*Properties "$S"/constant/dynamicMeshDict "$W/constant/"
cd "$W"
# test motion z(t) [m]: 10, 2.5, -5, 5 and 0 m/s in turn, so that the pod velocity changes between steps
cat > constant/heaveMotion <<EOF
(
    (0.0 (0 0 0.0))
    (1.0e-6 (0 0 1.0e-5))
    (3.0e-6 (0 0 1.5e-5))
    (6.0e-6 (0 0 0.0))
    (2.0e-5 (0 0 7.0e-5))
    (1.0e-4 (0 0 7.0e-5))
    (1.0 (0 0 7.0e-5))
)
EOF
cp -r 0.orig 0
sed -i -e "s/^endTime .*/endTime         $TEND;/" \
       -e 's/^writeControl .*/writeControl    timeStep;/' \
       -e 's/^writeInterval .*/writeInterval   1;/' \
       -e 's/^purgeWrite .*/purgeWrite      0;/' \
       -e 's/^timePrecision .*/timePrecision   14;/' system/controlDict
cat >> system/controlDict <<EOF
functions
{
    writeExtra
    {
        type            writeObjects;
        libs            (utilityFunctionObjects);
        objects         (phi rhoU rhoE meshPhi);
        writeControl    timeStep;
        writeInterval   1;
        writeOption     anyWrite;
    }
}
EOF
setFields > log.setFields 2>&1
rhoCentralFoam > log.rhoCentralFoam 2>&1
D="$PROJ/code/gpu/ref/$LEVEL/$NAME"
rm -rf "$D"
mkdir -p "$D/points" "$D/000"
grep -E '^(Mean and max|deltaT|Time =)' log.rhoCentralFoam > "$D/log_steps.txt"
ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g > "$D/times.txt"
echo "steps written: $(wc -l < "$D/times.txt")"
cp constant/heaveMotion "$D/"
cp constant/polyMesh/points "$D/points/000"
cp 0/p 0/T 0/U "$D/000/"
k=0
while read -r t; do
    k=$((k + 1))
    cp "$t/polyMesh/points" "$(printf '%s/points/%03d' "$D" "$k")"
done < "$D/times.txt"
for k in $KEEP; do
    t=$(sed -n "${k}p" "$D/times.txt")
    [ -z "$t" ] && continue
    d=$(printf '%s/%03d' "$D" "$k")
    mkdir -p "$d"
    for f in p T U rho phi rhoU rhoE meshPhi; do [ -f "$t/$f" ] && cp "$t/$f" "$d/"; done
    echo "step $k: time $t: $(ls "$t" | tr '\n' ' ')"
done
grep -E 'GAMG.*cellDisplacement' log.rhoCentralFoam | head -3
grep -c 'ExecutionTime' log.rhoCentralFoam
tail -3 log.rhoCentralFoam | head -1
du -sh "$D"
