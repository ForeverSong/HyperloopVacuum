#!/bin/bash
# First time steps of an OpenFOAM case with every step written, for a cell-by-cell comparison with
# the GPU solver. Works on a copy in /tmp/gpuverify; ~/hl3d is only read.
# Run from the project root:
#   wsl -e bash -lc "tr -d '\r' < code/gpu/of_steps.sh | bash -s coarse euler_zp5 9e-6 '1 2 5 10 15'"
# With a fifth argument (vanLeer) the limiter of the copy is changed from Minmod to it and the
# fields go to ref/<level>/steps_<case>_<limiter>.
PROJ=$(pwd)
LEVEL=${1:-coarse}
CASE=${2:-euler_zp5}
TEND=${3:-9e-6}
KEEP=${4:-1 2 5 10 15}
LIM=${5:-}
source /usr/lib/openfoam/openfoam2606/etc/bashrc
set -e
S=$HOME/hl3d/$LEVEL/$CASE
W=/tmp/gpuverify/$LEVEL/$CASE${LIM:+_$LIM}
rm -rf "$W"
mkdir -p "$W/constant"
cp -r "$S/0.orig" "$S/system" "$W/"
cp -r "$S/constant/polyMesh" "$W/constant/"
cp "$S"/constant/*Properties "$W/constant/"
cd "$W"
cp -r 0.orig 0
if [ -n "$LIM" ]; then sed -i "s/Minmod/$LIM/g" system/fvSchemes; grep reconstruct system/fvSchemes; fi
# every step is written, so the time step is not adjusted to write times
sed -i -e "s/^endTime .*/endTime         $TEND;/" \
       -e 's/^writeControl .*/writeControl    timeStep;/' \
       -e 's/^writeInterval .*/writeInterval   1;/' \
       -e 's/^purgeWrite .*/purgeWrite      0;/' \
       -e 's/^timePrecision .*/timePrecision   14;/' system/controlDict
# also write the mass flux and the conserved fields (not written by default), boundary values included
cat >> system/controlDict <<EOF
functions
{
    writeExtra
    {
        type            writeObjects;
        libs            (utilityFunctionObjects);
        objects         (phi rhoU rhoE);
        writeControl    timeStep;
        writeInterval   1;
        writeOption     anyWrite;
    }
}
EOF
setFields > log.setFields 2>&1
rhoCentralFoam > log.rhoCentralFoam 2>&1
D="$PROJ/code/gpu/ref/$LEVEL/steps_$CASE${LIM:+_$LIM}"
rm -rf "$D"
mkdir -p "$D"
grep -E '^(Mean and max|deltaT|Time =)' log.rhoCentralFoam > "$D/log_steps.txt"
ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g > "$D/times.txt"
echo "steps written: $(wc -l < "$D/times.txt")"
mkdir -p "$D/000"
cp 0/p 0/T 0/U "$D/000/"
for k in $KEEP; do
    t=$(sed -n "${k}p" "$D/times.txt")
    [ -z "$t" ] && continue
    d=$(printf '%s/%03d' "$D" "$k")
    mkdir -p "$d"
    cp "$t"/{p,T,U,rho} "$d/"
    for f in phi rhoU rhoE; do [ -f "$t/$f" ] && cp "$t/$f" "$d/"; done
    ls "$t" | tr "\n" " "
    echo "step $k: time $t"
done
cp postProcessing/forces/0/force.dat "$D/" 2>/dev/null || true
du -sh "$D"
