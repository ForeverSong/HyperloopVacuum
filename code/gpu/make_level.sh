#!/bin/bash
# A new mesh level for the GPU solver, made with the same OpenFOAM tools and settings as the levels
# in ~/hl3d (code/cfd3d/make_case.py): blockMesh + snappyHexMesh, the two statically deformed point
# fields (+5 and -5 mm, moveDynamicMesh) and the case descriptions of the static and forced-heave runs.
# No flow solver is run. Works in ~/hl3d_gpu/<name>; ~/hl3d is not touched.
# Run from the project root:
#   wsl -e bash -lc "tr -d '\r' < code/gpu/make_level.sh > /tmp/make_level.sh && bash /tmp/make_level.sh h05 0.05 < /dev/null"
#   ... bash /tmp/make_level.sh b03_c 0.10 16 0.3 0.323     (another pod: blockage ratio and eccentricity)
# (run it from a file, not from standard input: mpirun reads standard input and would swallow the script)
PROJ=$(pwd)
NAME=$1
H0=$2
NP=${3:-16}
BETA=$4
E0=$5
TDYN=$6          # end time of the forced-heave runs, if not the 1.4 s of make_case.py (precursor shock must stay in the domain)
source /usr/lib/openfoam/openfoam2606/etc/bashrc
set -e
ROOT=$HOME/hl3d_gpu/$NAME
MK="python3 $PROJ/code/cfd3d/make_case.py"
MKMESH=$MK
if [ -n "$BETA" ]; then
    MKMESH="python3 $PROJ/code/gpu/make_case_geo.py $BETA $E0"
fi
mkdir -p "$ROOT"
cd "$ROOT"
if [ ! -f mesh/constant/polyMesh/owner ]; then
    $MKMESH mesh --level "$H0" --out mesh --np "$NP"
    (cd mesh && NP=$NP ./Allrun)
fi
grep -E "cells:|Mesh OK|Failed" mesh/log.checkMesh | head -4
for tag in zp5:0.005 zm5:-0.005; do
    c=${tag%%:*}
    zs=${tag##*:}
    $MK run --mesh mesh --out "euler_$c" --zs "$zs" --np 1
    cd "euler_$c"
    if [ ! -f deform_case/1/polyMesh/points ]; then
        # static offset: deform the base mesh, as the Allrun of the run case does
        rm -rf deform_case
        mkdir -p deform_case/0 deform_case/system deform_case/constant
        cp -r ../mesh/constant/polyMesh deform_case/constant/
        cp deform/dynamicMeshDict deform_case/constant/
        cp deform/pointDisplacement deform_case/0/
        cp deform/controlDict deform_case/system/
        cp system/fvSchemes system/fvSolution deform_case/system/
        moveDynamicMesh -case deform_case > log.deform 2>&1
    fi
    cd ..
done
TE=""
if [ -n "$TDYN" ]; then TE="--t-end $TDYN"; fi
$MK run --mesh mesh --out euler_osc --motion multisine $TE --np 1
$MK run --mesh mesh --out euler_ref --motion multisine --ref $TE --np 1
D=$PROJ/code/gpu/ref/$NAME
mkdir -p "$D/mesh"
cp mesh/constant/polyMesh/{faces,owner,neighbour,boundary} "$D/mesh/"
cp mesh/constant/polyMesh/points "$D/mesh/points_z0"
cp euler_zp5/deform_case/1/polyMesh/points "$D/mesh/points_zp5"
cp euler_zm5/deform_case/1/polyMesh/points "$D/mesh/points_zm5"
cp mesh/log.checkMesh mesh/case.json "$D/mesh/"
for c in euler_zp5 euler_zm5 euler_osc euler_ref; do
    mkdir -p "$D/$c"
    cp "$c/case.json" "$c/system/controlDict" "$D/$c/"
    [ -f "$c/constant/heaveMotion" ] && cp "$c/constant/heaveMotion" "$D/$c/"
done
du -sh "$D"
echo "level $NAME done"
