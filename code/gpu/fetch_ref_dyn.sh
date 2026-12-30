#!/bin/bash
# Copy the OpenFOAM reference of the forced-heave pair of one level (motion table, case.json, forces)
# from ~/hl3d (read only) to code/gpu/ref/<level>/.
# Run from the project root:  wsl -e bash -lc "tr -d '\r' < code/gpu/fetch_ref_dyn.sh | bash -s coarse"
set -e
LEVEL=${1:-coarse}
S=$HOME/hl3d/$LEVEL
D=$(pwd)/code/gpu/ref/$LEVEL
for c in euler_osc euler_ref; do
    mkdir -p "$D/$c"
    cp "$S/$c/case.json" "$D/$c/"
    cp "$S/$c/constant/heaveMotion" "$D/$c/"
    cat "$S/$c"/postProcessing/forces/*/force.dat > "$D/$c/force.dat"
    echo "$c: force files $(ls "$S/$c"/postProcessing/forces | tr '\n' ' '), $(grep -vc '^#' "$D/$c/force.dat") samples, steps $(grep -c '^Time = ' "$S/$c/log.rhoCentralFoam")"
    cmp "$S/$c/constant/polyMesh/points" "$S/mesh_$LEVEL/constant/polyMesh/points" && echo "$c starts from the mesh at rest"
done
