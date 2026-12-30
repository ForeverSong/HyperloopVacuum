#!/bin/bash
# Copy the mesh of one level and the OpenFOAM reference results of the static Euler pair from
# ~/hl3d (read only) to code/gpu/ref/<level>/ on the Windows side.
# Run from the project root:  wsl -e bash -lc "tr -d '\r' < code/gpu/fetch_ref.sh | bash -s coarse"
set -e
LEVEL=${1:-coarse}
S=$HOME/hl3d/$LEVEL
D=$(pwd)/code/gpu/ref/$LEVEL
mkdir -p "$D/mesh"
cp "$S"/euler_zp5/constant/polyMesh/{faces,owner,neighbour,boundary} "$D/mesh/"
cp "$S"/euler_zp5/constant/polyMesh/points "$D/mesh/points_zp5"
cp "$S"/euler_zm5/constant/polyMesh/points "$D/mesh/points_zm5"
cp "$S"/mesh_"$LEVEL"/constant/polyMesh/points "$D/mesh/points_z0"
cmp "$S"/euler_zp5/constant/polyMesh/faces "$S"/euler_zm5/constant/polyMesh/faces && echo "faces identical in +5 and -5 mm cases"
for c in euler_zp5 euler_zm5; do
    mkdir -p "$D/$c/0.6"
    cp "$S/$c/case.json" "$D/$c/"
    cp "$S/$c/postProcessing/forces/0/force.dat" "$D/$c/"
    cp "$S/$c/postProcessing/probes/0/p" "$D/$c/probes_p"
    echo "$c time directories: $(ls -d "$S/$c"/0.* | xargs -n1 basename | tr '\n' ' ')"
    echo "$c fields at 0.6: $(ls "$S/$c/0.6" 2>/dev/null | tr '\n' ' ')"
    for f in p T U rho; do
        [ -f "$S/$c/0.6/$f" ] && cp "$S/$c/0.6/$f" "$D/$c/0.6/"
    done
    echo "$c steps: $(grep -c '^Time = ' "$S/$c/log.rhoCentralFoam"), last $(grep '^deltaT = ' "$S/$c/log.rhoCentralFoam" | tail -1)"
    grep -m1 -A12 '^Courant' "$S/$c/log.rhoCentralFoam" | head -14
done
echo "---- boundary"
sed -n '17,80p' "$D/mesh/boundary"
echo "---- headers"
for f in points_zp5 faces owner; do head -c 700 "$D/mesh/$f" | strings | sed -n '8,22p'; done
du -sh "$D"
