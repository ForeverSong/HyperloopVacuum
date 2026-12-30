#!/bin/bash
# A mesh level with thinner cells on the pod: the cells next to the patch "pod" of an existing level are
# split PASSES times with OpenFOAM's refineWallLayer (each pass cuts the edges that leave the wall at
# FRACTION of their length, so three passes at 0.5 turn one cell of thickness h into h/8, h/8, h/4, h/2).
# Done for the three point fields of the level (heave 0, +5 mm, -5 mm), which must give the same topology.
# Serial, no flow solver, a few minutes. Works in ~/hl3d_gpu/<NAME>; reads code/gpu/ref/<SRC>/mesh only.
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/.../code/gpu/make_wall_level.sh coarse cw3 3 0.5
SRC=$1
NAME=$2
PASSES=${3:-3}
FRAC=${4:-0.5}
PATCHES=${5:-pod}
HERE="$(cd "$(dirname "$0")" && pwd)"
source /usr/lib/openfoam/openfoam2606/etc/bashrc
set -e
S="$HERE/ref/$SRC/mesh"
D="$HERE/ref/$NAME/mesh"
W=$HOME/hl3d_gpu/$NAME
mkdir -p "$W" "$D"
for z in z0 zp5 zm5; do
    c="$W/$z"
    rm -rf "$c"
    mkdir -p "$c/constant/polyMesh" "$c/system"
    cp "$S"/{faces,owner,neighbour,boundary} "$c/constant/polyMesh/"
    cp "$S/points_$z" "$c/constant/polyMesh/points"
    cat > "$c/system/controlDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application refineWallLayer; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1;
writeControl timeStep; writeInterval 1; writeFormat binary; writePrecision 16; writeCompression off;
timeFormat general; timePrecision 8; runTimeModifiable false;
EOF
    cat > "$c/system/fvSchemes" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; } divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }
EOF
    cat > "$c/system/fvSolution" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
EOF
    for k in $(seq 1 "$PASSES"); do
        refineWallLayer -case "$c" "($PATCHES)" "$FRAC" -overwrite > "$c/log.refine$k" 2>&1 < /dev/null
        grep -E "cells:|edges:" "$c/log.refine$k" | tr '\n' ' '
        echo " (pass $k, $z)"
    done
done
for f in faces owner neighbour; do
    for z in zp5 zm5; do
        cmp -s "$W/z0/constant/polyMesh/$f" "$W/$z/constant/polyMesh/$f" && echo "$f of $z: same as z0" || { echo "$f of $z DIFFERS from z0"; exit 1; }
    done
done
checkMesh -case "$W/z0" -constant > "$W/log.checkMesh" 2>&1 < /dev/null || true
grep -E "cells:|faces:|Mesh OK|Failed|non-orthogonality|skewness|aspect ratio|\*\*\*" "$W/log.checkMesh" | head -14
cp "$W"/z0/constant/polyMesh/{faces,owner,neighbour,boundary} "$D/"
for z in z0 zp5 zm5; do cp "$W/$z/constant/polyMesh/points" "$D/points_$z"; done
cp "$W/log.checkMesh" "$D/"
du -sh "$D"
echo "level $NAME done"
