#!/bin/bash
# Case descriptions of single-frequency forced-heave runs on an existing level (amplitude check):
# the pod heaves at one frequency with a given amplitude; the reference run is euler_ref of the level.
# Run from the project root:
#   wsl -e bash -lc "tr -d '\r' < code/gpu/make_sine_cases.sh > /tmp/msine.sh && bash /tmp/msine.sh coarse 8.86 'a:0.00035 b:0.0035' < /dev/null"
PROJ=$(pwd)
LEVEL=$1
FREQ=$2
ITEMS=$3
set -e
MK="python3 $PROJ/code/cfd3d/make_case.py"
if [ -d "$HOME/hl3d_gpu/$LEVEL/mesh" ]; then
    MESH=$HOME/hl3d_gpu/$LEVEL/mesh
else
    MESH=$HOME/hl3d/$LEVEL/mesh_$LEVEL
fi
W=$HOME/hl3d_gpu/sine_$LEVEL
mkdir -p "$W"
for it in $ITEMS; do
    c=sine${it%%:*}_osc
    amp=${it##*:}
    $MK run --mesh "$MESH" --out "$W/$c" --motion sine --freq "$FREQ" --amp "$amp" --t-end 1.35 --np 1
    D=$PROJ/code/gpu/ref/$LEVEL/$c
    mkdir -p "$D"
    cp "$W/$c/case.json" "$W/$c/system/controlDict" "$W/$c/constant/heaveMotion" "$D/"
done
echo "sine cases for $LEVEL done"
