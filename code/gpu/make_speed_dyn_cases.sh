#!/bin/bash
# Case descriptions of the forced-heave pair (nine sines, as euler_osc / euler_ref) at other pod speeds,
# for a level that exists in code/gpu/ref/<level>/ (mesh and deformed point fields are reused; only
# case.json, controlDict and the heave table are made, with make_case.py).
# Each item is speed:t_end. make_case.py wants the precursor shock inside x > -290 m at t_end
# (1.31 s at 200 m/s, 1.43 s at 250 m/s); the runs themselves are then made longer on the Windows side
# with  python code/gpu/make_long_cases.py LEVEL auto v200_ref v200_osc ...  (to the return of the inlet
# reflection: 1.95 s at 200 m/s, 2.05 s at 250 m/s).
# Run from the project root:
#   wsl -e bash -lc "tr -d '\r' < code/gpu/make_speed_dyn_cases.sh > /tmp/msd.sh && bash /tmp/msd.sh coarse '200:1.3 250:1.4' < /dev/null"
PROJ=$(pwd)
LEVEL=$1
ITEMS=$2
set -e
MK="python3 $PROJ/code/cfd3d/make_case.py"
if [ -d "$HOME/hl3d_gpu/$LEVEL/mesh" ]; then
    MESH=$HOME/hl3d_gpu/$LEVEL/mesh
else
    MESH=$HOME/hl3d/$LEVEL/mesh_$LEVEL
fi
W=$HOME/hl3d_gpu/speeds_$LEVEL
mkdir -p "$W"
for it in $ITEMS; do
    V=${it%%:*}
    TE=${it##*:}
    $MK run --mesh "$MESH" --out "$W/v${V}_osc" --motion multisine --V "$V" --t-end "$TE" --np 1
    $MK run --mesh "$MESH" --out "$W/v${V}_ref" --motion multisine --ref --V "$V" --t-end "$TE" --np 1
    for c in v${V}_osc v${V}_ref; do
        D=$PROJ/code/gpu/ref/$LEVEL/$c
        mkdir -p "$D"
        cp "$W/$c/case.json" "$W/$c/system/controlDict" "$W/$c/constant/heaveMotion" "$D/"
    done
done
echo "forced-heave cases at other speeds for $LEVEL done"
