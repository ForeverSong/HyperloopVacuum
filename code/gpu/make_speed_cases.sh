#!/bin/bash
# Case descriptions of the static pair (+5 / -5 mm) at other pod speeds, for a level that exists in
# code/gpu/ref/<level>/ (mesh and deformed point fields are reused; only case.json and controlDict
# are made, with make_case.py). The 100 m/s case is not choked and runs to 1.1 s (window 0.7-1.1 s).
# The 150 m/s pair settles slowly: v150_*_long (copies with t_end 1.0, window 0.8-1.0 s) are used by
# speed_sweep.py where they exist.
# Run from the project root:
#   wsl -e bash -lc "tr -d '\r' < code/gpu/make_speed_cases.sh > /tmp/msc.sh && bash /tmp/msc.sh coarse '100 150 200 250 333' < /dev/null"
PROJ=$(pwd)
LEVEL=$1
SPEEDS=$2
set -e
MK="python3 $PROJ/code/cfd3d/make_case.py"
if [ -d "$HOME/hl3d_gpu/$LEVEL/mesh" ]; then
    MESH=$HOME/hl3d_gpu/$LEVEL/mesh
else
    MESH=$HOME/hl3d/$LEVEL/mesh_$LEVEL
fi
W=$HOME/hl3d_gpu/speeds_$LEVEL
mkdir -p "$W"
for V in $SPEEDS; do
    TE=""
    if [ "$V" -le 105 ]; then TE="--t-end 1.05"; fi
    for tag in zp5:0.005 zm5:-0.005; do
        c=v${V}_${tag%%:*}
        zs=${tag##*:}
        $MK run --mesh "$MESH" --out "$W/$c" --zs "$zs" --V "$V" $TE --np 1
        if [ "$V" -le 105 ]; then
            # not choked: no shock, the start-up waves leave at the speed of sound, and the pod is open to
            # the outlet. The outlet sends an expansion upstream from t = 0 (the tube mesh flares by 0.18 %
            # in its last metre) that reaches the tail at 280 m / (a - V) = 1.15 s; the reflections of the
            # start-up waves follow at 1.78 s (outlet) and 1.85 s (inlet). So: run to 1.1 s, window
            # 0.7-1.1 s (0.1 s windows scatter by 2 %, the wake is unsteady). Changed on 22 Dec 2026; the
            # coarse pair was run to 1.8 s before that.
            python3 - "$W/$c/case.json" <<EOF
import json, sys
d = json.load(open(sys.argv[1]))
d["t_end"], d["t_avg"] = 1.1, [0.7, 1.1]
json.dump(d, open(sys.argv[1], "w"), indent=2)
EOF
        fi
        D=$PROJ/code/gpu/ref/$LEVEL/$c
        mkdir -p "$D"
        cp "$W/$c/case.json" "$W/$c/system/controlDict" "$D/"
    done
done
echo "speed cases for $LEVEL done"
