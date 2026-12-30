#!/bin/bash
# Meshes and case descriptions of the third wave of GPU runs (24 Dec 2026); no flow solver is run.
#   - eccentricity at beta = 0.5: e0 = 0 and 0.20 m (rows of Table 7 of the manuscript; the base case has
#     e0 = 0.138 m, top gap 0.2 m), on the coarse (h0 = 0.10 m) and medium (0.07 m) mesh rules:
#     levels e000_c, e000_m, e200_c, e200_m
#   - blockage ratios 0.3, 0.4, 0.6 (top gap 0.2 m, as make_sweep_levels.sh) on the h0 = 0.05 m rule:
#     levels b03_h, b04_h, b06_h (third mesh level of each blockage ratio)
# The forced-heave cases of beta = 0.6 end at 1.39 s (the precursor shock is faster); the long versions are
# then made on the Windows side with  python code/gpu/make_long_cases.py LEVEL auto.
# Run from the project root:
#   wsl -e bash -lc "for f in make_level make_wave3_levels; do tr -d '\r' < code/gpu/\$f.sh > /tmp/\$f.sh; done; bash /tmp/make_wave3_levels.sh < /dev/null"
R=1.1554
LOGS=$HOME/hl3d_gpu/logs_wave3
mkdir -p "$LOGS"
one() {     # name h0 beta e0 [tdyn]
    echo "==== $1: beta $3, e0 $4, h0 $2  ($(date +%H:%M:%S))"
    if bash /tmp/make_level.sh "$1" "$2" 16 "$3" "$4" $5 < /dev/null > "$LOGS/$1.txt" 2>&1; then
        grep -E "cells:|Mesh OK|Failed" "$LOGS/$1.txt" | head -3
        tail -1 "$LOGS/$1.txt"
    else
        echo "FAILED: $1 (see $LOGS/$1.txt)"
        tail -5 "$LOGS/$1.txt"
    fi
}
for item in e000:0.0 e200:0.20; do
    tag=${item%%:*}
    e0=${item##*:}
    one "${tag}_c" 0.10 0.5 "$e0"
    one "${tag}_m" 0.07 0.5 "$e0"
done
for item in b03:0.3 b04:0.4 b06:0.6; do
    tag=${item%%:*}
    beta=${item##*:}
    e0=$(python3 -c "import math; print(f'{$R - $R*math.sqrt($beta) - 0.2:.6f}')")
    tdyn=""
    if [ "$tag" = "b06" ]; then tdyn=1.39; fi
    one "${tag}_h" 0.05 "$beta" "$e0" $tdyn
done
echo "wave 3 levels done ($(date +%H:%M:%S))"
