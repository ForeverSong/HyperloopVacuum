#!/bin/bash
# e0 = 0.069 m at beta = 0.5 (the middle eccentricity row of Table 8), coarse and medium rules
LOGS=$HOME/hl3d_gpu/logs_wave3
mkdir -p "$LOGS"
for lev in c:0.10 m:0.07; do
    name=e069_${lev%%:*}
    h0=${lev##*:}
    echo "==== $name ($(date +%H:%M:%S))"
    if bash /tmp/make_level.sh "$name" "$h0" 16 0.5 0.069 < /dev/null > "$LOGS/$name.txt" 2>&1; then
        grep -E "cells:|Mesh OK|Failed" "$LOGS/$name.txt" | head -2; tail -1 "$LOGS/$name.txt"
    else
        echo "FAILED: $name"; tail -5 "$LOGS/$name.txt"
    fi
done