#!/bin/bash
# Meshes and case descriptions for the 3D sweep of 22 Dec 2026 (no flow solver is run):
#   - blockage ratios 0.3, 0.4, 0.6 with the top gap kept at 0.2 m (e0 = R - R sqrt(beta) - 0.2, as
#     code/rom_param_sweep.py), on the coarse (h0 = 0.10 m) and medium (0.07 m) mesh rules;
#   - static pairs at 100, 150, 200, 250 and 333 m/s on the existing coarse and medium levels.
# Run from the project root:
#   wsl -e bash -lc "for f in make_level make_speed_cases make_sweep_levels; do tr -d '\r' < code/gpu/\$f.sh > /tmp/\$f.sh; done; bash /tmp/make_sweep_levels.sh < /dev/null"
set -e
R=1.1554
for item in b03:0.3 b04:0.4 b06:0.6; do
    tag=${item%%:*}
    beta=${item##*:}
    e0=$(python3 -c "import math; print(f'{$R - $R*math.sqrt($beta) - 0.2:.6f}')")
    for lev in c:0.10 m:0.07; do
        name=${tag}_${lev%%:*}
        h0=${lev##*:}
        echo "==== $name: beta $beta, e0 $e0, h0 $h0"
        bash /tmp/make_level.sh "$name" "$h0" 16 "$beta" "$e0" < /dev/null 2>&1 | tail -4
    done
done
for lev in coarse medium; do
    bash /tmp/make_speed_cases.sh "$lev" "100 150 200 250 333" < /dev/null 2>&1 | tail -3
done
echo "sweep levels done"
