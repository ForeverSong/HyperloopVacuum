#!/usr/bin/env bash
# 8_export_fields.sh -- export flow fields of finished 3D runs for the contour figures.
#
# For each case below this writes, into code/cfd3d/exports/fields/<level>_<case>/:
#   symmetry_<t>.vtk       faces of the symmetry plane y = 0 with p, U, T, rho (legacy ASCII VTK)
#   cuts/<t>/<f>_x<x>.raw  cross-sections x = const (face centres and values, cell values, no interpolation)
# for the last three written times. It works on copies in /tmp and changes nothing in ~/hl3d.
#
# Run in Ubuntu (WSL):
#   bash /mnt/c/path/to/HyperloopVacuum/code/cfd3d/8_export_fields.sh
set -u
WORK=${WORK:-$HOME/hl3d}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/exports/fields"
OF_BASHRC=${OF_BASHRC:-$(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc 2> /dev/null | sort -V | tail -1)}
set +u; source "$OF_BASHRC"; set -u
mkdir -p "$OUT"
LOG="$OUT/export_log.txt"; : > "$LOG"
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
say "OpenFOAM ${WM_PROJECT_VERSION:-?} from $OF_BASHRC"

CASES="medium/euler_z0 medium/euler_zp5 medium/euler_zm5 coarse/euler_zp5 coarse/euler_zm5 coarse/v200_zp5 coarse/v200_zm5 coarse/v100_zp5 coarse/v100_zm5"
XCUTS="0.5 1.0 2.0 4.0 10.0 17.5 18.5 19.5"

for c in $CASES; do
    S="$WORK/$c"
    tag="${c/\//_}"
    if [ ! -d "$S" ]; then say "$c: missing, skipped"; continue; fi
    times=$(ls -d "$S"/[0-9]* 2> /dev/null | xargs -n1 basename | grep -v orig | sort -g | awk '$1 > 0' | tail -3)
    if [ -z "$times" ]; then say "$c: no reconstructed times, skipped"; continue; fi
    T="/tmp/hl3d_fields/$tag"; rm -rf "$T"; mkdir -p "$T"
    cp -r "$S/system" "$S/constant" "$T/"
    tlist=$(echo $times | tr ' ' ',')
    # the reconstructed times in the case hold p only: reconstruct U, T, rho from a copy of
    # the processor directories (same mesh as the reconstructed p)
    for P in "$S"/processor*; do
        n=$(basename "$P"); mkdir -p "$T/$n"
        cp -r "$P/constant" "$T/$n/"
        for t in $times; do [ -d "$P/$t" ] && cp -r "$P/$t" "$T/$n/"; done
    done
    if ! reconstructPar -case "$T" -time "$tlist" -fields '(p U T rho)' > "$T/log.reconstructPar" 2>&1; then
        say "$c: reconstructPar failed, using the reconstructed p only"
        for t in $times; do cp -r "$S/$t" "$T/"; done
    fi
    rm -rf "$T"/processor*

    # symmetry plane with fields
    ok=0
    for opts in "-no-internal" "-noInternal"; do
        if foamToVTK -case "$T" -time "$tlist" $opts -patches '(symmetry)' -fields '(p U T rho)' -legacy -ascii > "$T/log.foamToVTK" 2>&1; then
            ok=1; break
        fi
    done
    D="$OUT/$tag"; rm -rf "$D"; mkdir -p "$D/cuts"
    cp "$T/log.foamToVTK" "$D/"
    if [ $ok -eq 1 ]; then
        for f in $(find "$T/VTK" -name "symmetry*.vtk"); do
            n=$(basename "$f"); cp "$f" "$D/$n"
        done
    else
        say "$c: foamToVTK failed (log copied)"
    fi

    # cross-sections
    {
        echo 'FoamFile { version 2.0; format ascii; class dictionary; object cutsDict; }'
        echo 'functions {'
        echo ' cuts {'
        echo '  type surfaces; libs (sampling); writeControl writeTime;'
        echo '  surfaceFormat raw; fields (p U T rho); interpolationScheme cell;'
        echo '  surfaces {'
        for x in $XCUTS; do
            echo "   x$x { type cuttingPlane; planeType pointAndNormal; pointAndNormalDict { point ($x 0 0); normal (1 0 0); } interpolate false; }"
        done
        echo '  }'
        echo ' }'
        echo '}'
    } > "$T/system/cutsDict"
    if postProcess -case "$T" -dict system/cutsDict -fields '(p U T rho)' -time "$tlist" > "$T/log.cuts" 2>&1; then
        cp -r "$T/postProcessing/cuts/"* "$D/cuts/" 2> /dev/null
    else
        say "$c: cutting planes failed (log copied)"
    fi
    cp "$T/log.cuts" "$D/"
    say "$c: times $tlist -> $(ls "$D" | tr '\n' ' ') ($(du -sh "$D" | cut -f1))"
    rm -rf "$T"
done
say "finished; files in $OUT"
