#!/usr/bin/env bash
# 7_export_mesh.sh -- export the 3D meshes for the mesh figure of the manuscript.
#
# For the coarse and medium meshes (~/hl3d/<level>/mesh_<level>) this writes, into
# code/cfd3d/exports/mesh_vtk/<level>/, the faces of the symmetry plane y = 0 and of the pod
# surface as legacy ASCII VTK, plus the checkMesh report of each mesh.
# It works on a copy in /tmp and changes nothing in the cases. Takes a few minutes.
#
# Run in Ubuntu (WSL):
#   bash /mnt/c/path/to/HyperloopVacuum/code/cfd3d/7_export_mesh.sh
set -u
WORK=${WORK:-$HOME/hl3d}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/exports/mesh_vtk"
OF_BASHRC=${OF_BASHRC:-$(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc 2> /dev/null | sort -V | tail -1)}
set +u; source "$OF_BASHRC"; set -u
mkdir -p "$OUT"
LOG="$OUT/export_log.txt"; : > "$LOG"
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
say "OpenFOAM ${WM_PROJECT_VERSION:-?} from $OF_BASHRC"

for level in coarse medium; do
    M="$WORK/$level/mesh_$level"
    if [ ! -d "$M" ]; then say "$level: no mesh case at $M, skipped"; continue; fi
    T="/tmp/meshvtk_$level"; rm -rf "$T"; mkdir -p "$T"
    cp -r "$M/system" "$M/constant" "$T/"
    if ! ls "$T"/constant/polyMesh/faces* > /dev/null 2>&1; then
        if ls -d "$M"/processor* > /dev/null 2>&1; then
            say "$level: mesh is decomposed, reconstructing a copy"
            cp -r "$M"/processor* "$T/"
            if ! reconstructParMesh -case "$T" -constant > "$T/log.reconstructParMesh" 2>&1; then
                cp "$T/log.reconstructParMesh" "$OUT/reconstructParMesh_$level.log"
                say "$level: reconstructParMesh failed (log copied)"; continue
            fi
        else
            say "$level: no polyMesh in $M"; continue
        fi
    fi
    if checkMesh -case "$T" -constant > "$OUT/checkMesh_$level.log" 2>&1; then
        say "$level: checkMesh done"
    else
        say "$level: checkMesh returned an error (see checkMesh_$level.log)"
    fi
    ok=0
    for opts in "-constant -no-internal" "-constant -noInternal" "-time constant -no-internal"; do
        if foamToVTK -case "$T" $opts -patches '(symmetry pod)' -legacy -ascii > "$T/log.foamToVTK" 2>&1; then
            ok=1; break
        fi
    done
    cp "$T/log.foamToVTK" "$OUT/foamToVTK_$level.log"
    if [ $ok -eq 0 ]; then say "$level: foamToVTK failed (log copied)"; continue; fi
    rm -rf "$OUT/$level"; mkdir -p "$OUT/$level"
    find "$T/VTK" -name "*.vtk" -exec cp {} "$OUT/$level/" \;
    say "$level: $(ls "$OUT/$level" | tr '\n' ' ')  ($(du -sh "$OUT/$level" | cut -f1))"
done
say "finished; files in $OUT"
