#!/bin/bash
# Copy the OpenFOAM results of the laminar static pair (lamM_zp5, lamM_zm5: laminar, Minmod, Courant 0.2)
# to code/gpu/ref/<level>/. The source cases in ~/hl3d are only read.
#   bash code/gpu/fetch_ref_laminar.sh [level]
set -e
LEVEL=${1:-coarse}
S=~/hl3d/$LEVEL
D="$(cd "$(dirname "$0")" && pwd)/ref/$LEVEL"
for c in lamM_zp5 lamM_zm5; do
    mkdir -p "$D/$c/0.6"
    cp "$S/$c/case.json" "$D/$c/case_of.json"
    cp "$S/$c/postProcessing/forces/0/force.dat" "$D/$c/"
    cp "$S/$c/postProcessing/probes/0/p" "$D/$c/probes_p"
    cp "$S/$c/0.6/p" "$D/$c/0.6/"
    ls -la "$D/$c" "$D/$c/0.6"
done
