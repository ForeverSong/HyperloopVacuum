#!/bin/bash
# Run INSIDE Ubuntu (WSL2):
#
#   bash /mnt/c/path/to/HyperloopVacuum/code/cfd3d/5_rerun_euler.sh
#
# The three static Euler runs of the coarse set (euler_z0, euler_zp5, euler_zm5) all stopped at
# t = 0.028 s with a floating point exception in sqrt: temperature or pressure went negative
# somewhere. The two laminar runs went to 0.6 s. The Euler runs used maxCo 0.3; with second-order
# reconstruction this explicit central scheme stays positive only below about 0.25.
#
# The script starts itself in the background and returns at once. It
#   1. copies the force and probe files of the failed runs to diag_euler/ next to this script;
#   2. waits until the batch that is still running (run_all_local.sh) has finished;
#   3. keeps the logs and outputs of the failed runs in ~/hl3d/coarse/attempt_co0.3_vanLeer/;
#   4. writes the three Euler cases again with maxCo 0.2 and runs them one after another.
#      If a run stops again, all three are written again with the next, more robust setting
#      (maxCo 0.2 with the Minmod limiter, then maxCo 0.1 with Minmod) and run from the start,
#      so that the three runs share one set of numerics;
#   5. writes its progress to euler_rerun_report.txt next to this script every 10 minutes,
#      and coarse_status.txt (4_collect_logs.sh) at the end.
# Keep the Ubuntu window open (minimised is fine) and the PC awake.
#
# Environment: NP (MPI ranks, default 16), LADDER (default "0.2:vanLeer 0.2:Minmod 0.1:Minmod"),
# ROOT (default ~/hl3d/coarse), OF_BASHRC; for testing T_END (shorter runs) and FG=1 (foreground).

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${ROOT:-$HOME/hl3d/coarse}
REPORT="$HERE/euler_rerun_report.txt"
PIDF="$ROOT/.rerun_euler.pid"

if [ -z "${RERUN_BG:-}" ]; then
    [ -d "$ROOT/mesh_coarse" ] || { echo "$ROOT/mesh_coarse not found"; exit 1; }
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2> /dev/null; then
        echo "already running (PID $(cat "$PIDF")); progress: $REPORT"
        exit 0
    fi
    if [ -n "${FG:-}" ]; then
        RERUN_BG=1 bash "${BASH_SOURCE[0]}"
        exit $?
    fi
    RERUN_BG=1 nohup bash "${BASH_SOURCE[0]}" > "$ROOT/rerun_euler.log" 2>&1 &
    sleep 1
    echo "started in the background at $(date '+%F %T') (PID $!)."
    echo "It waits for the laminar run still going, then re-runs the three Euler cases (about 9-10 h)."
    echo "Keep this window open (minimised is fine) and the PC awake."
    echo "progress: ${REPORT}"
    echo "      or: tail -f ~/hl3d/coarse/rerun_euler.log"
    exit 0
fi

echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT
: > "$REPORT"
say() { echo "$*" | tee -a "$REPORT"; }

OF_BASHRC=${OF_BASHRC:-$(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc 2> /dev/null | sort -V | tail -1)}
set +u; source "$OF_BASHRC" > /dev/null 2>&1; set -u
command -v rhoCentralFoam > /dev/null || { say "OpenFOAM not found"; exit 1; }
export OMPI_MCA_rmaps_base_oversubscribe=1 OMPI_MCA_hwloc_base_binding_policy=none
NP=${NP:-16}
LADDER=${LADDER:-"0.2:vanLeer 0.2:Minmod 0.1:Minmod"}
CASES="euler_z0:0 euler_zp5:0.005 euler_zm5:-0.005"
TEND_OPT=""
[ -n "${T_END:-}" ] && TEND_OPT="--t-end $T_END"
mkdir -p "$HOME/cfd3d"
cp "$HERE"/make_case.py "$HERE"/run_matrix.py "$HERE"/post3d.py "$HOME/cfd3d/" 2> /dev/null
cd "$HOME/cfd3d" || exit 1

lastT() { tail -n 80 "$1/log.rhoCentralFoam" 2> /dev/null | grep '^Time = ' | tail -1 | sed 's/^Time = /t = /;s/$/ s/'; }
minmax_tail() {
    local f
    f=$(find "$1/postProcessing" -name 'fieldMinMax.dat' 2> /dev/null | head -1)
    [ -n "$f" ] && tail -n "${2:-8}" "$f" | cut -c1-260
}
setting_of() {   # attempt tag of an existing case, from its case.json
    python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print('co%g_%s' % (m.get('max_co', 0.3), m.get('limiter', 'vanLeer')))" \
        "$1/case.json" 2> /dev/null || echo unknown
}
keep() {         # keep logs and outputs of a case under attempt_<setting>/, delete the rest
    local src=$1 dst
    dst="$ROOT/attempt_$(setting_of "$src")/$(basename "$src")"
    rm -rf "$dst"; mkdir -p "$dst"
    cp -r "$src"/log.* "$src"/case.json "$dst"/ 2> /dev/null
    [ -d "$src/postProcessing" ] && cp -r "$src/postProcessing" "$dst"/
    rm -rf "$src"
}

say "5_rerun_euler.sh started $(date '+%F %T'); NP=$NP; settings to try: $LADDER"
say "OpenFOAM ${WM_PROJECT_VERSION:-?}"

# ------------------------------------------------------------------ 1. diagnostics of the failed runs
DIAG="$HERE/diag_euler"
mkdir -p "$DIAG"
for c in euler_z0 euler_zp5 euler_zm5; do
    d="$ROOT/$c"
    [ -f "$d/case.json" ] || continue
    tag=$(setting_of "$d")
    [ -d "$d/postProcessing" ] || continue
    cp "$d/postProcessing/forces/0/force.dat" "$DIAG/${c}_${tag}_force.dat" 2> /dev/null
    cp "$d/postProcessing/probes/0/p" "$DIAG/${c}_${tag}_probes_p.dat" 2> /dev/null
done
[ -f "$ROOT/lam100_zp5/postProcessing/probes/0/p" ] && \
    head -n 650 "$ROOT/lam100_zp5/postProcessing/probes/0/p" > "$DIAG/lam100_zp5_probes_p_first.dat"
say "copied the failed runs' force and probe files to $DIAG"

# ------------------------------------------------------------------ 2. wait for the batch still running
if pgrep -f run_all_local.sh > /dev/null; then
    say "$(date '+%F %T')  waiting for run_all_local.sh to finish (now: $(tail -n 1 "$ROOT/run_all.log" 2> /dev/null))"
    while pgrep -f run_all_local.sh > /dev/null; do sleep 60; done
    say "$(date '+%F %T')  run_all_local.sh has finished"
fi

# ------------------------------------------------------------------ check that the min/max monitor works
MINMAX_OPT=""
CHK="$ROOT/check_minmax"
rm -rf "$CHK"
python3 make_case.py run --mesh "$ROOT/mesh_coarse" --out "$CHK" --physics euler --np "$NP" --t-end 0.0003 > /dev/null
(cd "$CHK" && NP=$NP ./Allrun > /dev/null 2>&1)
if grep -q '^End' "$CHK/log.rhoCentralFoam" 2> /dev/null && [ -n "$(minmax_tail "$CHK" 1)" ]; then
    say "min/max monitor works"
else
    MINMAX_OPT="--no-minmax"
    say "min/max monitor did not work here; running without it"
    grep -i -m 5 -E "error|warning.*minMax" "$CHK/log.rhoCentralFoam" | sed 's/^/    /' | tee -a "$REPORT"
fi
rm -rf "$CHK"

# ------------------------------------------------------------------ 3-4. the runs, escalating the numerics
ok=0
TAG=""
for rung in $LADDER; do
    CO=${rung%%:*}; LIM=${rung##*:}; TAG="co${CO}_${LIM}"
    say ""
    say "==== $(date '+%F %T')  setting $TAG (maxCo $CO, limiter $LIM)"
    for cz in $CASES; do
        c=${cz%%:*}; zs=${cz##*:}
        [ -d "$ROOT/$c" ] && keep "$ROOT/$c"
        python3 make_case.py run --mesh "$ROOT/mesh_coarse" --out "$ROOT/$c" --physics euler --zs "$zs" \
            --np "$NP" --max-co "$CO" --limiter "$LIM" $MINMAX_OPT $TEND_OPT > /dev/null \
            || { say "writing $c failed"; exit 1; }
    done
    all_ok=1
    for cz in $CASES; do
        c=${cz%%:*}
        say "  $(date '+%F %T')  $c started"
        (cd "$ROOT/$c" && NP=$NP ./Allrun > /dev/null 2>&1) &
        pid=$!
        while kill -0 $pid 2> /dev/null; do
            for _ in $(seq 60); do sleep 10; kill -0 $pid 2> /dev/null || break; done
            kill -0 $pid 2> /dev/null && say "  $(date '+%T')  $c at $(lastT "$ROOT/$c")"
        done
        wait $pid
        rc=$?
        if [ $rc -eq 0 ] && grep -q '^End' "$ROOT/$c/log.rhoCentralFoam" 2> /dev/null; then
            say "  $(date '+%F %T')  $c finished ($(lastT "$ROOT/$c"))"
        else
            say "  $(date '+%F %T')  $c STOPPED at $(lastT "$ROOT/$c")"
            grep -E "Signal: Floating|FOAM FATAL|sigFpe::sigHandler" "$ROOT/$c/log.rhoCentralFoam" 2> /dev/null | head -n 3 \
                | cut -c1-200 | sed 's/^/      /' | tee -a "$REPORT"
            if [ -n "$(minmax_tail "$ROOT/$c" 1)" ]; then
                say "      last min/max records (time, field, min, location, ..., max, location, ...):"
                minmax_tail "$ROOT/$c" 8 | sed 's/^/      /' | tee -a "$REPORT"
            fi
            all_ok=0
            break
        fi
    done
    if [ $all_ok -eq 1 ]; then ok=1; break; fi
done

# ------------------------------------------------------------------ 5. summary
say ""
if [ $ok -eq 1 ]; then
    say "$(date '+%F %T')  all three Euler runs finished with $TAG."
else
    say "$(date '+%F %T')  every setting stopped; the logs are in ~/hl3d/coarse/attempt_*/."
fi
bash "$HERE/4_collect_logs.sh" > /dev/null 2>&1 && say "status written to $HERE/coarse_status.txt"
