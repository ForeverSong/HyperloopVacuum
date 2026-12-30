#!/bin/bash
# Run INSIDE Ubuntu (WSL2), once:
#
#   bash /mnt/c/path/to/HyperloopVacuum/code/cfd3d/6_queue.sh
#
# Works through queue.txt (next to this script) on this PC, one run at a time on NP ranks (default 16),
# after the runs already going (5_rerun_euler.sh, run_all_local.sh) have finished. It starts itself in the
# background and returns at once.
#
# queue.txt is read again before every run, so runs can be added, removed or reordered while the queue
# works. A run whose case has finished, or has failed (a file .failed in its folder), is skipped; a run
# that was interrupted (PC restarted, window closed) continues from its last written time when the queue
# is started again. A missing mesh level is meshed first.
#
# After every run, and every 2 hours, it writes results_3d.txt next to this script: every run with its
# status, the static stiffness of every finished +/- pair, the forced-heave derivatives, and summaries.
# Progress goes to queue_status.txt next to this script every 10 minutes.
#
#   bash 6_queue.sh          start (does nothing if it is already running)
#   bash 6_queue.sh stop     stop after the run in progress has finished
#
# Keep the Ubuntu window open (minimised is fine) and the PC awake.
# Environment: NP, WORK (default ~/hl3d), OF_BASHRC; for testing FG=1 (foreground) and MPIRUN.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK=${WORK:-$HOME/hl3d}
QUEUE="$HERE/queue.txt"
STATUS="$HERE/queue_status.txt"
RESULTS="$HERE/results_3d.txt"
PIDF="$WORK/.queue.pid"
STOPF="$WORK/.queue_stop"
CODE="$HOME/cfd3d"
mkdir -p "$WORK"

if [ "${1:-}" = "stop" ]; then
    touch "$STOPF"
    echo "the queue will stop after the run in progress has finished"
    exit 0
fi
if [ -z "${QUEUE_BG:-}" ]; then
    [ -f "$QUEUE" ] || { echo "$QUEUE not found"; exit 1; }
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2> /dev/null; then
        echo "the queue is already running (PID $(cat "$PIDF")); progress: $STATUS"
        exit 0
    fi
    rm -f "$STOPF"
    if [ -n "${FG:-}" ]; then
        QUEUE_BG=1 bash "${BASH_SOURCE[0]}"
        exit $?
    fi
    QUEUE_BG=1 nohup bash "${BASH_SOURCE[0]}" > "$WORK/queue.log" 2>&1 &
    sleep 1
    echo "queue started in the background at $(date '+%F %T') (PID $!)."
    echo "It waits for the runs already going, then works through queue.txt."
    echo "Keep this window open (minimised is fine) and the PC awake."
    echo "progress: $STATUS"
    echo "results:  $RESULTS"
    exit 0
fi

echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT
say() { echo "$(date '+%F %T')  $*" | tee -a "$STATUS"; }

OF_BASHRC=${OF_BASHRC:-$(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc 2> /dev/null | sort -V | tail -1)}
set +u; source "$OF_BASHRC" > /dev/null 2>&1; set -u
command -v rhoCentralFoam > /dev/null || { say "OpenFOAM not found"; exit 1; }
export OMPI_MCA_rmaps_base_oversubscribe=1 OMPI_MCA_hwloc_base_binding_policy=none
NP=${NP:-16}

sync_code() {
    mkdir -p "$CODE"
    cp "$HERE"/make_case.py "$HERE"/post3d.py "$HERE"/run_matrix.py "$HERE"/queue_tool.py \
       "$HERE"/rom_reference_Kt.csv "$CODE"/ 2> /dev/null
}
results() {
    sync_code
    (cd "$CODE" && timeout 900 python3 queue_tool.py results "$WORK" "$RESULTS") >> "$WORK/queue.log" 2>&1
}
busy() {
    pgrep -x rhoCentralFoam > /dev/null && return 0
    pgrep -x snappyHexMesh > /dev/null && return 0
    pgrep -f run_all_local.sh > /dev/null && return 0
    local f
    for f in "$WORK"/*/.rerun_euler.pid; do
        [ -f "$f" ] && kill -0 "$(cat "$f")" 2> /dev/null && return 0
    done
    return 1
}

say "queue started; NP=$NP; OpenFOAM ${WM_PROJECT_VERSION:-?}"
sync_code
results
say "results so far written to $RESULTS"
if busy; then
    say "waiting for the runs already going to finish"
    n=0
    while busy; do
        sleep 60
        n=$((n + 1))
        [ $((n % 120)) -eq 0 ] && results
    done
    say "nothing else is running now"
fi
results

while true; do
    if [ -f "$STOPF" ]; then
        rm -f "$STOPF"
        say "stop requested: queue stopped"
        break
    fi
    sync_code
    job=$(cd "$CODE" && python3 queue_tool.py next "$QUEUE" "$WORK" 2>> "$STATUS")
    if [ -z "$job" ]; then
        say "queue empty: every run in queue.txt has finished or failed"
        break
    fi
    IFS=$'\t' read -r name level phys mode args <<< "$job"
    case_dir="$WORK/$level/$name"
    mesh="$WORK/$level/mesh_$level"

    # mesh level, if missing
    if ! grep -q "Mesh OK" "$mesh/log.checkMesh" 2> /dev/null; then
        say "meshing level $level on $NP ranks"
        rm -rf "$mesh"
        (cd "$CODE" && python3 make_case.py mesh --level "$level" --out "$mesh" --np "$NP" > /dev/null) \
            && (cd "$mesh" && NP=$NP ./Allrun > /dev/null 2>&1)
        if ! grep -q "Mesh OK" "$mesh/log.checkMesh" 2> /dev/null; then
            say "meshing level $level FAILED (see ~/hl3d/$level/mesh_$level/log.*); queue stopped"
            break
        fi
        say "mesh $level ready:$(grep -m1 'cells:' "$mesh/log.checkMesh" | sed 's/  */ /g')"
    fi

    if [ "$mode" = "run" ]; then
        rm -rf "$case_dir"
        # shellcheck disable=SC2086
        if ! (cd "$CODE" && python3 make_case.py run --mesh "$mesh" --out "$case_dir" --physics "$phys" \
                --np "$NP" $args > /dev/null 2>> "$STATUS"); then
            mkdir -p "$case_dir" && touch "$case_dir/.failed"
            say "$level/$name: writing the case failed; skipped"
            continue
        fi
        script=Allrun
    else
        script=Allcontinue
    fi
    say "$level/$name: started ($phys $args; $script)"
    (cd "$case_dir" && NP=$NP ./$script > /dev/null 2>&1) &
    pid=$!
    n=0
    while kill -0 $pid 2> /dev/null; do
        for _ in $(seq 60); do sleep 10; kill -0 $pid 2> /dev/null || break; done
        if kill -0 $pid 2> /dev/null; then
            say "  $level/$name: $(cd "$CODE" && python3 queue_tool.py eta "$case_dir")"
            n=$((n + 1))
            [ $((n % 12)) -eq 0 ] && results
        fi
    done
    wait $pid
    rc=$?
    if [ $rc -eq 0 ] && grep -q '^End' "$case_dir"/log.rhoCentral*Foam 2> /dev/null; then
        say "$level/$name: finished"
    else
        touch "$case_dir/.failed"
        say "$level/$name: STOPPED at $(cd "$CODE" && python3 queue_tool.py eta "$case_dir")"
        grep -h -E "Signal: Floating|FOAM FATAL|sigFpe::sigHandler" "$case_dir"/log.rhoCentral*Foam 2> /dev/null \
            | head -n 3 | cut -c1-200 | sed 's/^/      /' | tee -a "$STATUS"
        f=$(find "$case_dir/postProcessing" -name fieldMinMax.dat 2> /dev/null | head -1)
        [ -n "$f" ] && tail -n 4 "$f" | cut -c1-240 | sed 's/^/      /' | tee -a "$STATUS"
    fi
    results
done
results
say "queue finished; results in $RESULTS"
