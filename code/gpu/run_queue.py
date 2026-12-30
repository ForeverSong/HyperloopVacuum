"""Run GPU cases one after another. Cases that are finished (run.json present) are skipped, and an
interrupted case continues from its checkpoint where it has one, so the queue can be restarted.

  python code/gpu/run_queue.py                     cases from results_raw/gpu/queue.txt
  python code/gpu/run_queue.py static:medium:euler_zp5 dynamic:medium:euler_osc ...

Queue file: one case per line as kind:level:case, kind = static (run_static.py), dynamic
(run_dynamic.py) or coupled (run_coupled.py); lines starting with # are ignored. The file is read
again after every case, so cases can be appended while the queue runs.

Each case writes to results_raw/gpu/<level>/<case>/; its console output goes to
results_raw/gpu/<level>/log_<case>.txt, and one line per case to results_raw/gpu/queue_log.txt.
Only one queue runs at a time (results_raw/gpu/queue_pid.txt).

Start it as a process of its own (start_queue.bat), so that it does not end with the session that
started it.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
GPU = os.path.join(ROOT, "results_raw", "gpu")
SCRIPTS = dict(static="run_static.py", dynamic="run_dynamic.py", coupled="run_coupled.py")


def read_items(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]


def main(argv):
    qlog = os.path.join(GPU, "queue_log.txt")
    os.makedirs(GPU, exist_ok=True)
    # --lane=B: a second queue next to the first, with its own list queue_B.txt and its own process-id file
    # (the graphics card is about half used by one run). A case must stand in one list only.
    lane = next((a.split("=", 1)[1] for a in argv if a.startswith("--lane=")), "")
    sfx = "_" + lane if lane else ""
    qfile = os.path.join(GPU, f"queue{sfx}.txt")
    fixed = [a for a in argv if not a.startswith("--")]

    def say(s):
        line = time.strftime("%Y-%m-%d %H:%M:%S  ") + (f"[{lane}] " if lane else "") + s
        try:
            print(line, flush=True)
        except OSError:
            pass
        with open(qlog, "a") as f:
            f.write(line + "\n")

    # one queue at a time: queue_pid.txt holds the process id of the queue that is running
    pidfile = os.path.join(GPU, f"queue_pid{sfx}.txt")
    if os.path.exists(pidfile):
        try:
            old = int(open(pidfile).read().strip())
        except ValueError:
            old = -1
        if old > 0 and old != os.getpid():
            out = subprocess.run(["tasklist", "/FI", f"PID eq {old}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
            if "python" in out.lower():
                print(f"a queue is already running (process {old}); not starting a second one.\nProgress: {qlog}", flush=True)
                return
    with open(pidfile, "w") as f:
        f.write(str(os.getpid()))
    say(f"queue started (process {os.getpid()})")

    failed = set()
    while True:
        items = fixed if fixed else read_items(qfile)
        todo = None
        for it in items:
            kind, level, case = it.split(":")
            if it in failed or os.path.exists(os.path.join(GPU, level, case, "run.json")):
                continue
            todo = (it, kind, level, case)
            break
        if todo is None:
            break
        it, kind, level, case = todo
        os.makedirs(os.path.join(GPU, level), exist_ok=True)
        t0 = time.time()
        say(f"{it}: started")
        with open(os.path.join(GPU, level, f"log_{case}.txt"), "a") as log:
            res = subprocess.run([sys.executable, os.path.join(HERE, SCRIPTS[kind]), level, case],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if res.returncode != 0:
            failed.add(it)
        say(f"{it}: {'finished' if res.returncode == 0 else f'FAILED (exit code {res.returncode})'} after {(time.time() - t0) / 60:.1f} min")
    say("queue ended: " + ("all cases finished" if not failed else "FAILED: " + ", ".join(sorted(failed))))
    try:
        os.remove(pidfile)
    except OSError:
        pass


if __name__ == "__main__":
    main(sys.argv[1:])
