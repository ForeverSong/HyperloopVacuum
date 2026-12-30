@echo off
rem Start (or restart) the GPU queue as a process of its own: double-click this file.
rem The cases are listed in results_raw\gpu\queue.txt. Finished cases are skipped and an interrupted
rem case continues from its checkpoint, so it is safe to run this again after a stop.
rem It refuses to start while a queue is already running. Keep the window open until it ends.
rem Progress: results_raw\gpu\queue_log.txt
cd /d "%~dp0\..\.."
python code\gpu\run_queue.py
echo.
echo The last lines of the queue log:
powershell -NoProfile -Command "Get-Content results_raw\gpu\queue_log.txt -Tail 14"
pause
