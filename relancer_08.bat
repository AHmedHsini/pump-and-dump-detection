@echo off
REM Relance seulement le notebook 08 (deep learning + SNN_S).
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
del /q logs\TERMINE_08.txt 2>nul
".venv\Scripts\python.exe" -u run_all.py --no-download --only 08 > logs\run_08.log 2>&1
echo fini > logs\TERMINE_08.txt
echo TERMINE.
pause
