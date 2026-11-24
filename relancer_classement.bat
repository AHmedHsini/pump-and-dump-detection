@echo off
REM Relance seulement le classement (07, 08) et la demo (10).
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
del /q logs\TERMINE_classement.txt 2>nul
".venv\Scripts\python.exe" -u run_all.py --no-download --only 07 08 10 > logs\run_classement.log 2>&1
echo fini > logs\TERMINE_classement.txt
echo TERMINE.
pause
