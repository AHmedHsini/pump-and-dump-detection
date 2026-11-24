@echo off
REM Lance les tests automatiques puis rejoue le notebook 10 (demo).
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
del /q logs\TERMINE_tests_10.txt 2>nul
".venv\Scripts\python.exe" -m pip install -q pytest > logs\tests.log 2>&1
".venv\Scripts\python.exe" -m pytest -q tests >> logs\tests.log 2>&1
".venv\Scripts\python.exe" -u run_all.py --no-download --only 10 > logs\run_10.log 2>&1
echo fini > logs\TERMINE_tests_10.txt
echo TERMINE.
pause
