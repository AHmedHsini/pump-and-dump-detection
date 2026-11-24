@echo off
REM Lance toute la chaine : donnees completes (famille B) puis les 11 notebooks.
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
del /q logs\TERMINE.txt 2>nul
echo [0/2] Verification des paquets ... voir logs\pip.log
".venv\Scripts\python.exe" -m pip install -r requirements.txt > logs\pip.log 2>&1
echo [1/2] Telechargement des donnees (--full) ... voir logs\download.log
".venv\Scripts\python.exe" -u data\download_data.py --full > logs\download.log 2>&1
echo [2/2] Execution des 11 notebooks ... voir logs\run_all.log
".venv\Scripts\python.exe" -u run_all.py --no-download > logs\run_all.log 2>&1
echo fini > logs\TERMINE.txt
echo TERMINE. Resultats dans results\
pause
