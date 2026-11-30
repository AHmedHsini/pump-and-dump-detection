@echo off
REM Seulement la reproduction TF1 du SNN de [A1] + la table coin2id_a1.csv (etapes tf1 et mapping de run_all.py).
REM run_all.py trouve (ou cree) l'environnement conda separe snn_tf1 ; sinon definir TF1_PYTHON=chemin\vers\python.exe
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
del /q logs\TF1_TERMINE.txt 2>nul
".venv\Scripts\python.exe" -u run_all.py --steps tf1 mapping > logs\tf1_run.log 2>&1
if errorlevel 1 (
  echo ERREUR : voir logs\tf1_run.log
  exit /b 1
)
echo fini > logs\TF1_TERMINE.txt
echo TERMINE.
