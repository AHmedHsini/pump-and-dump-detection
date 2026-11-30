@echo off
REM Chaine complete du rapport = "make all" = python run_all.py
REM   donnees --full -> reproduction TF1 (env. conda separe snn_tf1) -> coin2id_a1.csv -> 11 notebooks -> figures du rapport
REM Premiere execution : plusieurs heures (entrainement TF1 sur CPU). Code de sortie non nul en cas d'echec.
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
del /q logs\TERMINE.txt logs\ECHEC.txt 2>nul
if not exist ".venv\Scripts\python.exe" (
  echo ERREUR : .venv absent. Creer l'environnement : py -3.12 -m venv .venv  puis relancer.
  exit /b 1
)
echo [0/1] Verification des paquets ... voir logs\pip.log
".venv\Scripts\python.exe" -m pip install -r requirements.txt > logs\pip.log 2>&1
if errorlevel 1 (
  echo ERREUR : installation des paquets impossible, voir logs\pip.log
  echo pip > logs\ECHEC.txt
  exit /b 1
)
echo [1/1] Chaine complete (run_all.py) ... voir logs\run_all.log
".venv\Scripts\python.exe" -u run_all.py > logs\run_all.log 2>&1
if errorlevel 1 (
  echo ERREUR : la chaine a echoue, voir la fin de logs\run_all.log
  echo run_all > logs\ECHEC.txt
  exit /b 1
)
echo fini > logs\TERMINE.txt
echo TERMINE. Resultats dans results\ et rapport_latex\figures\
