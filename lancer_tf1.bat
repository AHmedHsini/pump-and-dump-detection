@echo off
REM Reproduction du SNN original de [A1] (TensorFlow 1) dans un environnement conda separe.
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist logs mkdir logs
del /q logs\TF1_TERMINE.txt 2>nul
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" > logs\tf1_env.log 2>&1
call conda env list | findstr /c:"snn_tf1" >nul || call conda create -y -n snn_tf1 -c conda-forge python=3.7 pip >> logs\tf1_env.log 2>&1
call conda activate snn_tf1 >> logs\tf1_env.log 2>&1
REM installe (ou complete) les paquets pip si TensorFlow 1.15 manque
python -c "import tensorflow" >nul 2>&1 || python -m pip install --no-cache-dir tensorflow==1.15.0 protobuf==3.20.3 numpy==1.18.5 pandas==1.3.5 scikit-learn==0.24.2 gdown==4.7.1 >> logs\tf1_env.log 2>&1
python -c "import tensorflow as tf; print('TF', tf.__version__)" >> logs\tf1_env.log 2>&1
python -u reproduction_tf1\run_tf1.py > logs\tf1_run.log 2>&1
".venv\Scripts\python.exe" -u reproduction_tf1\extract_coin_mapping.py > logs\tf1_mapping.log 2>&1
echo fini > logs\TF1_TERMINE.txt
echo TERMINE.
pause
