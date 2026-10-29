@echo off
title Review Intelligence NLP
cd /d E:\review-intelligence-nlp

set PYTHON_EXE=C:\Users\khade\.conda\envs\review-mlops\python.exe

echo Checking Docker Desktop...
docker info >nul 2>&1
if errorlevel 1 (
    echo Docker Desktop is not ready. Open Docker Desktop and try again.
    pause
    exit /b 1
)

echo Starting Docker services (FastAPI, Prometheus, Grafana)...
docker compose up -d
if errorlevel 1 (
    echo Docker services failed to start.
    pause
    exit /b 1
)

echo Checking MLflow Tracking Server on port 5000...
%PYTHON_EXE% -c "import socket, sys; s = socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', 5000)))" >nul 2>&1
if errorlevel 1 (
    echo Starting MLflow Tracking Server...
    start "MLflow Server" /min cmd /c "cd /d E:\review-intelligence-nlp && %PYTHON_EXE% -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --host 127.0.0.1"
) else (
    echo MLflow Tracking Server is already running on port 5000.
)

echo Checking Streamlit port...
%PYTHON_EXE% -c "import socket, sys; s = socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', 8501)))" >nul 2>&1
if not errorlevel 1 (
    echo A dashboard is already running on port 8501.
    start "" http://localhost:8501
    exit /b 0
)

echo Starting ReviewIQ dashboard...
start "ReviewIQ Dashboard" cmd /k "cd /d E:\review-intelligence-nlp && %PYTHON_EXE% -m streamlit run dashboard\app.py --server.port 8501"

echo Waiting for dashboard...
for /l %%i in (1,1,20) do (
    %PYTHON_EXE% -c "import socket, sys; s = socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', 8501)))" >nul 2>&1
    if not errorlevel 1 goto dashboard_ready
    timeout /t 1 /nobreak >nul
)

echo Dashboard did not start. Check the ReviewIQ Dashboard terminal for errors.
pause
exit /b 1

:dashboard_ready
start "" http://localhost:8501
echo ReviewIQ startup completed.
exit /b 0
