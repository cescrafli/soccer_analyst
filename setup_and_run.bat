@echo off
setlocal
cd /d "%~dp0"
title Pendamping Taktis Sepak Bola

set "PYTHON_BIN=C:\laragon\bin\python\python-3.13\python.exe"
if not exist "%PYTHON_BIN%" (
    set "PYTHON_BIN=python"
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment using %PYTHON_BIN%...
    "%PYTHON_BIN%" -m venv .venv
    if errorlevel 1 goto :fail
)

.venv\Scripts\python.exe -c "import torch, torchvision, fastapi, uvicorn, cv2, xgboost, ultralytics, mss, rapidocr" >nul 2>&1
if errorlevel 1 (
    echo [2/4] Installing PyTorch CUDA 12.8 and project dependencies...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    if errorlevel 1 goto :fail
    .venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :fail
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 goto :fail
) else (
    echo [2/4] Dependencies already installed - skipping pip install.
)

if not exist ".env" (
    copy /Y .env.example .env >nul
    echo Created .env from .env.example - optional API keys can be added anytime.
)

if not exist "models_store\actions_bundle.joblib" (
    echo [3/4] Training StatsBomb Open Data action models...
    .venv\Scripts\python.exe -m backend.models.train_actions
    if errorlevel 1 goto :fail
) else (
    echo [3/4] StatsBomb model bundle ready.
)

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo.
    echo [INFO] Pendamping Taktis Sepak Bola is already running on http://127.0.0.1:8000
    start "" "http://127.0.0.1:8000"
    echo Close the other server window first if you want to restart here.
    pause
    exit /b 0
)

echo [4/4] Starting Pendamping Taktis Sepak Bola on http://127.0.0.1:8000 ...
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto :fail
pause
exit /b 0

:fail
echo.
echo [ERROR] Startup failed. Check the error message above.
pause
exit /b 1
