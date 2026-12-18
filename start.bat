@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

if "%PROPPULSE_PORT%"=="" set PROPPULSE_PORT=8765

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [PropPulse] ERROR: ffmpeg not found on PATH. Install via: winget install Gyan.FFmpeg
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [PropPulse] Creating Python virtual environment (3.10-3.12)...
    py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || py -3.10 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo [PropPulse] ERROR: Failed to create Python 3.10-3.12 venv. Install Python 3.12 from https://www.python.org/downloads/
        pause
        exit /b 1
    )
    .venv\Scripts\python.exe -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)"
    if errorlevel 1 (
        echo [PropPulse] ERROR: Unsupported Python version detected. PropPulse requires Python 3.10-3.12 for MediaPipe/NumPy wheels.
        echo   Install Python 3.12 (winget install Python.Python.3.12), remove .venv, and re-run start.bat.
        rmdir /s /q .venv
        pause
        exit /b 1
    )
    .venv\Scripts\pip.exe install -q -r requirements.txt
    if errorlevel 1 (
        echo [PropPulse] ERROR: pip install failed.
        pause
        exit /b 1
    )
)

if not exist "data\traders_catalog.json" (
    if not exist "data" mkdir data
    > data\traders_catalog.json echo {"traders": [], "channels": []}
)

if not exist "models\mediapipe\face_landmarker.task" (
    .venv\Scripts\python.exe scripts\setup_models.py
    if errorlevel 1 exit /b 1
)
if not exist "models\mediapipe\pose_landmarker_lite.task" (
    .venv\Scripts\python.exe scripts\setup_models.py
    if errorlevel 1 exit /b 1
)
if not exist "models\mediapipe\hand_landmarker.task" (
    .venv\Scripts\python.exe scripts\setup_models.py
    if errorlevel 1 exit /b 1
)

set NEED_BUILD=0
if not exist "frontend\dist\index.html" set NEED_BUILD=1
if "!NEED_BUILD!"=="0" (
    powershell -NoProfile -Command "$d=(Get-Item 'frontend\dist\index.html').LastWriteTimeUtc; if((Get-ChildItem -Recurse -File 'frontend\src','frontend\index.html' | Where-Object {$_.LastWriteTimeUtc -gt $d}).Count -gt 0){exit 1}else{exit 0}"
    if errorlevel 1 set NEED_BUILD=1
)

if "!NEED_BUILD!"=="1" (
    where npm >nul 2>nul
    if errorlevel 1 (
        echo [PropPulse] ERROR: npm not found. Install Node.js 20+.
        pause
        exit /b 1
    )
    echo [PropPulse] Building WebUI frontend...
    pushd frontend
    if not exist "node_modules" call npm install --no-audit --no-fund --silent
    if errorlevel 1 (popd & exit /b 1)
    call npm run build
    if errorlevel 1 (popd & exit /b 1)
    popd
)

echo [PropPulse] Starting cross-platform server at http://127.0.0.1:%PROPPULSE_PORT%
.venv\Scripts\python.exe -m uvicorn backend.orchestrator:app --host 127.0.0.1 --port %PROPPULSE_PORT% --timeout-graceful-shutdown 6
