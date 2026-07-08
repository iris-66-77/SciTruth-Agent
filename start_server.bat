@echo off
chcp 65001 >nul 2>&1
echo ============================================
echo   SciTruth Agent - Server Startup
echo ============================================

cd /d "F:\SciTruth Agent"

echo [1/3] Killing old processes on port 8002...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8002.*LISTENING') do (
    echo     Killing PID %%a
    taskkill /F /PID %%a >nul 2>&1
)
timeout /t 2 /nobreak >nul

echo [2/3] Setting environment...
set PYTHONPATH=F:\SciTruth Agent

echo [3/3] Starting server on http://127.0.0.1:8002
echo.
echo   Press Ctrl+C to stop
echo ============================================
"C:\Users\denghaoyun\.workbuddy\binaries\python\envs\default\Scripts\python.exe" -m uvicorn main:app --host 0.0.0.0 --port 8002 --reload
pause
