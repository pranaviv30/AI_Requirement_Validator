@echo off
setlocal
cd /d "%~dp0"

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5000 " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

call "%~dp0.venv\Scripts\activate.bat"
python "%~dp0run_production.py" --host 127.0.0.1 --port 5000 --threads 4 --open-browser
pause
