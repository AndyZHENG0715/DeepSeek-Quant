@echo off
REM DeepSeek Quant — 一键启动 (Windows)
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Creating venv...
    python -m venv venv
    venv\Scripts\python.exe -m pip install -r requirements.txt
)
echo.
echo DeepSeek Quant — Starting (full mode + dashboard)...
echo Dashboard: http://127.0.0.1:8050
echo.
venv\Scripts\python.exe main.py %*
pause
