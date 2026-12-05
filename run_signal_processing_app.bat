@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe signal_processing_app.py
) else (
    python signal_processing_app.py
)
endlocal
