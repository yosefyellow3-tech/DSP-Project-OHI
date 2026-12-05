@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)
%PYTHON% -m pip install -r requirements.txt || exit /b 1
%PYTHON% -m pip install --upgrade pyinstaller || exit /b 1
%PYTHON% -m PyInstaller --noconfirm --clean DSPImageWorkbench.spec || exit /b 1
echo.
echo Build complete: dist\SignalProcessingApp.exe
endlocal
