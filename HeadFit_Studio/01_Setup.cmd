@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where py.exe >nul 2>&1
    if not errorlevel 1 (
        py -3.14 -c "import sys, struct; sys.exit(sys.version_info[:2] != (3,14) or struct.calcsize('P') != 8)"
        if not errorlevel 1 py -3.14 -m venv ".venv"
    )
)
if not exist ".venv\Scripts\python.exe" (
    python.exe -c "import sys, struct; sys.exit(sys.version_info[:2] != (3,14) or struct.calcsize('P') != 8)"
    if not errorlevel 1 python.exe -m venv ".venv"
)
if not exist ".venv\Scripts\python.exe" (
    echo Install Python 3.14 x64 with Tcl/Tk, then run this file again.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 prepare_assets.py %*
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -X utf8 check_install.py
if errorlevel 1 goto failed
echo Setup complete. Open 02_Run_HeadFit.cmd or 04_Run_Helmet_Editor.cmd.
pause
exit /b 0
:failed
echo Setup failed. Read the error above and see the included guide.
pause
exit /b 1
