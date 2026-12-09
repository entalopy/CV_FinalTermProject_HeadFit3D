@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run 01_Setup.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 cad\helmet_section_studio.py %*
if errorlevel 1 pause
