@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run 01_Setup.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.10.0+cu128"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -X utf8 check_install.py --raft
if errorlevel 1 goto failed
echo CUDA is ready. Select RAFT-Stereo in the HeadFit Studio GUI.
pause
exit /b 0
:failed
echo RAFT setup failed. Check the NVIDIA driver and internet connection.
pause
exit /b 1
