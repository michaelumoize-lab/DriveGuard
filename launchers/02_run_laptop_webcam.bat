@echo off
setlocal
title DriveGuard - Laptop Built-in Webcam
cd /d "%~dp0\.."

echo ============================================================
echo   DriveGuard - Launching Laptop Built-in Webcam (Phase 1)
echo   Device Index: 0 (DirectShow) ^| Mount Mode: WEBCAM (+/-8 deg)
echo   Tip: Press 'c' to calibrate, 'v' to switch Webcam/Angled Cam
echo        Press 'd' for Diagnostics, 'm' to mirror, 'q'/ESC to exit
echo ============================================================
echo.

if not exist ".\.venv311\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv311\Scripts\python.exe
    pause
    exit /b 1
)

rem Print a Python traceback even on a native crash (e.g. camera/audio driver fault).
set PYTHONFAULTHANDLER=1

".\.venv311\Scripts\python.exe" scripts/run_camera_test.py --device 0 --mount webcam %*
set "DG_EXIT=%ERRORLEVEL%"

rem Keep the window open only when something went wrong, so the error stays readable.
rem A clean exit (q / ESC / closing the preview) closes this terminal too.
if not "%DG_EXIT%"=="0" (
    echo.
    echo [ERROR] Camera runner exited with error code %DG_EXIT%.
    pause
)
endlocal & exit /b %DG_EXIT%
