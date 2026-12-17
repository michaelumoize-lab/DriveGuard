@echo off
setlocal
title DriveGuard - Sync GitHub main to the school repository
cd /d "%~dp0\.."

echo ============================================================
echo   DriveGuard - Sync GitHub main to the school repository
echo   1. Preview  2. Copy commits  3. Review  4. Push (asks first)
echo ============================================================
echo.

where hg >nul 2>nul || (
    echo [ERROR] Mercurial ^(hg^) is not installed or not on PATH.
    goto :fail
)

rem Find the school Mercurial folder: the only sibling folder with a .hg directory.
set "SCHOOL="
set "SCHOOL_COUNT=0"
for /d %%D in ("%CD%\..\*") do (
    if exist "%%~fD\.hg" (
        set "SCHOOL=%%~fD"
        set /a SCHOOL_COUNT+=1
    )
)
if not "%SCHOOL_COUNT%"=="1" (
    echo [ERROR] Expected exactly one Mercurial folder next to DriveGuard, found %SCHOOL_COUNT%.
    goto :fail
)
echo School repo: %SCHOOL%
echo.

set "SYNC=powershell -NoProfile -ExecutionPolicy Bypass -File "%CD%\scripts\sync_to_school_hg.ps1" -SchoolRepo "%SCHOOL%""

echo ------------------------------------------------------------
echo   Step 1: Preview ^(changes nothing^)
echo ------------------------------------------------------------
%SYNC% -DryRun
if errorlevel 1 goto :fail
echo.

choice /C YN /M "Copy these commits into the school folder"
if errorlevel 2 goto :pushcheck

echo.
echo ------------------------------------------------------------
echo   Step 2: Copy commits
echo ------------------------------------------------------------
%SYNC%
if errorlevel 1 goto :fail

:pushcheck
echo.
echo ------------------------------------------------------------
echo   Step 3: Latest school history
echo ------------------------------------------------------------
hg -R "%SCHOOL%" log -G -l 6 --template "{rev}  {date|shortdate}  {desc|firstline}\n"
echo.

rem hg outgoing exits with 0 when there is something to push, 1 when there is
rem nothing, and 255 when the server cannot be reached.
hg -R "%SCHOOL%" outgoing -q >nul
set "OUT_EXIT=%ERRORLEVEL%"
if "%OUT_EXIT%"=="1" (
    echo Nothing to push: the school server already has every changeset.
    goto :done
)
if not "%OUT_EXIT%"=="0" (
    echo [ERROR] Could not reach the school server ^(hg outgoing exit code %OUT_EXIT%^).
    goto :fail
)

echo Changesets that would be pushed:
hg -R "%SCHOOL%" outgoing -q --template "  {rev}  {desc|firstline}\n"
echo.
choice /C YN /M "Push these to the school server now"
if errorlevel 2 (
    echo Not pushed. Run this launcher again when you are ready.
    goto :done
)

echo.
echo ------------------------------------------------------------
echo   Step 4: Push
echo ------------------------------------------------------------
hg -R "%SCHOOL%" push
if errorlevel 1 goto :fail
echo.
echo [OK] The school repository is up to date.

:done
echo.
pause
exit /b 0

:fail
echo.
echo [ERROR] Stopped. Nothing after this step was run.
pause
exit /b 1
