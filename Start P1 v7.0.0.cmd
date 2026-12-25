@echo off
setlocal
title P1 Studio v7.0.0 - Unified 6-Task Suite
cd /d "%~dp0"
if not exist "P1_App\7.0.0\studio.py" goto unpack
set "P1PY=%~dp0.venv\Scripts\python.exe"
if not exist "%P1PY%" set "P1PY=%~dp0venv\Scripts\python.exe"
if not exist "%P1PY%" set "P1PY=C:\P1\.venv\Scripts\python.exe"
if not exist "%P1PY%" (
    where python >nul 2>nul && set "P1PY=python"
)
if not defined P1PY goto env
if "%P1PY%"=="C:\P1\.venv\Scripts\python.exe" if not exist "%P1PY%" goto env
echo P1 Studio v7.0.0 is starting. Keep this window open.
echo Wait for the browser tab to open automatically.
"%P1PY%" -I -B -u "%~dp0P1_App\7.0.0\studio.py"
if errorlevel 1 pause
exit /b
:env
echo Cannot find C:\P1\.venv\Scripts\python.exe.
pause
exit /b
:unpack
echo Keep Start P1 v7.0.0.cmd beside the P1_App\7.0.0 folder.
pause
