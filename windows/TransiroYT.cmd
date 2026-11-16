@echo off
setlocal
cd /d "%~dp0.."
set "TRANSIROYT_RESOURCE_ROOT=%CD%"
if exist "runtime\python\pythonw.exe" (
  start "TransiroYT" "runtime\python\pythonw.exe" -B -m windows
  exit /b
)
if exist "runtime\python\python.exe" (
  "runtime\python\python.exe" -B -m windows
) else (
  echo Python runtime was not found. Build the Windows portable package first.
  pause
  exit /b 1
)
if errorlevel 1 pause
