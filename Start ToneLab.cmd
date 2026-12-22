@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B app.py serve %*
) else (
  py -3.11 -B app.py serve %*
)
if errorlevel 1 pause
