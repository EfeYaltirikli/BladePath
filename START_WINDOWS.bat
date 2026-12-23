@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist UYGULAMA\.venv\Scripts\python.exe (
  echo Run SETUP_WINDOWS.bat first.
  pause
  exit /b 1
)
UYGULAMA\.venv\Scripts\python.exe YOL\app.py
if errorlevel 1 pause
