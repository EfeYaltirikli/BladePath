@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist UYGULAMA\.venv\Scripts\python.exe (
  echo Run SETUP_WINDOWS.bat first.
  pause
  exit /b 1
)
echo Testing with our own sample wheel. This takes about 5 to 15 minutes.
UYGULAMA\.venv\Scripts\python.exe YOL\selftest.py
if not defined CI pause
