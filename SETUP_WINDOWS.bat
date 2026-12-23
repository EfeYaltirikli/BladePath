@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PY=
for %%v in (3.12 3.11 3.10) do if not defined PY py -%%v -c "import sys" >nul 2>&1 && set PY=py -%%v
if not defined PY (
  echo Python 3.10, 3.11 or 3.12 ^(64-bit^) is needed, newer ones do not work yet. Install one and run this file again.
  if not defined CI pause
  exit /b 1
)
echo Using %PY%
echo [1/2] Main environment
%PY% -m venv UYGULAMA\.venv || goto fail
UYGULAMA\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-main.txt || goto fail
echo [2/2] STEP reader environment
%PY% -m venv UYGULAMA\.venv_step || goto fail
UYGULAMA\.venv_step\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-step.txt || goto fail
UYGULAMA\.venv\Scripts\python.exe -c "import numpy, scipy, numba, PySide6, vtk, pyvista, manifold3d, pyclipr" || goto fail
UYGULAMA\.venv_step\Scripts\python.exe -c "from OCP.STEPControl import STEPControl_Reader" || goto fail
echo.
echo Setup finished. Now run TEST_WINDOWS.bat once, then START_WINDOWS.bat
if not defined CI pause
exit /b 0
:fail
echo.
echo Setup did not finish. Send the last lines above ^(no part names^).
if not defined CI pause
exit /b 1
