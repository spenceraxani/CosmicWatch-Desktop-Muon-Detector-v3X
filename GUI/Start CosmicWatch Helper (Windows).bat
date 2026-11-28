@echo off
rem Double-click to start the CosmicWatch helper (USB recording in browsers without Web Serial).
rem Leave this window open while recording; close it (or press Ctrl+C) to stop.
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY (
  echo Python 3 is needed. Install it from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH" during the installation^), then run this again.
  pause
  exit /b 1
)
%PY% -c "import serial" >nul 2>nul
if errorlevel 1 (
  echo Installing pyserial ^(needed once^)...
  %PY% -m pip install --user pyserial
  if errorlevel 1 (
    echo.
    echo Could not install pyserial. Run:  %PY% -m pip install pyserial
    pause
    exit /b 1
  )
)
%PY% cosmicwatch_helper.py
pause
