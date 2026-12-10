@echo off
cd /d "%~dp0"
set "LANDING_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%LANDING_PY%" if exist "%~dp0.python-path" set /p LANDING_PY=<"%~dp0.python-path"
if not exist "%LANDING_PY%" (
  echo Python environment missing. Run Setup.cmd first.
  pause
  exit /b 1
)
"%LANDING_PY%" %*
set "LANDING_EXIT=%ERRORLEVEL%"
if not "%LANDING_EXIT%"=="0" pause
exit /b %LANDING_EXIT%
