@echo off
rem DRTexpress launcher: find a Python that can import the app, then run GUI or CLI.
rem Keep this file in scripts\ : ROOT is resolved as its parent folder.
setlocal EnableExtensions
for %%I in ("%~dp0..") do set "ROOT=%%~fI"

set "MODE=%DRTEXPRESS_APP_MODE%"
if not defined MODE set "MODE=gui"
if /i "%MODE%"=="cli" set "PROBE=import sys; sys.path.insert(0, r'%ROOT%\src'); import drtcli"
if /i not "%MODE%"=="cli" set "PROBE=import sys; sys.path.insert(0, r'%ROOT%\src'); import main"

set "PY_CMD="
set "PY_ARGS="

rem 1) explicit override: set DRTEXPRESS_PYTHON=C:\path\to\python.exe
if defined DRTEXPRESS_PYTHON call :try_path "%DRTEXPRESS_PYTHON%"
if not defined PY_CMD if defined DRTEXPRESS_PYTHON echo [DRTexpress] Warning: DRTEXPRESS_PYTHON cannot import the app; trying auto-detection.
if defined PY_CMD goto :run

rem 2) project-local interpreters (venv / bundled runtime)
call :try_path "%ROOT%\.venv\Scripts\python.exe"
if defined PY_CMD goto :run
call :try_path "%ROOT%\venv\Scripts\python.exe"
if defined PY_CMD goto :run
call :try_path "%ROOT%\runtime\python.exe"
if defined PY_CMD goto :run

rem 3) conda env (default name "ml"; override with DRTEXPRESS_CONDA_ENV)
set "CENV=%DRTEXPRESS_CONDA_ENV%"
if not defined CENV set "CENV=ml"
call :try_conda_root "D:\anaconda"
if defined PY_CMD goto :run
call :try_conda_root "%USERPROFILE%\anaconda3"
if defined PY_CMD goto :run
call :try_conda_root "%USERPROFILE%\miniconda3"
if defined PY_CMD goto :run
call :try_conda_root "%LOCALAPPDATA%\anaconda3"
if defined PY_CMD goto :run
call :try_conda_root "%LOCALAPPDATA%\miniconda3"
if defined PY_CMD goto :run
call :try_conda_root "C:\ProgramData\anaconda3"
if defined PY_CMD goto :run
call :try_conda_root "C:\ProgramData\miniconda3"
if defined PY_CMD goto :run
call :try_conda_root "C:\anaconda3"
if defined PY_CMD goto :run

rem 4) currently active conda environment
if defined CONDA_PREFIX call :try_path "%CONDA_PREFIX%\python.exe"
if defined PY_CMD goto :run

rem 5) py launcher / python on PATH (only if it can import the app)
call :try_py_launcher
if defined PY_CMD goto :run
for /f "delims=" %%P in ('where python 2^>nul') do (
    if not defined PY_CMD call :try_path "%%~P"
)
if defined PY_CMD goto :run

echo [DRTexpress] No usable Python environment found.
echo.
echo   Install dependencies in a Python 3.10+ environment:
echo     python -m pip install -r "%ROOT%\packaging\requirements.txt"
echo   or point DRTEXPRESS_PYTHON at a working interpreter, e.g.:
echo     set DRTEXPRESS_PYTHON=D:\anaconda\envs\ml\python.exe
echo   (conda environments are searched for name "%CENV%"; override with DRTEXPRESS_CONDA_ENV)
exit /b 1

:run
if not defined DRTEXPRESS_DRY_RUN goto :launch
echo [DRTexpress] Mode: %MODE%
echo [DRTexpress] Python: "%PY_CMD%" %PY_ARGS%
if /i "%MODE%"=="cli" echo [DRTexpress] Entry: "%ROOT%\src\drtcli.py" %*
if /i not "%MODE%"=="cli" echo [DRTexpress] Entry: "%ROOT%\src\main.py" %*
echo [DRTexpress] Args: %*
exit /b 0

:launch
pushd "%ROOT%"
if /i "%MODE%"=="cli" goto :run_cli
"%PY_CMD%" %PY_ARGS% "%ROOT%\src\main.py" %*
set "RC=%errorlevel%"
popd
exit /b %RC%

:run_cli
"%PY_CMD%" %PY_ARGS% "%ROOT%\src\drtcli.py" %*
set "RC=%errorlevel%"
popd
exit /b %RC%

:try_conda_root
if not defined PY_CMD call :try_path "%~1\envs\%CENV%\python.exe"
exit /b 0

:try_py_launcher
where py >nul 2>nul
if errorlevel 1 exit /b 0
py -3 -c "%PROBE%" >nul 2>nul
set "PROBE_RC=%errorlevel%"
if not "%PROBE_RC%"=="0" exit /b 0
set "PY_CMD=py"
set "PY_ARGS=-3"
exit /b 0

:try_path
if defined PY_CMD exit /b 0
set "CAND=%~1"
if not defined CAND exit /b 0
if not exist "%CAND%" exit /b 0
"%CAND%" -c "%PROBE%" >nul 2>nul
set "PROBE_RC=%errorlevel%"
if not "%PROBE_RC%"=="0" exit /b 0
set "PY_CMD=%CAND%"
set "PY_ARGS="
exit /b 0
