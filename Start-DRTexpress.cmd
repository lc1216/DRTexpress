@echo off
setlocal
set "DRTEXPRESS_APP_MODE=gui"
call "%~dp0scripts\launch.cmd" %*
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [DRTexpress] Failed to start or exited with error code %RC%.
    if not defined DRTEXPRESS_NO_PAUSE pause
)
exit /b %RC%
