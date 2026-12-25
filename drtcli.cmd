@echo off
setlocal
set "DRTEXPRESS_APP_MODE=cli"
call "%~dp0scripts\launch.cmd" %*
exit /b %errorlevel%
