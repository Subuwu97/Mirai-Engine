@echo off
rem Double-click to start Mirai Engine. Extra options are passed on, e.g.:
rem   start-engine.bat -Port 8020
rem   start-engine.bat -InstallStartup
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-engine.ps1" %*
if errorlevel 1 pause
