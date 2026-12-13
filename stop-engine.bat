@echo off
rem Stops Mirai Engine and the model processes it started.
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-engine.ps1" -Stop %*
pause
