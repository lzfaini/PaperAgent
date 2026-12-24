@echo off
setlocal
cd /d "%~dp0"
wsl.exe -d Ubuntu-24.04 -u paperagent -- bash scripts/antigravity.sh ci %*
if errorlevel 1 exit /b 1
