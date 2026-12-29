@echo off
cd /d "%~dp0"
py -3.11 --version >nul 2>&1 && (set "PY=py -3.11") || (set "PY=python")
start "" http://127.0.0.1:8000
%PY% backend\server.py
pause
