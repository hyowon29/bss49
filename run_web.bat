@echo off
cd /d "%~dp0"
echo Starting web app... (close this window to quit)
python web_app.py
if errorlevel 1 pause
