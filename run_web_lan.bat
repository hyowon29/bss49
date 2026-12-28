@echo off
cd /d "%~dp0"
set WEB_LAN=1
echo ============================================================
echo  Web app for other computers on the same Wi-Fi
echo  On the other computer, open this address in Chrome or Edge:
powershell -NoProfile -Command "Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254*' } | ForEach-Object { '     http://' + $_.IPAddress + ':7860' }"
echo  Keep this window open. Close it to quit.
echo ============================================================
python web_app.py
if errorlevel 1 pause
