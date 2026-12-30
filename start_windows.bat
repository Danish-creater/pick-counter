@echo off
cd /d "%~dp0"
py -m pip install -r requirements.txt || goto end
start "" cmd /c "timeout /t 20 >nul & start http://127.0.0.1:5000"
py live_app.py
:end
pause
