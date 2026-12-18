@echo off
cd /d "%~dp0"
echo Starting HK-DigiVerse-Video-Studio UI on http://127.0.0.1:5001 ...
start "" "http://127.0.0.1:5001"
python app.py
pause
