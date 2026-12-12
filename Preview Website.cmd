@echo off
cd /d "%~dp0"
echo Open http://127.0.0.1:8788/ after the preview starts.
python build-website.py --serve
if errorlevel 1 pause
