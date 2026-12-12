@echo off
cd /d "%~dp0"
python build-website.py
if errorlevel 1 pause
