@echo off
title Smart Transit Passenger Analytics System
echo ========================================================
echo  Starting Smart Transit Passenger Analytics Server...
echo ========================================================
cd /d "%~dp0"
.\venv\Scripts\python.exe app.py
pause
