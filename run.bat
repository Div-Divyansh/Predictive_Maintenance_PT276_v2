@echo off
title Predictive Maintenance System - PT276
echo ========================================================
echo   Predictive Maintenance System for Data Centre Servers
echo   Project ID: PT276 (School of CSE, IILM University)
echo ========================================================
echo.
echo Starting dashboard web server and ML prediction engine...
echo Opening http://localhost:8000 in your browser...
start http://localhost:8000
python dashboard.py --replay
if errorlevel 1 (
    py dashboard.py --replay
)
pause
