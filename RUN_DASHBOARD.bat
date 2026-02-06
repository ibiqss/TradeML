@echo off
title TradeBOTU Dashboard
echo ========================================
echo    TradeBOTU Live Trading Dashboard
echo ========================================
echo.
echo Starting dashboard on http://localhost:8502
echo Dashboard will open in your browser automatically...
echo.
echo Press Ctrl+C to stop the dashboard
echo.

REM Start dashboard
python -m streamlit run dashboard/app.py --server.port 8502 --server.headless false

pause
