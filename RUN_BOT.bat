@echo off
chcp 65001 >nul
title TradeBOTU v4.0 - WAE Strategy (LIVE)
cd /d "%~dp0"
cls
echo.
echo   ============================================================
echo   TradeBOTU v4.0 - WAE+T3+ADX Strategy
echo   SOL/USDT  15m  10x  I_data_driven
echo   ============================================================
echo.
echo   [!] Bu pencereyi kapatmayin - Bot durur!
echo   [i] Durdurmak icin Ctrl+C basin
echo.
echo ============================================================
python start_bot.py
echo.
echo ============================================================
echo   Bot durdu. Kapatmak icin bir tusa basin...
pause >nul
