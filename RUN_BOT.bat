@echo off
chcp 65001 >nul
title TradeML Bot - Paper Trading
cd /d "%~dp0"
cls
echo.
echo   ╔══════════════════════════════════════════════════════════╗
echo   ║           TradeML Live Trading Bot v2.0                  ║
echo   ║                                                          ║
echo   ║   Mode: PAPER TRADING (Simulated)                        ║
echo   ║   Timeframe: 1h                                          ║
echo   ║   Strategy: TrendFollowing + Pullback                    ║
echo   ╚══════════════════════════════════════════════════════════╝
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
