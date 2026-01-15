@echo off
title TradeML Bot
cd /d "%~dp0"
echo ========================================
echo   TradeML Bot - Testnet Mode
echo   Bu pencereyi kapatmayın!
echo ========================================
echo.
python start_bot.py
pause
