$host.UI.RawUI.WindowTitle = "TradeML Bot - Testnet"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  TradeML Bot - Testnet Mode" -ForegroundColor Green
Write-Host "  Durdurmak icin Ctrl+C" -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

Set-Location $PSScriptRoot
python start_bot.py
