$host.UI.RawUI.WindowTitle = "TradeML Bot - Paper Trading"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Clear-Host
Write-Host ""
Write-Host "  ╔══════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "  ║           TradeML Live Trading Bot v2.0                  ║" -ForegroundColor Cyan
Write-Host "  ║                                                          ║" -ForegroundColor Cyan
Write-Host "  ║   Mode: PAPER TRADING (Simulated)                        ║" -ForegroundColor Green
Write-Host "  ║   Timeframe: 1h                                          ║" -ForegroundColor White
Write-Host "  ║   Strategy: TrendFollowing + Pullback                    ║" -ForegroundColor White
Write-Host "  ╚══════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""
Write-Host "  [!] Bu pencereyi kapatmayin - Bot durur!" -ForegroundColor Yellow
Write-Host "  [i] Durdurmak icin Ctrl+C basin" -ForegroundColor Gray
Write-Host ""
Write-Host "============================================================" -ForegroundColor DarkGray

Set-Location $PSScriptRoot
python start_bot.py

Write-Host ""
Write-Host "============================================================" -ForegroundColor DarkGray
Write-Host "  Bot durdu." -ForegroundColor Red
Read-Host "  Kapatmak icin Enter'a basin"
