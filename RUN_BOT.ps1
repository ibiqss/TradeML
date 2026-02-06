$host.UI.RawUI.WindowTitle = "TradeBOTU v4.0 - WAE Strategy (LIVE)"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Clear-Host
Write-Host ""
Write-Host "  ============================================================" -ForegroundColor Cyan
Write-Host "  TradeBOTU v4.0 - WAE+T3+ADX Strategy" -ForegroundColor Cyan
Write-Host "  SOL/USDT | 15m | 10x | I_data_driven" -ForegroundColor White
Write-Host "  Risk: 8% | DD limit: 10%" -ForegroundColor White
Write-Host "  ============================================================" -ForegroundColor Cyan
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
