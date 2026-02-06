# TradeBOTU - Project Guide

## Project Overview
Binance Futures üzerinde SOL/USDT scalping botu. WAE + T3 + ADX stratejisi, 15m timeframe, 10x kaldıraç.

**I_COMBO Backtest Sonuçları:** +9001% PnL, %61.8 win rate, 204 trade (89 gün)

## Tech Stack
- Python 3.12, CCXT, Pandas, NumPy
- Telegram Bot API (alerts/commands)

## Project Structure
```
TradeBOTU/
├── analysis/
│   └── optimized_backtest.py   # A/B test & optimization
├── config/
│   ├── settings.yaml
│   ├── risk.yaml
│   └── exchanges.yaml
├── data/
│   ├── historical/
│   │   └── SOLUSDT_15m.csv
│   └── update_historical.py    # Binance data fetcher
├── live_trading/
│   └── live_botv2.py           # Ana trading bot
├── logs/                       # Daily log files
├── start_bot.py                # Entry point
└── requirements.txt
```

## Commands
```bash
# Bot çalıştırma
python start_bot.py --live

# Historical data güncelle
python data/update_historical.py

# Backtest çalıştır
python analysis/optimized_backtest.py
```

## Strategy: WAE + T3 + ADX (6-layer)
1. T3 Direction (Close vs T3 MA)
2. WAE Explosion (histogram + explosion line)
3. ADX Strength (>= 35)
4. DI Direction (+DI vs -DI)
5. 1H Trend Filter
6. 4H Trend Filter

## I_COMBO Parameters (Optimized)
```python
risk_per_trade = 0.12       # %12 risk
stale_timeout_bars = 12     # 3 saat stale timeout
max_bars_in_trade = 48      # 12 saat max tutma
sl_atr_mult = 3.5           # SL mesafesi
tp_atr_mult = 3.0           # TP mesafesi
adx_threshold = 35          # Min ADX
```

## Risk Management
- Stop Loss: 3.5 × ATR
- Take Profit: 3.0 × ATR
- Stale Exit: 12 bar sonra <%1 kar = çık
- Max Time: 48 bar (~12 saat)
- Daily loss limit: %10
- 3 ardışık kayıp = 24h pause

## Configuration
- `config/settings.yaml` - Trading ayarları
- `config/risk.yaml` - Risk parametreleri
- `config/exchanges.yaml` - API config
- `.env` - API keys (ASLA commit etme!)
