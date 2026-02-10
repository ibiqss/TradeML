# TradeBOTU - Project Guide

## Project Overview
Binance Futures üzerinde SOL/USDT scalping botu. WAE + T3 + ADX + DI stratejisi, 15m timeframe, 10x kaldıraç.
Multi-timeframe (15m + 1H + 4H) analiz ile trend filtresi. Genetic algorithm ile parametre optimizasyonu.

**En İyi Backtest (GENETIC_V2):** +14,211% PnL | %68.3 win rate | 189 trade | %6.7 max DD | 15.46 Sharpe (89 gün, compound growth)

## Tech Stack
- Python 3.12, CCXT, Pandas, NumPy
- Telegram Bot API (alerts/commands)
- Multiprocessing (16 core genetic optimizer)

## Project Structure
```
TradeBOTU/
├── analysis/
│   ├── optimized_backtest.py      # Standalone backtest engine + presets
│   ├── genetic_optimizer.py       # 16-core parallel genetic optimizer
│   └── optimization_results.json  # Latest optimizer output
├── config/
│   ├── settings.yaml
│   ├── risk.yaml
│   └── exchanges.yaml
├── data/
│   └── historical/
│       └── SOLUSDT_15m.csv        # 89 gün, 8640 bar
├── deploy/
│   ├── QUICKSTART.md
│   ├── setup.sh
│   └── update.sh
├── live_trading/
│   └── live_botv2.py              # Ana trading bot
├── logs/                          # Daily log files
├── requirements.txt
├── CLAUDE.md                      # Bu dosya
└── README.md
```

## Commands
```bash
# Backtest çalıştır (preset karşılaştırma)
python analysis/optimized_backtest.py

# Genetic optimizer (hızlı test)
python analysis/genetic_optimizer.py --pop 10 --gen 5

# Genetic optimizer (full run, ~1 saat)
python analysis/genetic_optimizer.py --pop 100 --gen 150

# Historical data güncelle
python data/update_historical.py

# Bot çalıştırma (live)
python live_trading/live_botv2.py
```

## Strategy: WAE + T3 + ADX (7-layer)
1. T3 Direction (Close vs T3 MA)
2. WAE Explosion (histogram + explosion line × wae_strength_mult)
3. ADX Strength (configurable threshold per side)
4. DI Direction (+DI vs -DI) + DI spread filter
5. 1H Trend Filter (1H close vs 1H T3)
6. 4H Trend Filter (4H close vs 4H T3) — veto only
7. Volume + Candle Color confirmation

## GENETIC_V2 Parameters (Optimized, 2026-02-11)
```python
adx_threshold_long = 11          # LONG ADX minimum
adx_threshold_short = 37.70      # SHORT ADX minimum  
sl_atr_mult = 2.17               # SL mesafesi (ATR çarpanı)
tp_atr_mult = 1.0                # TP mesafesi (ATR çarpanı)
risk_per_trade = 0.21            # %21 risk per trade
stale_timeout_bars = 2           # Hızlı stale exit
breakeven_trigger = 2.93         # BE trigger (% PnL)
partial_close_pct = 1.30         # Partial close trigger (% PnL)
partial_size = 1.0               # %100 partial (full close at trigger)
wae_strength_mult = 0.5          # WAE sensitivity (düşük = daha hassas)
min_consecutive_green = 3        # LONG için 3 ardışık yeşil mum
```

## Exit Management
- **SL:** ATR × 2.17 (market order, slippage var)
- **TP:** ATR × 1.0 (limit order, slippage yok)
- **Stale Exit:** 2 bar sonra < %0.34 kâr = çık
- **Max Time:** 21 bar (~5.25 saat)
- **Early Exit:** 4 bar altında -5% → çık
- **Partial Close:** +1.3% → %100 kapat
- **Breakeven:** +2.93% → SL'yi entry'ye çek
- **Trailing:** Close-based (look-ahead yok), 3 kademe

## Backtest Engine Notes
- Trailing stop: `bar['close']` bazlı (look-ahead yok)
- TP: limit order → slippage uygulanmaz
- SL/market exits: slippage uygulanır
- `fixed_size_mode=True` ile compound growth kapatılabilir
- Partial close PnL trade log'a kaydedilir

## Configuration
- `config/settings.yaml` - Trading ayarları
- `config/risk.yaml` - Risk parametreleri
- `config/exchanges.yaml` - API config
- `.env` - API keys (ASLA commit etme!)
