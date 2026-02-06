# TradeBOTU - Claude Code Project Guide

## Project Overview
Binance Futures üzerinde SOL/USDT scalping botu. WAE + T3 + ADX stratejisi, 15m timeframe, 10x kaldıraç.
Backtest: +583% PnL, %66.6 win rate, 186 trade.

## Tech Stack
- Python 3.12, CCXT, Pandas, NumPy
- Streamlit (dashboard), FastAPI
- XGBoost, scikit-learn (ML modelleri)
- Telegram Bot API (alerts/commands)
- SQLite (trade history)

## Project Structure
```
live_trading/             # Ana trading engine
  live_botv2.py           # Ana bot (WAE+T3+ADX stratejisi, SignalEngine, LiveTradingBot)
  exchange/               # Binance API abstraction (CCXT)
  monitoring/             # Telegram alerts, trade logger, slippage tracker
  risk/                   # Risk guards, Kelly sizer, correlation manager
analysis/                 # Backtesting & analytics
  walk_forward_backtest.py # Walk-forward validation
  backtester.py           # Enhanced backtester
  trade_analytics.py      # Trade statistics
config/                   # YAML config (settings, risk, exchanges)
dashboard/                # Streamlit monitoring UI
  app.py                  # Ana dashboard
  pages/                  # Analytics, ML monitor, Monte Carlo, monthly reports
models/                   # Pre-trained ML models (.pkl)
data/                     # Historical OHLCV CSV + trades.db
deploy/                   # Oracle Cloud deployment (systemd, setup script)
tests/                    # Pytest test suite
```

## Entry Points
- `start_bot.py` - Ana giriş noktası (`--live` flag ile canlı trade)
- `RUN_BOT.ps1` / `RUN_BOT.bat` - Windows launcher
- `RUN_DASHBOARD.bat` - Streamlit dashboard launcher

## Commands
```bash
# Bot çalıştırma (demo mode)
python start_bot.py

# Bot çalıştırma (live mode)
python start_bot.py --live

# Dashboard
streamlit run dashboard/app.py

# Tests
pytest tests/

# Historical data update
python data/update_historical.py
```

## Key Architecture Decisions
- Observer pattern: Bot monitör eder, Exchange SL/TP execute eder
- 30 saniye polling interval (websocket değil)
- Binance exchange-side SL/TP (OCO orders)
- Demo mode: gerçek API data, simüle trade
- Paper trading: sanal bakiye ile local simulation

## Strategy: WAE + T3 + ADX (6 katmanlı onay)
1. T3 Direction (Close vs T3 MA)
2. WAE Explosion (histogram + explosion line)
3. ADX Strength (>= 35)
4. DI Direction (+DI vs -DI)
5. 1H Trend Filter (1H T3)
6. 4H Trend Filter (4H T3)

## Risk Management
- Stop Loss: 3.5 × ATR
- Take Profit: 3.0 × ATR
- Partial close: %50 at +%2.2
- Breakeven: SL → entry at +%4
- Trailing stop: +%2/%3/%5
- Daily loss limit: %10
- Max drawdown kill-switch: %10

## Configuration
- `config/settings.yaml` - Genel trading ayarları
- `config/risk.yaml` - Risk parametreleri
- `config/exchanges.yaml` - Exchange API config (env var reference)
- `.env` - API keys (ASLA commit edilmemeli)

## Code Conventions
- Türkçe log mesajları ve yorumlar yaygın
- Loguru logger kullanılıyor
- Dataclass tabanlı config (BotConfig)
- Async pattern mevcut ama ana bot sync polling kullanıyor

## Important Notes
- `.env` dosyası hassas API anahtarları içerir, ASLA commit etme
- ML modelleri `/models/` altında .pkl olarak saklanır
- Dashboard SQLite DB'den okur (`data/trades.db`)
- Deploy: Oracle Cloud Linux + systemd service
