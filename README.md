# TradeML - Production Trading System

A rule-based algorithmic trading bot for cryptocurrency markets.

## 🎯 Core Edge
**Volatility Squeeze → Breakout** with strict risk management.

## 📁 Project Structure

```
TradeML/
├── live_trading/          # 🔥 Production System
│   ├── exchange/          # Binance API (WebSocket + Orders)
│   ├── positions/         # Trade lifecycle + trailing stop
│   ├── regime/            # Market regime detection
│   ├── execution/         # Safety checks
│   ├── scoring/           # Trade quality scoring
│   ├── risk/              # Risk guards + kill-switch
│   ├── monitoring/        # Telegram alerts + SQLite logger
│   └── live_bot.py        # Main production bot
│
├── core_strategy/         # Squeeze breakout strategy
├── ml/                    # ML components (regime, features, backtest)
├── analysis/              # NO-TRADE decision analysis
├── optimization/          # Parameter optimization
├── paper_trading/         # Paper trading tests
├── config/                # YAML configurations
├── archive/               # Old academic code (reference)
│
├── start_bot.py           # Entry point
└── requirements.txt       # Dependencies
```

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure .env
cp .env.example .env
# Edit with your API keys

# 3. Run bot
python start_bot.py
```

## ⚙️ Features

### Trade Lifecycle
- Partial take profit (50% at 1R)
- Break-even (SL to entry at 0.5R)
- Trailing stop (ATR-based at 1.5R)
- Time-based exit (max 20 bars)

### Regime Detection
- ADX > 30 → Strong trend → Full size
- ADX 20-30 → Weak trend → Half size
- ADX < 20 → Range → No trade

### Risk Guards
- Daily loss limit: 2%
- Max drawdown: 10% → Kill switch
- Consecutive losses: 3 → Half size
- Volatility spike → Block trades

### Quality Scoring
- Score 0-100 based on setup quality
- Minimum 60 required to trade

## 📱 Telegram Alerts
- Trade entries/exits
- Daily summaries
- Error notifications
- Kill-switch alerts

## ⚠️ Disclaimer
This bot is for educational purposes. Trade at your own risk.
