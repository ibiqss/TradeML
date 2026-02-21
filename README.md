# 🤖 TradeBOTU — ML-Powered Crypto Scalping Bot

Production-grade cryptocurrency trading bot for Binance Futures. Uses a Genetic Algorithm to discover optimal indicator combinations, validates them via a realistic backtest engine, then deploys to live trading automatically.

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your Binance API keys and Telegram bot token

# 3. Analyze which indicators work best
python ml/indicator_analyzer.py --symbol SOL --forward-bars 4

# 4. Run GA to discover best indicator combo
python ml/indicator_discoverer.py --symbol SOL --population 50 --generations 30

# 5. Run bot (live)
python live_trading/live_botv2.py
```

## 🧬 ML + GA Pipeline

```
indicator_analyzer.py       → indicator_analysis.json  (ML feature importance)
        ↓
indicator_discoverer.py     → GA search over IndicatorCombo space
        ↓
  Gate: Sharpe ≥ 1.2 | MaxDD ≤ 12% | PF ≥ 1.25 | Trades ≥ 80
        ↓
  strategy_candidate.json   → strategy_active.json
        ↓
  live_botv2.py reads strategy_active.json → trades live
```

### Indicator Signals Available
SuperTrend, T3, RSI, MACD, ATR, ADX/DI, Stochastic, Bollinger Bands, VWAP, CVD Proxy, Choppiness Index, Volume Surge, Trend MSB, Liq Sweep, and more.

## 📊 Backtest Engine

`analysis/optimized_backtest.py` — `OptimizedBacktest` class

Sinyaller `_external_signals` dict'i üzerinden gelir (GA combo → `compute_combo_signals()`).

| Exit Rule | Trigger | Order Type |
|-----------|---------|------------|
| SL | ATR × sl_mult | Market (slippage) |
| TP | ATR × tp_mult | Limit (no slippage) |
| Breakeven | +X% profit → move SL to entry | — |
| Trailing Stop | Close-based, 3-tier ATR | Dynamic |
| Partial Close | +X% profit | Market |
| Early Exit | < N bars & negative PnL | Market |
| Stale Exit | > N bars & < min profit | Market |
| Max Time | > max_bars | Market |
| Retrace | Peak drop > retrace% | Market |

**Results include:** `sharpe_ratio`, `sortino_ratio`, `calmar_ratio`, `profit_factor`, `max_drawdown`, `tp_hit_rate`, `avg_holding_bars`

## 📁 Project Structure

```
TradeBOTU/
├── ml/
│   ├── indicator_discoverer.py    # GA engine (IndicatorDiscoverer, IndicatorCombo)
│   ├── indicator_analyzer.py      # ML feature importance analysis
│   ├── indicator_signals.py       # All indicator computations
│   ├── feature_engine.py          # generate_features() for LightGBM
│   ├── regime_detector.py         # Market regime detection
│   └── discovery_store.py         # Run history (JSONL), summary, prune
├── analysis/
│   ├── optimized_backtest.py      # Backtest engine
│   ├── discovery_runs/
│   │   ├── results/               # Completed GA run artifacts
│   │   ├── checkpoints/           # Per-generation checkpoints + latest.json
│   │   └── progress/              # Run event logs (JSONL)
│   ├── strategy_active.json       # ← Live bot reads this
│   └── indicator_analysis.json    # Analyzer output
├── live_trading/
│   ├── live_botv2.py              # Bot entrypoint
│   ├── core/
│   │   ├── config.py              # BotConfig (all parameters)
│   │   ├── exchange.py            # CCXT wrapper
│   │   └── data_fetcher.py
│   └── strategies/
│       ├── factory.py             # Auto-detects strategy type
│       ├── indicator_combo.py     # GA combo → live signals
│       └── ml_rules.py            # ML rule-based strategy
├── data/historical/               # {SYMBOL}USDT_15m.csv
├── tests/                         # 129 tests (pytest)
├── deploy/                        # Oracle Cloud scripts
└── requirements.txt
```

## 📱 Telegram Commands

```
/status  - Bot status & current position
/stats   - Trade statistics
/pause   - Pause new trades
/resume  - Resume trading
```

## 🔧 Environment Variables (.env)

```env
BINANCE_API_KEY=your_api_key
BINANCE_API_SECRET=your_secret
TELEGRAM_BOT_TOKEN=your_bot_token   # optional
TELEGRAM_CHAT_ID=your_chat_id       # optional
```

## ⚠️ Disclaimer

This software is for educational purposes only. Cryptocurrency trading carries significant risk. Past performance does not guarantee future results. Trade at your own risk.

## 📝 License

MIT License
