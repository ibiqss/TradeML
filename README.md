# 🤖 TradeBOTU — ML-Powered Crypto Scalping Bot

Production-grade cryptocurrency trading bot for Binance Futures. Uses a systematic 4-phase pipeline to discover optimal indicator combinations, validates them via walk-forward testing, then deploys to live trading.

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your Binance API keys and Telegram bot token

# 3. Run Strategy Pipeline V2 (discover + optimize + validate)
python ml/strategy_pipeline.py --symbol SOL --trials 200

# 4. Activate best strategy
cp analysis/strategy_candidate.json analysis/strategy_active.json

# 5. Run bot (live)
python live_trading/live_botv2.py --live
```

## 🔬 Strategy Pipeline V2

4-phase systematic discovery replacing the old GA approach:

```
Phase 1: Signal Screening    (ml/signal_screener.py)
         Test 18+ signals individually → viable signals
         ↓
Phase 2: Combo Building      (ml/combo_builder.py)
         Combine uncorrelated signals → ranked combos
         ↓
Phase 3: Optuna Optimization (analysis/parameter_optimizer.py)
         Fine-tune SL/TP/trailing/partial/stale/retrace params
         ↓
Phase 4: Walk-Forward        (analysis/walk_forward_validator.py)
         OOS robustness test → promoted combos only
         ↓
         analysis/strategy_candidate.json → strategy_active.json
         ↓
         live_botv2.py reads strategy_active.json → trades live
```

**Skip to a phase:**
```bash
# Re-run from Phase 3 (skip screening + combo building)
python ml/strategy_pipeline.py --symbol SOL --trials 300 --skip-to 3

# Just Optuna on existing strategy
python analysis/parameter_optimizer.py --input analysis/strategy_active.json --trials 300

# Just Walk-Forward re-validate
python analysis/walk_forward_validator.py --symbol SOL
```

### Indicator Signals Available
SuperTrend, T3, RSI, MACD, ATR, ADX/DI, Stochastic, Bollinger Bands, VWAP, CVD Divergence, FVG, Choppiness, Volume Surge, Trend MSB, Liq Sweep, and more.

## 📊 Backtest Engine

`analysis/optimized_backtest.py` — `OptimizedBacktest` class

Signals come via `_external_signals` dict (`compute_combo_signals()` from `ml/indicator_signals.py`).

| Exit Rule | Trigger |
|-----------|---------|
| SL | ATR × sl_mult (market order) |
| TP | ATR × tp_mult (limit order) |
| Trailing Stop | ATR-based, 3-tier multiplier |
| Partial Close | +X% margin profit |
| Stale Exit | > N bars & < min_profit |
| Max Time | > max_bars |
| Retrace | Peak drawdown > retrace% |
| Signal Reversal | Opposing signal on new bar |

**Results include:** `sharpe_ratio`, `sortino_ratio`, `calmar_ratio`, `profit_factor`, `max_drawdown`, `tp_hit_rate`, `avg_holding_bars`

## 📁 Project Structure

```
TradeBOTU/
├── ml/
│   ├── strategy_pipeline.py   # Pipeline orchestrator (4 phases)
│   ├── signal_screener.py     # Phase 1: screen individual signals
│   ├── combo_builder.py       # Phase 2: build + rank combos
│   ├── indicator_signals.py   # All indicator computations + compute_combo_signals()
│   ├── feature_engine.py      # Feature generation
│   ├── regime_detector.py     # Market regime detection
│   └── discovery_store.py     # Run history
├── analysis/
│   ├── optimized_backtest.py  # Backtest engine (OptimizedBacktest)
│   ├── parameter_optimizer.py # Phase 3: Optuna fine-tuning
│   ├── walk_forward_validator.py # Phase 4: OOS validation
│   ├── pipeline_runs/         # Pipeline run artifacts (latest/ symlink)
│   ├── strategy_active.json   # ← Live bot reads this
│   └── strategy_candidate.json # Pipeline output, review before activating
├── live_trading/
│   ├── live_botv2.py          # Bot entrypoint (--live flag required)
│   ├── core/
│   │   ├── config.py          # BotConfig + PARAM_MAP
│   │   ├── bot.py             # Orchestrator
│   │   ├── entry_engine.py    # Entry logic
│   │   ├── exit_engine.py     # Exit logic (all exit types)
│   │   ├── risk_engine.py     # Position sizing + drawdown
│   │   ├── order_executor.py  # 3x market / 2x SL/TP retry
│   │   ├── data_fetcher.py    # REST + WebSocket (2000 bar warmup)
│   │   ├── models.py          # Position (immutable frozen dataclass)
│   │   └── signal_engine.py   # Strategy routing
│   └── strategies/
│       └── indicator_combo.py # Combo strategy → live signals
├── data/historical/           # {SYMBOL}USDT_15m.csv
├── tests/                     # 130 tests (pytest)
├── deploy/                    # Oracle Cloud deploy scripts
└── requirements.txt
```

## 🔑 Key Design Principles

**Backtest–Live Parity**: Every exit parameter in `strategy_active.json` must flow through:
`indicator_combo.py` metadata → `entry_engine.py` Position → `exit_engine.py` check (Position first, config fallback)

**Parameter Units**: `partial_close_pct` and retrace params are stored as **percentages** in JSON (e.g. `8.0` = 8%). `indicator_combo.py` converts with `/100`. Never write decimals to JSON.

**Warmup**: `candle_fetch_limit=2000` — CVD requires sufficient history to converge.

## 📱 Telegram Notifications

Trade entry/exit and CRITICAL alerts only. Daily summary to log file.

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
