# 🤖 TradeBOTU — WAE + T3 + EMA Scalping Bot

Production-grade cryptocurrency trading bot for Binance Futures with websocket-first live data, hybrid optimization, pluggable strategies, and Telegram remote control.

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your Binance API keys and Telegram bot token

# 3. Run backtest
python analysis/optimized_backtest.py

# 4. Run bot (live)
python live_trading/live_botv2.py
```

## 🎯 Strategy: WAE + T3 + EMA

### Entry Conditions (default strategy: `t3_wae_ema`)
| Layer | Indicator | LONG | SHORT |
|-------|-----------|------|-------|
| 1 | Trend Filter | Close > EMA | Close < EMA |
| 2 | Momentum | Close > T3 | Close < T3 |
| 3 | WAE Explosion | WAE > 0 and abs(WAE) > explosion × mult | WAE < 0 and abs(WAE) > explosion × mult |

### Strategy Modes
- `t3_wae_ema`: Primary production strategy (default)
- `ml_rules`: Rule-based ML strategy from `analysis/strategy_rules.json`
- Shadow mode: optional ML observation without opening trades (`ml_shadow_mode=true`)
- Auto-discovery: model periodically rebuilds `analysis/strategy_rules.json` from latest data

### Position Management
| Exit Rule | Condition | Order Type |
|-----------|-----------|------------|
| SL | ATR × sl_mult | Stop (slippage) |
| TP | ATR × tp_mult | Limit (no slippage) |
| Partial Close | +partial_pct% profit | Market |
| Breakeven | +BE_trigger% profit | Move SL to entry |
| Trailing | Close-based, 3-tier ATR trail | Dynamic |
| Early Exit | < N bars & negative PnL | Market (slippage) |
| Stale Exit | > N bars & < min profit | Market (slippage) |
| Max Time | > max_bars | Market (slippage) |
| Retrace | Peak then retrace% drop | Market (slippage) |

## 📊 Backtest Performance (GENETIC_V2, Feb 2026)

```
═══════════════════════════════════════════════
SOL/USDT 15m | 89 days | $100 initial capital
═══════════════════════════════════════════════
Total Trades:     189
Win Rate:         68.3%
PnL:              +14,211%
Max Drawdown:     6.7%
Sharpe Ratio:     15.46
Profit Factor:    12.0
═══════════════════════════════════════════════
Optimized via: 150 gen × 100 pop genetic algorithm
Engine: 7-fix realistic backtest (no look-ahead)
```

## 🧬 Hybrid Optimizer

Fast CMA-ES optimization with caching + optional ML rule search:

```bash
# Quick smoke test
python analysis/hybrid_optimizer.py --pop 10 --gen 5

# Full optimization
python analysis/hybrid_optimizer.py --pop 100 --gen 150
```

Features:
- **CMA-ES search** for continuous parameter optimization
- **Walk-forward/scoring aware objective** with robustness penalties
- **Optional ML rule discovery** and export to `strategy_rules.json`
- **Cached evaluations** for faster iterative tuning

## 📁 Project Structure

```
TradeBOTU/
├── analysis/
│   ├── optimized_backtest.py      # Standalone backtest engine + presets
│   ├── hybrid_optimizer.py        # CMA-ES + ML/rule optimization
│   └── optimization_results.json  # Latest optimizer output
├── config/                        # API & risk configuration
├── data/historical/               # SOLUSDT_15m.csv (8640 bars)
├── deploy/                        # Oracle Cloud deployment
│   └── QUICKSTART.md              # Deploy commands
├── live_trading/
│   ├── live_botv2.py              # Production trading bot entrypoint
│   └── strategies/                # Pluggable strategy implementations
├── logs/
│   └── runtime/                   # metrics.json, trade_history.json, state files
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
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

## ⚠️ Disclaimer

This software is for educational purposes only. Cryptocurrency trading carries significant risk. Past performance does not guarantee future results. Trade at your own risk.

## 📝 License

MIT License
