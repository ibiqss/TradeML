# 🤖 TradeBOTU — WAE + T3 + ADX Scalping Bot

Production-grade cryptocurrency trading bot for Binance Futures with multi-timeframe analysis (15m + 1H + 4H), genetic parameter optimization, and Telegram remote control.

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

## 🎯 Strategy: WAE + T3 + ADX + DI (7-Layer)

### Entry Conditions
| Layer | Indicator | LONG | SHORT |
|-------|-----------|------|-------|
| 1 | T3 Direction | Close > T3 | Close < T3 |
| 2 | WAE Explosion | Histogram > 0 & > Explosion × mult | Histogram < 0 & > Explosion × mult |
| 3 | ADX Strength | ADX ≥ threshold_long | ADX ≥ threshold_short |
| 4 | DI Direction | +DI > -DI | -DI > +DI |
| 5 | 1H Trend | 1H Close > 1H T3 | 1H Close < 1H T3 |
| 6 | 4H Trend | Not 4H bearish (veto) | Not 4H bullish (veto) |
| 7 | Volume + Color | Green candle + volume > avg × mult | Red candle + volume > avg × mult |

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

## 🧬 Genetic Optimizer

16-core parallel genetic optimization using `multiprocessing.Pool`:

```bash
# Quick smoke test
python analysis/genetic_optimizer.py --pop 10 --gen 5

# Full optimization (~1 hour)
python analysis/genetic_optimizer.py --pop 100 --gen 150
```

Features:
- **Parallel fitness evaluation** (14 workers on 16-core CPU)
- **Elitism** (top 2 preserved each generation)
- **Tournament selection** (k=3)
- **Adaptive mutation** (30% → 10% over generations)
- **Type-aware mutation** (int: ±step, float: Gaussian, binary: flip)
- **Sharpe-weighted fitness** function

## 📁 Project Structure

```
TradeBOTU/
├── analysis/
│   ├── optimized_backtest.py      # Standalone backtest engine + presets
│   ├── genetic_optimizer.py       # 16-core parallel genetic optimizer
│   └── optimization_results.json  # Latest optimizer output
├── config/                        # API & risk configuration
├── data/historical/               # SOLUSDT_15m.csv (8640 bars)
├── deploy/                        # Oracle Cloud deployment
│   └── QUICKSTART.md              # Deploy commands
├── live_trading/
│   └── live_botv2.py              # Production trading bot
├── logs/                          # Daily bot logs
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
