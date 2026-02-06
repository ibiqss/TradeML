# 🤖 TradeBOTU - WAE + T3 + ADX Scalping Bot

Production-grade cryptocurrency trading bot for Binance Futures with multi-timeframe analysis and Telegram remote control.

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your Binance API keys and Telegram bot token

# 3. Run bot
python live_trading/live_botv2.py
```

## 🎯 Strategy: WAE + T3 + ADX (DI Filter)

**Backtest Performance:** +583% PnL | 66.6% Win Rate | 186 trades

### Entry Conditions (6 Layers)
| Layer | Indicator | LONG | SHORT |
|-------|-----------|------|-------|
| 1 | T3 Direction | Close > T3 | Close < T3 |
| 2 | WAE Explosion | Histogram > 0 & > Explosion | Histogram < 0 & > Explosion |
| 3 | ADX Strength | ADX ≥ 35 | ADX ≥ 35 |
| 4 | **DI Direction** | **+DI > -DI** | **-DI > +DI** |
| 5 | 1H Trend | 1H Close > 1H T3 | 1H Close < 1H T3 |
| 6 | 4H Trend | 4H Close > 4H T3 | 4H Close < 4H T3 |

### Position Management
| Exit Rule | Condition | Action |
|-----------|-----------|--------|
| SL | ATR × 3.5 | Stop loss |
| TP | ATR × 3.0 | Take profit |
| Partial Close | +2.2% profit | Close 50% |
| Breakeven | +4% profit | Move SL to entry |
| Trailing | +2%/3%/5% profit | Dynamic ATR trail |
| Early Exit | <4 bars & -1% | Cut losers early |
| Max Time | 40 bars (~10 hours) | Close position |
| Retrace | +3% then -5% retrace | Close position |

## 📊 Configuration

| Setting | Value |
|---------|-------|
| Symbol | SOL/USDT |
| Timeframe | 15m |
| Leverage | 10x |
| Risk per Trade | 20% |
| Daily Loss Limit | 10% |

## 📁 Project Structure

```
TradeBOTU/
├── live_trading/
│   └── live_botv2.py       # Main production bot (WAE + T3 + ADX + DI)
│
├── analysis/
│   └── walk_forward_backtest.py  # Walk-forward backtest
│
├── config/                  # API configuration
├── deploy/                  # Server deployment scripts
├── data/                    # Historical data
└── logs/                    # Bot logs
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

## 📈 Backtest Results

```
======================================================================
📊 COMBINED WALK-FORWARD RESULTS
======================================================================
Total Trades: 186
Total Wins: 124
Average Win Rate: 66.6%
Combined PnL: +583.0%
Max Drawdown: 33.3%
======================================================================
```

## ⚠️ Disclaimer

This software is for educational purposes only. Cryptocurrency trading carries significant risk. Past performance does not guarantee future results. Trade at your own risk.

## 📝 License

MIT License
