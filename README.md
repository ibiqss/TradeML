# 🤖 TradeBOTU - Multi-Timeframe Trading Bot

Production-grade cryptocurrency trading bot with ML-powered signal filtering, multi-timeframe analysis, and Telegram remote control.

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your Binance API keys and Telegram bot token

# 3. Run bot
python start_bot.py

# 4. Open dashboard (optional)
python -m streamlit run dashboard/app.py --server.port 8502
```

## 🎯 Features

### Trading Strategies
| Strategy | Description | Best For |
|----------|-------------|----------|
| **Momentum** | EMA crossover with trend strength filter | Strong trends |
| **Breakout** | Bollinger/Keltner squeeze breakout | Volatility expansion |
| **Mean Reversion** | Oversold/overbought bounces | Range markets |

### Multi-Timeframe Analysis
- Monitors **1m, 3m, 5m** timeframes simultaneously
- Requires consensus across timeframes for entries
- Uses higher TF for trend, lower TF for entries

### ML-Powered Signal Filtering
- **Regime Classifier**: Detects market conditions (trend/range/volatile)
- **Signal Scorer**: Filters signals by expected return (R ≥ 0.5)
- **Ensemble Model**: XGBoost + LSTM + Meta-learner (optional)

### Risk Management
- Max position: 30% of portfolio
- Daily loss limit: 2%
- Kill switch at 10% drawdown
- ATR-based stop loss (2.0x) and take profit (3.0x)

### Telegram Remote Control 📱
```
/status  - Bot status & equity
/stats   - Recent trade statistics
/pause   - Pause new trades
/resume  - Resume trading
/stop    - Stop bot completely
/help    - List commands
```

## 📁 Project Structure

```
TradeBOTU/
├── live_trading/
│   ├── live_bot.py           # Main production bot
│   ├── exchange/             # Binance API integration
│   ├── positions/            # Trade lifecycle management
│   ├── regime/               # Regime detection
│   ├── monitoring/           # Telegram alerts & commands
│   └── risk/                 # Risk guards
│
├── core_strategy/
│   └── strategies/           # Momentum, Breakout, Mean Reversion
│
├── ml/
│   ├── ensemble_scorer.py    # XGBoost + LSTM ensemble
│   ├── training/             # Model training scripts
│   └── regime_classifier.py  # Market regime ML
│
├── analysis/
│   └── enhanced_backtester.py # Backtesting with grid search
│
├── dashboard/
│   └── app.py                # Streamlit dashboard
│
├── data/
│   ├── historical/           # OHLCV data (BTC, ETH)
│   ├── trades.db             # Trade history
│   └── update_historical.py  # Data download script
│
├── models/                   # Trained ML models
├── start_bot.py              # Entry point
└── requirements.txt
```

## � Dashboard

Real-time monitoring at `http://localhost:8502`:
- Live equity curve
- Open positions
- Trade history
- Performance metrics (Win Rate, Profit Factor, Sharpe)
- Risk alerts

## 🔧 Configuration

### Environment Variables (.env)
```env
BINANCE_API_KEY=your_api_key
BINANCE_API_SECRET=your_secret
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

### Strategy Parameters
Edit `core_strategy/strategies/*.py` to adjust:
- `min_trend_strength`: Minimum EMA separation (default: 0.001)
- `atr_multiplier`: Stop loss distance (default: 2.0)
- `risk_reward`: Take profit ratio (default: 1.5)

## 📈 Backtesting

```bash
# Update historical data
python data/update_historical.py

# Train ML models
python -m ml.training.train_ensemble --data data/historical/BTCUSDT_1m.csv

# Run backtest
python -m analysis.enhanced_backtester --data data/historical/BTCUSDT_5m.csv --strategy momentum
```

## 🛡️ Safety Features

- **Paper Trading Mode**: Default mode, simulates trades with real prices
- **Quality Score Filter**: Minimum 55/100 score required
- **Regime Filter**: No trades in ranging markets (ADX < 20)
- **Volatility Filter**: Requires ATR > 0.3% for entries
- **Max Positions**: Limited to 3 concurrent positions

## ⚠️ Disclaimer

This software is for educational purposes only. Cryptocurrency trading carries significant risk. Past performance does not guarantee future results. Trade at your own risk.

## 📝 License

MIT License
