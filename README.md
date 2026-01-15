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
- **Ensemble Model**: XGBoost + LSTM + Meta-learner
- **Model Monitoring**: KS-test based drift detection with Telegram alerts

### Risk Management (Enhanced)
| Feature | Setting |
|---------|---------|
| Max Position | 30% of portfolio |
| Daily Loss Limit | 2% |
| Kill Switch | 10% drawdown |
| ATR-based SL/TP | 2.0x / 3.0x |
| **Volatility-Adjusted Sizing** | >2x ATR → 50% size |
| **Drawdown Scaling** | >6% DD → 50% size |
| **Revenge Prevention** | 30 min cooldown after 2+ losses |
| **Correlation Filter** | Max 2 correlated positions |
| **Cooldown Period** | 10 bars after trade exit |
| **Daily Trade Limit** | Max 10 trades/day |

### Telegram Remote Control 📱
```
/status  - Bot status & equity
/stats   - Recent trade statistics
/pause   - Pause new trades
/resume  - Resume trading
/stop    - Stop bot completely
/help    - List commands
```

## 📊 Production Enhancements

### Realistic Backtesting (`analysis/realistic_backtester.py`)
- **Transaction Costs**: 0.04% maker / 0.06% taker fees
- **Slippage Model**: Adaptive 0.02-0.1% based on volatility
- **Latency Simulation**: 100-300ms execution delay
- **Funding Rates**: 0.01% per 8-hour funding period
- **Metrics**: Sharpe, Sortino, Calmar, Max DD, R-multiples

### Monte Carlo Simulation (`analysis/monte_carlo.py`)
- 1000+ random trade reordering simulations
- 95%/99% confidence intervals
- VaR/CVaR risk metrics
- Stress testing (losing streaks, adverse conditions)

### Enhanced Exit Strategies
- **Multi-tier Scaling**: 30% @ 1R, 30% @ 2R, 40% @ 3R
- **Time-based Exit**: 48 bars or 24 hours max hold
- **Trailing Stop**: 1 ATR trail distance
- **Break-even**: Activates at 0.5R profit

## 📁 Project Structure

```
TradeBOTU/
├── live_trading/
│   ├── live_bot.py           # Main production bot
│   ├── exchange/             # Binance API integration
│   ├── positions/            # Trade lifecycle management
│   ├── regime/               # Regime detection
│   ├── monitoring/           # Telegram alerts & commands
│   └── risk/                 # Risk guards + Correlation Manager
│
├── core_strategy/
│   └── strategies/           # Momentum, Breakout, Mean Reversion
│
├── ml/
│   ├── ensemble_scorer.py    # XGBoost + LSTM ensemble
│   ├── model_monitor.py      # Production model monitoring
│   └── training/             # Model training scripts
│
├── analysis/
│   ├── realistic_backtester.py  # Production-grade backtesting
│   ├── monte_carlo.py           # Monte Carlo simulation
│   └── trade_analytics.py       # Trade analysis
│
├── dashboard/
│   ├── app.py                   # Main dashboard
│   └── pages/
│       ├── analytics.py         # Trade analytics
│       ├── ml_monitor.py        # ML model monitoring
│       ├── monte_carlo.py       # Monte Carlo visualization
│       └── monthly_reports.py   # Signal heatmap & reports
│
├── data/
│   ├── historical/           # OHLCV data (BTC, ETH)
│   └── trades.db             # Trade history
│
├── models/                   # Trained ML models
└── start_bot.py              # Entry point
```

## 📈 Dashboard

Real-time monitoring at `http://localhost:8502`:

| Page | Features |
|------|----------|
| **Main** | Equity curve, positions, risk alerts |
| **Analytics** | Strategy/symbol breakdown, time analysis |
| **ML Monitor** | Drift detection, feature importance |
| **Monte Carlo** | Simulation results, stress tests |
| **Monthly Reports** | Signal heatmap, calendar view |

## 📈 Backtesting

```bash
# Update historical data
python data/update_historical.py

# Run realistic backtest
python -m analysis.realistic_backtester --data data/historical/BTCUSDT_5m.csv

# Run Monte Carlo simulation
python -m analysis.monte_carlo --trades 100 --runs 1000
```

## 🔧 Configuration

### Environment Variables (.env)
```env
BINANCE_API_KEY=your_api_key
BINANCE_API_SECRET=your_secret
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

## 🛡️ Safety Features

- **Paper Trading Mode**: Default mode, simulates trades with real prices
- **Quality Score Filter**: Minimum 55/100 score required
- **Regime Filter**: No trades in ranging markets (ADX < 20)
- **Market Hours Filter**: Skip 22:00-02:59 UTC (low liquidity)
- **Cooldown Period**: 10 bars wait after each trade exit
- **Correlation Limit**: Max 2 highly correlated positions
- **Max Positions**: Limited to 3 concurrent positions

## ⚠️ Disclaimer

This software is for educational purposes only. Cryptocurrency trading carries significant risk. Past performance does not guarantee future results. Trade at your own risk.

## 📝 License

MIT License
