# TradeML - Elite Algorithmic Trading System

A professional-grade, hedge fund style algorithmic trading platform with ML-driven strategy selection, structural alpha generation, and production-ready risk management.

## 🏛️ System Architecture

```
TradeML/
├── ml/                          # ML & Professional Components
│   ├── alpha/                   # Structural Edge Sources
│   │   ├── order_flow.py        # Volume delta, absorption patterns
│   │   ├── volatility_squeeze.py # BB/KC squeeze detection
│   │   └── session_edge.py      # London/NY killzone timing
│   ├── meta_learner.py          # Strategy selector (XGBoost)
│   ├── regime_classifier.py     # Market regime detection
│   ├── drift_detector.py        # Concept drift monitoring
│   ├── stress_testing.py        # Adversarial scenarios
│   ├── portfolio_optimizer.py   # Volatility parity allocation
│   ├── rl_agent.py              # PPO trading agent
│   ├── academic_report.py       # CV/thesis generator
│   ├── data_quality.py          # Data validation & bias check
│   ├── execution_layer.py       # Order simulation
│   └── model_governance.py      # Kill-switch & versioning
├── strategies/                  # Trading Strategies
├── portfolio/                   # Position Management  
├── risk/                        # Risk Controls
└── tests/                       # Unit Tests
```

## ✨ Key Features

### 1️⃣ Structural Alpha
- Order flow proxy (volume delta, absorption)
- Volatility squeeze → expansion patterns
- Session-based edge (killzones)

### 2️⃣ ML Components
- XGBoost market regime classifier
- Meta-learning strategy selector
- Concept drift detection with KS test

### 3️⃣ Risk Management
- Kelly criterion position sizing
- Volatility parity portfolio allocation
- Automatic kill-switch

### 4️⃣ Production Ready
- Walk-forward validation
- Monte Carlo stress testing
- Order execution simulation
- Model versioning & governance

## 🚀 Quick Start

```python
# Import ML components
from ml import (
    RegimeClassifier,
    MetaLearner,
    AdvancedPositionSizer,
    RealisticBacktest,
)

# Initialize
classifier = RegimeClassifier()
meta_learner = MetaLearner()
sizer = AdvancedPositionSizer()

# Train on data
classifier.train(df)
meta_learner.train(df)

# Predict
regime = classifier.predict(df)
strategy = meta_learner.predict(df)
position = sizer.optimal_size(capital, price, atr)
```

## 📊 Performance Metrics

Target benchmarks:
- Sharpe Ratio: > 1.5
- Max Drawdown: < 15%
- Win Rate: > 55%

## ⚠️ Constraints

- **No HFT**: Minimum 60s holding period
- **No News Trading**: Price-based signals only
- **Liquidity Filter**: Min $1M daily volume

## 📜 License

MIT License

---

*Built for academic research and professional trading development.*
