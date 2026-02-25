# TradeBOTU — Project Guide

## Project Overview
Binance Futures üzerinde SOL/USDT (ve BTC/USDT) scalping botu.
ML tabanlı indikatör keşfi (Genetic Algorithm) + 15m timeframe + 10x kaldıraç.
Her run GA ile `IndicatorCombo` bulur, backtest gate'ini geçerse `strategy_active.json`'a yazar.

## Tech Stack
- Python 3.13, CCXT, Pandas, NumPy, LightGBM
- Telegram Bot API (alerts/remote commands)
- Multiprocessing (parallel GA evaluation)

## Project Structure
```
TradeBOTU/
├── ml/
│   ├── indicator_discoverer.py    # GA: IndicatorDiscoverer, IndicatorCombo, compute_combo_signals
│   ├── indicator_analyzer.py      # ML: hangi indikatör grupları daha iyi?
│   ├── indicator_signals.py       # Tüm indikatör hesaplamaları (SuperTrend, CVD, vb.)
│   ├── feature_engine.py          # generate_features() → LightGBM feature matrix
│   ├── strategy_discoverer.py     # ML rule discovery (LightGBM → kurallar)
│   ├── regime_detector.py         # RegimeDetector: trending/ranging/volatile/breakout
│   ├── combo_builder.py           # Build IndicatorCombo from config/GA
│   └── discovery_store.py         # DiscoveryStore: JSONL kayıt, summary, prune
├── analysis/
│   ├── optimized_backtest.py      # OptimizedBacktest engine (_external_signals)
│   ├── parameter_optimizer.py     # Optuna-based combo parameter optimization
│   ├── walk_forward_validator.py  # Walk-forward out-of-sample validation
│   ├── discovery_runs/
│   │   ├── results/               # GA tamamlanmış run sonuçları
│   │   ├── checkpoints/           # Her generation checkpoint + latest.json
│   │   └── progress/              # Run event log (JSONL) + latest.json
│   ├── strategy_active.json       # Live bot'un okuduğu aktif strateji
│   ├── strategy_candidate.json    # Gate'i geçen yeni aday
│   └── indicator_analysis.json    # indicator_analyzer.py çıktısı
├── live_trading/
│   ├── live_botv2.py              # Ana trading bot entrypoint
│   ├── core/
│   │   ├── bot.py                 # LiveTradingBot orchestrator (main loop, heartbeat)
│   │   ├── config.py              # BotConfig dataclass + COMBO_TO_CONFIG_MAP
│   │   ├── entry_engine.py        # Pre-entry checks + trade execution
│   │   ├── exit_engine.py         # All exit logic (SL/TP/trailing/partial/stale/retrace)
│   │   ├── risk_engine.py         # Position sizing + drawdown + loss streak
│   │   ├── order_executor.py      # Market/SL/TP orders with retry + slippage logging
│   │   ├── signal_engine.py       # Strategy routing (primary + shadow)
│   │   ├── data_fetcher.py        # REST + WebSocket candle data
│   │   ├── position.py            # PositionManager + TradeHistoryManager
│   │   ├── models.py              # Immutable dataclasses (Position, Signal, TradeSetup)
│   │   ├── metrics.py             # Runtime metrics export
│   │   └── telegram.py            # Telegram notification client
│   └── strategies/
│       ├── factory.py             # Strateji auto-detect
│       ├── indicator_combo.py     # IndicatorComboStrategy (GA combo → live)
│       └── ml_rules.py            # MLRulesStrategy (shadow mode)
├── data/historical/               # {SYMBOL}USDT_15m.csv
├── tests/                         # pytest suite
├── deploy/                        # Oracle Cloud deployment scripts
├── .env                           # API keys (ASLA commit etme!)
└── requirements.txt
```

## Commands
```bash
# İndikatör analizi (hangi gruplar daha iyi)
python ml/indicator_analyzer.py --symbol SOL --forward-bars 4

# GA ile en iyi combo keşfet
python ml/indicator_discoverer.py --symbol SOL --population 50 --generations 30

# Checkpoint'ten devam et
python ml/indicator_discoverer.py --symbol SOL --resume

# Backtest (preset karşılaştırma)
python analysis/optimized_backtest.py

# Test suite
python -m pytest tests/ -q

# Bot çalıştırma (live — Oracle'da)
python live_trading/live_botv2.py --live
```

## GA Pipeline
1. `indicator_analyzer.py` → `indicator_analysis.json` (ML feature importance)
2. `indicator_discoverer.py` → GA arama → en iyi `IndicatorCombo`
3. Gate kontrolü: **Sharpe ≥ 1.2, MaxDD ≤ 12%, PF ≥ 1.25, Trades ≥ 80**
4. Gate geçildi → `strategy_candidate.json`
5. (Optional) `parameter_optimizer.py` → Optuna fine-tuning
6. (Optional) `walk_forward_validator.py` → OOS validation
7. Deploy → `strategy_active.json` → live bot okur

## Exit Management (Backtest + Live)
| Exit | Tetikleyici | Order |
|------|-------------|-------|
| SL | ATR × sl_atr_mult | Market (slippage var) |
| TP | ATR × tp_atr_mult | Limit (slippage yok) |
| Trailing | ATR-based, combo params (activation/step) | Dynamic SL |
| Partial Close | +partial_pct% PnL → kısmi kapatma | Market |
| Stale Exit | > N bar & < min profit | Market |
| Max Time | > max_bars (≤48) | Market |
| Retrace | Peak'ten %retrace düşüş | Market |
| Signal Reversal | Ters sinyal gelirse → close | Market |

> **Kaldırılan exit'ler:** breakeven, early_exit, profit_protection (dead code temizlendi)

## Order Execution (Live Bot)
- Market orders: **3x retry** + exponential backoff
- SL/TP orders: **2x retry** + non-retryable error classification
- Fill verification + slippage logging
- Emergency Telegram alert: SL fail + close fail = unprotected position

## Position Sizing
```
size = risk_amount / sl_distance  (leverage bölmesi YOK)
risk_amount = balance × risk_per_trade
sl_distance = |entry - SL|
max_notional = balance × leverage × 50%
```

## Configuration
- `live_trading/core/config.py` → `BotConfig` — tüm parametreler
- `.env` → API keys (ASLA commit etme!)
