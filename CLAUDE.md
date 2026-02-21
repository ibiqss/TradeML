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
│   └── discovery_store.py         # DiscoveryStore: JSONL kayıt, summary, prune
├── analysis/
│   ├── optimized_backtest.py      # OptimizedBacktest engine (_external_signals)
│   ├── discovery_runs/
│   │   ├── results/               # GA tamamlanmış run sonuçları
│   │   ├── checkpoints/           # Her generation checkpoint + latest.json
│   │   └── progress/              # Run event log (JSONL) + latest.json
│   ├── strategy_active.json       # Live bot'un okuduğu aktif strateji
│   ├── strategy_candidate.json    # Gate'i geçen yeni aday
│   ├── strategy_rules.json        # Fallback / eski format
│   └── indicator_analysis.json    # indicator_analyzer.py çıktısı
├── live_trading/
│   ├── live_botv2.py              # Ana trading bot entrypoint
│   ├── core/
│   │   ├── config.py              # BotConfig dataclass
│   │   ├── exchange.py            # CCXT exchange wrapper
│   │   └── data_fetcher.py        # Candle verisi
│   └── strategies/
│       ├── factory.py             # Strateji auto-detect
│       ├── indicator_combo.py     # IndicatorComboStrategy (GA combo → live)
│       └── ml_rules.py            # MLRulesStrategy (strategy_rules.json → live)
├── data/historical/               # {SYMBOL}USDT_15m.csv
├── tests/                         # pytest suite (129 tests)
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

# Bot çalıştırma (live)
python live_trading/live_botv2.py
```

## GA Pipeline
1. `indicator_analyzer.py` → `indicator_analysis.json` (ML feature importance)
2. `indicator_discoverer.py` → GA arama → en iyi `IndicatorCombo`
3. Gate kontrolü: **Sharpe ≥ 1.2, MaxDD ≤ 12%, PF ≥ 1.25, Trades ≥ 80**
4. Gate geçildi → `strategy_candidate.json`
5. Deploy → `strategy_active.json` → live bot okur

## Exit Management (OptimizedBacktest)
| Exit | Tetikleyici | Order |
|------|-------------|-------|
| SL | ATR × sl_atr_mult | Market (slippage var) |
| TP | ATR × tp_atr_mult | Limit (slippage yok) |
| Breakeven | +BE_trigger% PnL → SL entry'e | — |
| Trailing | Close-based, 3 kademe ATR | Dynamic |
| Partial Close | +partial_pct% PnL | Market |
| Early Exit | < N bar & negatif PnL | Market |
| Stale Exit | > N bar & < min profit | Market |
| Max Time | > max_bars (≤96) | Market |
| Retrace | Peak'ten %retrace düşüş | Market |

## Configuration
- `live_trading/core/config.py` → `BotConfig` — tüm parametreler
- `.env` → API keys (ASLA commit etme!)
