---
description: Backtest çalıştır ve sonuçları analiz et. ML sinyalleriyle veya GA combo ile hızlıca test çalıştırıp detaylı performans raporu oluştur.
---

# /backtest — Backtest Çalıştırma & Analiz Workflow

`analysis/optimized_backtest.py` engine'ini kullanır. Sinyaller `_external_signals` (GA combo) üzerinden gelir.

## Ne Zaman Kullanılır
- GA çalıştırdıktan sonra en iyi combo'yu doğrulamak istediğinde
- `strategy_active.json` / `strategy_rules.json` ile backtest yapmak istediğinde
- Farklı SL/TP parametrelerinin etkisini test etmek istediğinde
- Strateji değişikliği sonrası OOS doğrulama yapmak istediğinde

## Adımlar

### 1. Gerekli Dosyaları Kontrol Et
- `data/historical/SOLUSDT_15m.csv` (veya BTCUSDT) mevcut mu?
- `analysis/strategy_active.json` veya `analysis/strategy_rules.json` var mı?
- `analysis/discovery_runs/checkpoints/latest.json` var mı? (GA checkpoint için)

### 2. Sinyal Kaynağını Belirle
**Seçenek A — GA Combo (IndicatorCombo)**
```python
from ml.indicator_discoverer import compute_combo_signals, IndicatorCombo
combo = IndicatorCombo(...)  # ya da latest.json'dan yükle
signals = compute_combo_signals(df, combo.to_dict())
bt._external_signals = {ts: sig for ts, sig in signals.items() if sig in ("LONG","SHORT")}
```

**Seçenek B — strategy_active.json (ML Rules)**
```python
import json
rules = json.load(open("analysis/strategy_active.json"))
# live_trading/strategies/ml_rules.py → MLRulesStrategy mantığı
```

### 3. Backtest Çalıştır
```python
from analysis.optimized_backtest import OptimizedBacktest
bt = OptimizedBacktest(
    sl_atr_mult=2.5, tp_atr_mult=2.5,
    leverage=10, risk_per_trade=0.02,
    fixed_size_mode=True, fee_rate=0.001,
    slippage_model="dynamic", dual_hit_policy="conservative",
)
bt._external_signals = signals_dict
result = bt.run(df)
```

### 4. Sonuç Raporu
Raporla (artık şunlar da mevcut):
- **Total Return** (%), **Win Rate** (%), **Profit Factor**
- **Max Drawdown** (%), **Sharpe Ratio**, **Sortino Ratio**, **Calmar Ratio**
- **Total Trades** / Win / Loss / Avg holding bars
- **Exit breakdown**: TP / SL / BE / TS / MAX_TIME / EARLY / STALE / RETRACE

### 5. Değerlendirme Kriterleri
- Sharpe < 1.0 → ⚠️ zayıf risk-adjusted getiri
- Max Drawdown > 15% → ⚠️ yüksek risk
- Profit Factor < 1.25 → ❌ GA gate'ini geçemez
- Trade sayısı < 50 → ⚠️ istatistiksel anlam zayıf
- TP hit rate < 30% → ⚠️ çıkışlar exit logic'e bağlı

## Önemli Kurallar
- Backtest warmup `start_idx = min(200, n_bars//3)` — kısa veriyle test etme
- Veri yolu: `data/historical/{SYMBOL}USDT_15m.csv`
- Sonuçları `analysis/discovery_runs/results/` altına kaydet
