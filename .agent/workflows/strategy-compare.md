---
description: İki farklı strateji veya indikatör kombinasyonunu A/B karşılaştır. OptimizedBacktest ile tablolu rapor oluştur.
---

# /strategy-compare — Strateji A/B Karşılaştırma Workflow

İki farklı `IndicatorCombo`'yu aynı veri üzerinde karşılaştırır.

## Ne Zaman Kullanılır
- Yeni GA combo ile mevcut aktif stratejiyi karşılaştırmak istediğinde
- Optuna optimize edilmiş vs orijinal combo'yu karşılaştırmak istediğinde
- Farklı SL/TP multiplier'larının etkisini ölçmek istediğinde
- `strategy_candidate.json` → `strategy_active.json` geçişini onaylamak istediğinde

## Adımlar

### 1. Karşılaştırılacak Setleri Belirle
- **Set A**: `analysis/strategy_active.json` (mevcut aktif)
- **Set B**: `analysis/strategy_candidate.json` veya `strategy_optimized_*.json` (yeni aday)
- Ya da kullanıcının verdiği iki farklı `IndicatorCombo` dict'i

### 2. Sinyalleri Üret
```python
from ml.indicator_discoverer import compute_combo_signals, IndicatorCombo

combo_a = IndicatorCombo(**json.load(open("analysis/strategy_active.json"))["combo"])
combo_b = IndicatorCombo(**json.load(open("analysis/strategy_candidate.json"))["combo"])

signals_a = {ts: s for ts, s in compute_combo_signals(df, combo_a.to_dict()).items() if s in ("LONG","SHORT")}
signals_b = {ts: s for ts, s in compute_combo_signals(df, combo_b.to_dict()).items() if s in ("LONG","SHORT")}
```

### 3. Her İkisini Aynı Veriyle Backtest Et
```python
from analysis.optimized_backtest import OptimizedBacktest

def run_bt(signals, combo, df):
    bt = OptimizedBacktest(
        sl_atr_mult=combo.get("hard_stop_loss_atr", 2.5),
        tp_atr_mult=combo.get("tp_atr_mult", 2.5),
        fixed_size_mode=True,
        fee_rate=0.001,
        slippage_model="dynamic",
        dual_hit_policy="conservative",
    )
    bt._external_signals = signals
    return bt.run(df)

res_a = run_bt(signals_a, combo_a_dict, df_oos)
res_b = run_bt(signals_b, combo_b_dict, df_oos)
```

### 4. Karşılaştırma Tablosu
```
| Metrik            | Set A (Aktif) | Set B (Aday)  | Fark    |
|-------------------|---------------|---------------|---------|
| Total Return %    |          12.5 |          15.2 | +2.7 ✅ |
| Win Rate %        |          58.3 |          55.1 | -3.2 ⚠️ |
| Profit Factor     |          1.85 |          2.10 | +0.25 ✅|
| Max Drawdown %    |          -8.2 |         -11.5 | -3.3 ⚠️ |
| Sharpe Ratio      |          1.42 |          1.65 | +0.23 ✅|
| Sortino Ratio     |          1.80 |          2.10 | +0.30 ✅|
| Calmar Ratio      |          0.65 |          0.72 | +0.07 ✅|
| Total Trades      |           156 |           143 | -13     |
| TP Hit Rate %     |          42.0 |          48.0 | +6.0 ✅ |
```

### 5. Karar Kriterleri
- Sharpe, Sortino ve Calmar'da **aynı anda** iyileşme → güçlü sinyal
- DrawDown artıyorsa → ⚠️ dikkat et  
- Trade sayısı %25'ten fazla düştüyse → ⚠️ istatistiksel anlam azaldı
- Walk-forward sonuçlarıyla tutarlı mı? → tek dönem parlama olabilir

## Önemli Kurallar
- **Aynı OOS verisi** kullan — eğitim seti değil
- `analysis/discovery_runs/results/` altındaki governance artifact'ları referans al
- Risk-adjusted metrikler (Sharpe, Sortino, Calmar) raw return'den önemli
- Optuna sonuçlarını mutlaka walk-forward ile doğrula
