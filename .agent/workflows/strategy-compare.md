---
description: İki farklı strateji veya indikatör kombinasyonunu A/B karşılaştır. OptimizedBacktest ile tablolu rapor oluştur.
---

# /strategy-compare — Strateji A/B Karşılaştırma Workflow

İki farklı combo'yu aynı veri üzerinde karşılaştırır.

## Ne Zaman Kullanılır
- `strategy_candidate.json` → `strategy_active.json` geçişini onaylamak
- Optuna optimize edilmiş vs orijinal combo'yu karşılaştırmak
- Pipeline sonrası farklı promoted combo'ları ölçmek
- Farklı SL/TP multiplier'larının etkisini ölçmek

---

## Adım 1: Karşılaştırılacak Strateji Dosyalarını Belirle

```python
import json
combo_a = json.load(open("analysis/strategy_active.json"))["combo"]         # Mevcut
combo_b = json.load(open("analysis/strategy_candidate.json"))["combo"]      # Aday
# veya
combo_b = json.load(open("analysis/strategy_optimized_cvd_divergence_fvg.json"))["combo"]
```

---

## Adım 2: Sinyalleri Üret

```python
import pandas as pd
from ml.indicator_signals import compute_combo_signals

df = pd.read_csv("data/historical/SOLUSDT_15m.csv", index_col=0, parse_dates=True)

signals_a = {ts: s for ts, s in compute_combo_signals(df, combo_a).items() if s in ("LONG","SHORT")}
signals_b = {ts: s for ts, s in compute_combo_signals(df, combo_b).items() if s in ("LONG","SHORT")}
print(f"A: {len(signals_a)} sinyal | B: {len(signals_b)} sinyal")
```

---

## Adım 3: Her İkisini Aynı Veriyle Backtest Et

```python
from analysis.optimized_backtest import OptimizedBacktest

def run_bt(signals, combo, df):
    bt = OptimizedBacktest(
        sl_atr_mult=combo.get("hard_stop_loss_atr", 2.5),
        tp_atr_mult=combo.get("tp_atr_mult", 4.0),
        trail_start=combo.get("trailing_activation_atr", 2.5),
        trail_mult_low=combo.get("trailing_step_atr", 0.5),
        trail_mult_mid=combo.get("trailing_step_atr", 0.5),
        trail_mult_high=combo.get("trailing_step_atr", 0.5),
        max_bars=int(combo.get("max_bars", 30)),
        partial_close_pct=float(combo.get("partial_close_pct", 999)),
        partial_size=float(combo.get("partial_size", 0)),
        stale_timeout_bars=int(combo.get("stale_timeout_bars", 0)),
        stale_min_profit=float(combo.get("stale_min_profit", 0.003)),
        retrace_trigger=float(combo.get("retrace_trigger", 999)),
        retrace_exit_pct=float(combo.get("retrace_exit_pct", 999)),
        fixed_size_mode=True,
        fee_rate=0.001,
        slippage_model="fixed",
        dual_hit_policy="conservative",
    )
    bt._external_signals = signals
    return bt.run(df)

# OOS verisi üzerinde karşılaştır
oos_df = df.iloc[-int(len(df)*0.25):]   # Son %25 bar
res_a = run_bt(signals_a, combo_a, oos_df)
res_b = run_bt(signals_b, combo_b, oos_df)
```

---

## Adım 4: Karşılaştırma Tablosu

```
| Metrik              | Set A (Aktif) | Set B (Aday)  | Fark     |
|---------------------|---------------|---------------|----------|
| Total Return %      |          12.5 |          15.2 | +2.7 ✅  |
| Win Rate %          |          58.3 |          55.1 | -3.2 ⚠️  |
| Profit Factor       |          1.85 |          2.10 | +0.25 ✅  |
| Max Drawdown %      |          -8.2 |         -11.5 | -3.3 ⚠️  |
| Sharpe Ratio        |          1.42 |          1.65 | +0.23 ✅  |
| Total Trades        |           156 |           143 | -13       |
| Partial Close hits  |            32 |            28 |           |
| Stale Exit hits     |             8 |            12 |           |
```

---

## Adım 5: Karar

- Sharpe, Sortino **ve** Calmar üçü birden iyileştiyse → güçlü sinyal
- Max Drawdown artıyorsa → ⚠️ dikkat
- Trade sayısı %25+ düştüyse → ⚠️ istatistiksel anlam azaldı
- Walk-forward sonuçlarıyla tutarlı mı? (pipeline_runs/latest/phase4_walkforward.json)

## Kritik Kurallar
- **Aynı OOS verisi** kullan — eğitim verisinde karşılaştırma yanıltıcıdır
- `compute_combo_signals` → `ml/indicator_signals.py`'den import et (indicator_discoverer.py yok)
- Risk-adjusted metrikler (Sharpe, Sortino, Calmar) raw return'den önemli
- Tercihini pipeline walk-forward skoru destekliyorsa → aktifleştir
