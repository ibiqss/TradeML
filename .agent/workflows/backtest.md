---
description: Backtest çalıştır ve sonuçları analiz et. ML sinyalleriyle veya GA combo ile hızlıca test çalıştırıp detaylı performans raporu oluştur.
---

# /backtest — Backtest Çalıştırma & Analiz Workflow

`analysis/optimized_backtest.py` engine'ini kullanır. Sinyaller `_external_signals` (GA combo) üzerinden gelir.

> **Temel Kural**: Backtest'te yaptığın her exit mantığı değişikliği live bot'a da birebir yansımalı.
> Backtest parity kontrol listesi için bkz. `/code-review` → "Backtest Paritesi" bölümü.

---

## Ne Zaman Kullanılır
- Yeni GA combo'yu doğrulamak
- `strategy_active.json` ile performans ölçmek
- Exit parametrelerinin etkisini test etmek
- Yeni indikatör veya filtre ekledikten sonra OOS doğrulama

---

## Adım 1: Gerekli Dosyaları Kontrol Et

```powershell
# Tarihsel veri var mı?
Test-Path "data/historical/SOLUSDT_15m.csv"
Test-Path "data/historical/BTCUSDT_15m.csv"

# Aktif strateji var mı?
Test-Path "analysis/strategy_active.json"
```

Eksikse → `/data-update` veya `/optimize` çalıştır.

---

## Adım 2: Backtest Çalıştır

**Seçenek A — strategy_active.json ile:**
```python
import json, pandas as pd
from ml.indicator_discoverer import compute_combo_signals
from analysis.optimized_backtest import OptimizedBacktest

df = pd.read_csv("data/historical/SOLUSDT_15m.csv", index_col=0, parse_dates=True)
combo = json.load(open("analysis/strategy_active.json"))["combo"]
signals = compute_combo_signals(df, combo)

bt = OptimizedBacktest(
    sl_atr_mult=combo.get("hard_stop_loss_atr", 2.0),
    tp_atr_mult=combo.get("tp_atr_mult", 3.0),
    leverage=10, risk_per_trade=0.02,
    fee_rate=0.001, slippage_model="dynamic",
    dual_hit_policy="conservative",
)
bt._external_signals = {ts: sig for ts, sig in signals.items() if sig in ("LONG", "SHORT")}
result = bt.run(df)
```

**Seçenek B — Son GA checkpoint ile:**
```python
import json
checkpoint = json.load(open("analysis/discovery_runs/checkpoints/latest.json"))
combo = checkpoint["best_combo"]
# ... aynı pattern
```

---

## Adım 3: Warmup Notu

```python
# Backtest warmup: EMA200 ve CVD convergence için
start_idx = min(200, len(df) // 3)
# OptimizedBacktest bu değeri internal olarak uygular.
# Kısa veri setinde (< 500 bar) sonuçlara güvenme.
```

> **CVD notu**: CVD (Cumulative Volume Delta) path-dependent'tır. Kısa geçmişle
> hesaplanan CVD değerleri uzun geçmişten farklı olur. Hem backtest hem live bot
> en az **2000 bar** veri ile çalışmalı. Live bot `candle_fetch_limit=2000` ile
> başlangıçta yeterli geçmişi çeker.

---

## Adım 4: Sonuç Değerlendirme

```
📊 Backtest Sonuç Raporu
========================
Total Return:    X%
Win Rate:        X%
Profit Factor:   X.XX
Max Drawdown:    X%
Sharpe Ratio:    X.XX
Sortino Ratio:   X.XX
Total Trades:    X
Avg Hold Bars:   X

Exit Breakdown:
  TP:       X%
  SL:       X%  
  Trailing: X%
  Partial:  X%
  MaxTime:  X%
  Stale:    X%
  Retrace:  X%
  Reversal: X%
```

### GA Gate Kriterleri (geçmesi zorunlu):
| Metrik | Minimum |
|--------|---------|
| Sharpe | ≥ 1.2 |
| Max DD | ≤ 12% |
| Profit Factor | ≥ 1.25 |
| Trade sayısı | ≥ 80 |

---

## Adım 5: Sonuçları Kaydet

```powershell
# Otomatik kayıt (genellikle backtest scripti yapar)
# Manuel kayıt:
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
Copy-Item "analysis/backtest_result.json" "analysis/discovery_runs/results/backtest_$timestamp.json"
```

---

## Kritik Kurallar
- Backtest'te çalışan her exit mantığı → live bot'ta da **aynı parametreler** kullanılmalı
- Sadece IS (in-sample) sonucuna bakma → walk-forward ile OOS doğrula
- Overfitting tuzağı: çok fazla parametre optimize etme, özellikle az trade sayısı varsa
- Veri yolu: `data/historical/{SYMBOL}USDT_15m.csv`
