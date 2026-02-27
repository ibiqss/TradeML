---
description: Strategy Pipeline V2 ile sinyal keşfet, Optuna ile fine-tune et, walk-forward ile doğrula.
---

# /optimize — Strateji Keşif & Optimizasyon Pipeline

**Gerçek pipeline**: `ml/strategy_pipeline.py` — 4 aşamalı sistematik keşif.
GA tabanlı sistem kullanılmıyor, bunun yerine: Signal Screening → Combo Building → Optuna → Walk-Forward.

---

## Ne Zaman Kullanılır
- Yeni sinyal kombinasyonu aramak istediğinde
- Mevcut stratejinin edge'i zayıfladığında
- Optuna ile sadece exit parametrelerini fine-tune etmek istediğinde
- OOS doğrulama yapmak istediğinde

---

## Veri Güncel mi?

```powershell
python -c "import pandas as pd; df=pd.read_csv('data/historical/SOLUSDT_15m.csv',index_col=0,parse_dates=True); print('Son bar:', df.index[-1], '| Bar sayısı:', len(df))"
```

Gerekli: ≥ 6000 bar (~2.5 ay). Eksikse → `/data-update`.

---

## Seçenek A — Full Pipeline (Tüm 4 Aşama)

```powershell
# Baştan sona tam çalıştır
python ml/strategy_pipeline.py --symbol SOL --trials 200 --wf-windows 6

# Belirli bir aşamadan devam et (örn. Phase 3'ten)
python ml/strategy_pipeline.py --symbol SOL --trials 200 --skip-to 3

# Farklı parametre dene
python ml/strategy_pipeline.py --symbol SOL --trials 300 --top-combos 30 --top-optimize 15
```

**Aşamalar:**
| Aşama | Dosya | Ne Yapar |
|-------|-------|----------|
| 1 - Signal Screening | `ml/signal_screener.py` | 18 sinyali tek tek test eder, viable olanları seçer |
| 2 - Combo Building | `ml/combo_builder.py` | Uncorrelated sinyalleri kombine eder, backtest ile ranklar |
| 3 - Optuna | `analysis/parameter_optimizer.py` | En iyi N combo'yu fine-tune eder |
| 4 - Walk-Forward | `analysis/walk_forward_validator.py` | OOS robustness test, `promoted=True` olanları seçer |

**Çıktılar:**
```
analysis/pipeline_runs/{run_id}/
  phase1_screening.json   ← Viable sinyaller
  phase2_combos.json      ← Ranked combolar
  phase3_optimized.json   ← Optuna sonuçları
  phase4_walkforward.json ← WF sonuçları
  strategy_final.json     ← En iyi promoted combo
analysis/strategy_candidate.json  ← Pipeline çıktısı buraya kopyalanır
```

---

## Seçenek B — Sadece Optuna (Mevcut Stratejiyi Fine-tune)

`strategy_active.json` veya `strategy_candidate.json`'u fine-tune etmek için:

```powershell
# Aktif stratejiyi fine-tune
python analysis/parameter_optimizer.py --input analysis/strategy_active.json --symbol SOL --trials 300

# Candidate'i fine-tune
python analysis/parameter_optimizer.py --input analysis/strategy_candidate.json --symbol SOL --trials 200
```

Çıktı: `analysis/strategy_optimized_{combo_name}.json`

---

## Seçenek C — Sadece Walk-Forward (Phase 4 Re-run)

```powershell
python analysis/walk_forward_validator.py --symbol SOL --input analysis/pipeline_runs/latest/phase3_optimized.json --windows 6
```

---

## Promotion Kriterleri (Walk-Forward Gate)

Walk-forward'dan geçmesi için:

| Kriter | Minimum |
|--------|---------|
| avg_test_score | > 0.05 |
| robustness_ratio (test/train) | > 0.40 |
| stress_test_score | > 0.0 |
| Geçerli window sayısı | ≥ n_windows / 2 |

---

## Stratejiyi Aktifleştir

Pipeline bitince `strategy_candidate.json` otomatik oluşur.

```powershell
# Son pipeline sonucunu kontrol et
python -c "
import json
d = json.load(open('analysis/strategy_candidate.json'))
c = d.get('combo', {})
m = d.get('meta', {})
print('Strateji:', c.get('signal_trigger'), '+', c.get('extra_triggers'))
print('SL:', c.get('hard_stop_loss_atr'), '| TP:', c.get('tp_atr_mult'))
print('partial_pct:', c.get('partial_close_pct'), '(% birim)')
print('WF robustness:', m.get('robustness_ratio'))
print('WF avg_test_score:', m.get('avg_test_score'))
"

# Aktif yap
Copy-Item "analysis/strategy_candidate.json" "analysis/strategy_active.json"
```

---

## Kritik Kurallar
- Pipeline çıktısı `analysis/pipeline_runs/latest/` altında her zaman var
- `--skip-to 3` ile Phase 1-2'yi atlayıp sadece Optuna + WF çalıştırabilirsin
- `partial_close_pct` JSON'da % formdadır (örn `8.0`), `indicator_combo.py` `/100` dönüşümünü yapar — JSON'a decimal yazma
- Yeni exit parametresi eklersen: `PARAM_MAP` (config.py) + `Position` (models.py) + `indicator_combo.py` metadata + `entry_engine.py` + `exit_engine.py` — hepsini güncelle (bkz. `/code-review` "Backtest Paritesi")
