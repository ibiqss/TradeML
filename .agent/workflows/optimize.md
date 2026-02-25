---
description: GA (Genetik Algoritma) ile indikatör kombinasyonu keşfet, Optuna ile fine-tune et, walk-forward ile doğrula.
---

# /optimize — Strateji Keşif & Optimizasyon Pipeline

Full pipeline: GA keşif → Optuna fine-tune → Walk-forward validation → Deploy

## Ne Zaman Kullanılır
- Yeni indikatör kombinasyonu aramak istediğinde
- Önceki GA run'ını devam ettirmek istediğinde (`--resume`)
- Bulunan combo'yu Optuna ile fine-tune etmek istediğinde
- Stratejiyi OOS ile doğrulamak istediğinde

## Pipeline Adımları

### 1. GA Keşif — `ml/indicator_discoverer.py`
```powershell
# Normal run
py ml/indicator_discoverer.py --symbol SOL --population 50 --generations 30

# Checkpoint'ten devam
py ml/indicator_discoverer.py --symbol SOL --resume

# ML-guided (indicator_analysis.json kullanır)
py ml/indicator_discoverer.py --symbol SOL --population 50 --generations 30 --ml-guided
```
- Gate: Sharpe ≥ 1.2, MaxDD ≤ 12%, PF ≥ 1.25, trades ≥ 80
- Checkpoint: `analysis/discovery_runs/checkpoints/latest.json`
- Sonuç: `analysis/strategy_candidate.json`

### 2. Optuna Fine-tune (Opsiyonel) — `analysis/parameter_optimizer.py`
```powershell
py analysis/parameter_optimizer.py --symbol SOL --trials 100
```
- Input: `strategy_candidate.json` veya `strategy_active.json`
- Optimize eder: SL/TP ATR multiplier, trailing activation/step, partial close, stale/retrace params
- Output: `analysis/strategy_optimized_{combo_name}.json`

### 3. Walk-Forward Validation (Opsiyonel) — `analysis/walk_forward_validator.py`
```powershell
py analysis/walk_forward_validator.py --symbol SOL
```
- Rolling walk-forward: 3 aylık IS window, 1 aylık OOS window
- Overfitting tespiti: OOS vs IS consistency
- Output: Pass/fail raporu

### 4. Stratejiyi Aktifleştir
Gate'i geçen aday varsa:
```powershell
# GA çıktısını aktifleştir
Copy-Item "analysis/strategy_candidate.json" "analysis/strategy_active.json"

# Veya Optuna optimize edilmiş versiyonu
Copy-Item "analysis/strategy_optimized_*.json" "analysis/strategy_active.json"
```

### 5. Deploy
```powershell
# /live-deploy workflow'unu çalıştır
```

## Ön Kontroller
- Veri dosyası: `data/historical/SOLUSDT_15m.csv`
- Checkpoint: `analysis/discovery_runs/checkpoints/latest.json`
- İndikatör analizi: `analysis/indicator_analysis.json`

## Klasör Yapısı
```
analysis/discovery_runs/
  results/       ← Tamamlanmış run sonuçları (governance artifact)
  checkpoints/   ← Her generation checkpoint (resume için)
    latest.json  ← En son checkpoint
  progress/      ← Run event log (JSONL stream)
    latest.json  ← Son run özeti
```

## Önemli Kurallar
- GA bitmeden `Ctrl+C` ile durdurmak güvenli — checkpoint otomatik kaydedilir
- `--resume` ile aynı run'a devam edilir
- Overfitting riski: çok fazla generation çalıştırma, walk-forward ile doğrula
- Optuna sonuçlarını mutlaka walk-forward ile test et
