---
description: GA (Genetik Algoritma) ile indikatör kombinasyonu keşfet. indicator_discoverer.py ile population-based search, checkpoint resume, discovery_store kayıt.
---

# /optimize — GA Tabanlı İndikatör Keşfi

`ml/indicator_discoverer.py` içindeki `IndicatorDiscoverer` sınıfını kullanır.
Sonuçlar `analysis/discovery_runs/` altına kaydedilir.

## Ne Zaman Kullanılır
- Yeni indikatör kombinasyonu aramak istediğinde
- Önceki GA run'ını devam ettirmek istediğinde (`--resume`)
- `indicator_analyzer.py` çıktısına göre ML-guided arama yapmak istediğinde

## Adımlar

### 1. Ön Kontrol
- Veri dosyası mevcut mu?
  ```powershell
  Test-Path "data/historical/SOLUSDT_15m.csv"
  ```
- Mevcut en iyi checkpoint var mı?
  ```powershell
  Test-Path "analysis/discovery_runs/checkpoints/latest.json"
  ```
- İndikatör analizi güncel mi?
  ```powershell
  Test-Path "analysis/indicator_analysis.json"
  ```

### 2. GA Parametrelerini Belirle
Kullanıcıdan veya default'tan:
- `--symbol` (SOL veya BTC)
- `--population` (önerilen: 40-80)
- `--generations` (önerilen: 20-40)
- `--resume` (eski run'dan devam et, checkpoint'ten)

### 3. GA'yı Başlat
```powershell
# Normal run
python ml/indicator_discoverer.py --symbol SOL --population 50 --generations 30

# Checkpoint'ten devam
python ml/indicator_discoverer.py --symbol SOL --resume

# ML-guided (indicator_analysis.json kullanır)
python ml/indicator_discoverer.py --symbol SOL --population 50 --generations 30 --ml-guided
```

### 4. Çalışma Sırasında İzle
- Her generation sonunda `analysis/discovery_runs/checkpoints/latest.json` güncellenir
- Progress log: `analysis/discovery_runs/progress/{run_id}.jsonl`
- GA gate kriterleri: Sharpe ≥ 1.2, MaxDD ≤ 12%, PF ≥ 1.25, trades ≥ 80

### 5. Sonuç Değerlendirme
GA bittiğinde:
- `analysis/discovery_runs/results/{run_id}_*.json` — governance artifact
- `analysis/strategy_candidate.json` — gate'i geçen aday
- `analysis/strategy_active.json` — deploy edilmiş aktif strateji

```python
from ml.discovery_store import DiscoveryStore
store = DiscoveryStore()
print(store.summary())  # son 7 gün trend, per-regime stats
```

### 6. Stratejiyi Aktifleştir
Gate'i geçen aday varsa:
```powershell
Copy-Item "analysis/strategy_candidate.json" "analysis/strategy_active.json"
```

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
- Sonuçları hemen kaydet — crash'e karşı her generation checkpoint var
- Overfitting riski: çok fazla generation çalıştırma, OOS'te doğrula
