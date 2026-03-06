# TradeBOTU — Project Architecture Snapshot (v1)

## Katmanlar

### 1) `ml/` (Research Engine)
- Amaç: sinyal tarama, combo üretimi, param optimizasyonu, walk-forward validasyon
- Çıktı: run artifact + strategy candidate JSON
- Kural: canlı order execution modüllerine direkt bağımlılık olmamalı

### 2) `analysis/` (Offline Evaluation)
- Amaç: backtest analizi, skorlama, run raporları
- Çıktı: raporlar/karşılaştırma sonuçları
- Kural: canlı trade aksiyonunu tetiklememeli

### 3) `live_trading/` (Production Runtime)
- Amaç: canlı sinyal->order->risk yönetimi
- Kural: araştırma scriptlerinden bağımsız, stabil API ile çalışmalı

### 4) `strategies/` (Strategy Registry)
- `candidates/`: pipeline adayları
- `approved/`: onaylı sürümler
- `active/active.json`: canlıda kullanılan tek strateji işaretçisi

### 5) `data/`
- historical dataset
- tek kaynak doğruluğu + veri aralığı manifest’e yazılmalı

### 6) `deploy/`, `dashboard_web/`, `config/`
- operasyonel katmanlar

---

## Kritik Sorunlar (Bugünkü Durum)
1. Artifact standardı tam zorunlu değil
2. Promotion/rollback script tabanlı değil
3. `ml` ile `analysis` arasında sorumluluk sınırı zamanla bulanmış
4. Run dosyaları var ama karşılaştırılabilir metadata zorunlu değil

---

## Mimari Kurallar (V1)
1. Her pipeline run şu dosyaları üretmeli:
   - `manifest.json`
   - `metrics.json`
   - `gate_report.json`
   - `pipeline_summary.json`
2. Active strateji sadece `strategies/active/active.json` üzerinden okunmalı
3. Strategy promotion manuel kopya ile değil script ile yapılmalı
4. Her promote/rollback olayı audit log’a yazılmalı
