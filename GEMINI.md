# TradeBOTU — Proje Kuralları

## .agent/workflow okumadan iş yapma

## Proje Bağlamı
Bu proje bir kripto/trading bot ve ML tabanlı analiz sistemidir. Ana pipeline:
1. **GA Keşfi**: `ml/indicator_discoverer.py` → `IndicatorDiscoverer` GA ile en iyi `IndicatorCombo` bulur
2. **Backtest**: `analysis/optimized_backtest.py` → `OptimizedBacktest` → `_external_signals` üzerinden sinyal alır
3. **Sinyal Üretimi**: `ml/indicator_discoverer.py` → `compute_combo_signals(df, combo)` 
4. **Strateji Kayıt**: `analysis/strategy_active.json` → live bot tarafından okunur
5. **Live Bot**: `live_trading/live_botv2.py` → Oracle Cloud'da çalışır
6. **ML Analizi**: `ml/indicator_analyzer.py` → hangi indikatörlerin daha iyi olduğunu analiz eder

## Kritik Dosya Yolları
- Historik veri: `data/historical/{SYMBOL}USDT_15m.csv`
- Aktif strateji: `analysis/strategy_active.json`
- GA checkpoint: `analysis/discovery_runs/checkpoints/latest.json`
- GA sonuçları: `analysis/discovery_runs/results/`
- İndikatör analizi: `analysis/indicator_analysis.json`
- Live config: `live_trading/core/config.py` → `BotConfig`

## Veri İşleme Kuralları
- DataFrame işlemlerinde **asla in-place mutation yapma** — her zaman `.copy()` veya yeni DataFrame döndür
- Büyük veri setlerinde **chunked processing** kullan, tüm veriyi belleğe yükleme
- Tarih/saat verilerinde **her zaman timezone-aware** datetime kullan
- NaN/None değerlerini **açıkça handle et** — `dropna()` veya `fillna()` ile
- Index'leri **daima reset et** (`reset_index()`) merge/concat sonrasında

## Finansal Veri Güvenliği
- API anahtarlarını **asla** kaynak kodda tutma — `.env` dosyası veya environment variables kullan
- `.env` dosyası **daima** `.gitignore`'da olmalı
- API rate limit'lerine uy — retry logic ve exponential backoff kullan
- Finansal hesaplamalarda **Decimal** tipi kullan, float precision hatalarından kaçın

## Backtesting Best Practices
- **Lookahead bias** oluşturmamaya dikkat et — gelecek veriye erişme
- Slippage ve komisyon maliyetlerini **daima hesaba kat**
- Sonuçları **out-of-sample** dönemlerde doğrula
- Backtest warmup: `start_idx = min(200, n_bars//3)` — EMA200 converge için
- Parametre optimizasyonunda **overfitting**'e dikkat et

## GA & ML Pipeline Kuralları
- GA sonuçlarını `analysis/discovery_runs/results/` altına kaydet (kök dizine değil)
- Her generation checkpoint: `discovery_runs/checkpoints/{run_id}.json` + `latest.json`
- `_external_signals` yolu kullan — `_strategy_rules` / `rule_signal.py` kaldırıldı
- `IndicatorDiscoverer` gate kriterleri: Sharpe ≥ 1.2, MaxDD ≤ 12%, PF ≥ 1.25

## Test Kuralları
- Backtest sonuçlarını **bilinen veri setleriyle** karşılaştır
- Edge case'leri test et: boş veri, tek satır, NaN dolu sütunlar
- Mock kullanarak API çağrılarını test et — gerçek API'ye bağımlı olma
- Oluşturulan test scriptlerini işleri bitince sil