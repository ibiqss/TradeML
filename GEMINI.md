# TradeBOTU — Proje Kuralları

## .agent/workflow okumadan iş yapma

## Proje Bağlamı
Bu proje bir kripto/trading bot ve ML tabanlı analiz sistemidir. Python, pandas, numpy ve finansal veri API'leri kullanılmaktadır.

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
- **Survivorship bias**'a dikkat — delisted/kaldırılmış varlıkları dahil et
- Slippage ve komisyon maliyetlerini **daima hesaba kat**
- Sonuçları **out-of-sample** dönemlerde doğrula
- Parametre optimizasyonunda **overfitting**'e dikkat et — cross-validation kullan

## Optimizasyon & Performans
- Genetik algoritma parametrelerini `optimization_results.json`'a **hemen kaydet** (yeni best bulununca)
- İndikatörleri **önceden hesapla** (pre-compute), her evaluation'da tekrar hesaplama
- NumPy vektörel işlemleri tercih et — Python loop'larından kaçın
- Büyük backtest'lerde profiling yap — darboğazları tespit et

## Test Kuralları
- Backtest sonuçlarını **bilinen veri setleriyle** karşılaştır
- Edge case'leri test et: boş veri, tek satır, NaN dolu sütunlar
- Mock kullanarak API çağrılarını test et — gerçek API'ye bağımlı olma
-Oluşturulan test scriptlerini işleri bitince sil