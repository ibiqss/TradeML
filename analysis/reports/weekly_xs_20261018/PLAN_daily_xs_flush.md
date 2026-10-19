# Günlük kesitsel "temizlenmiş long / şişkin short" sepeti (likidasyonsuz) — ön kayıt (2026-10-19, sonuçlardan önce)

Dış eleştiri madde 3: 20 coinde en çok temizlenmiş olanları LONG, kalabalığı hâlâ long ve OI'si şişkin olanları SHORT (dolar-nötr). Likidasyon verisi
altcoinler için indirilmedi (kullanıcı durdurdu) → burada OI temizliği + fiyat düşüşü + kalabalık konumu ile vekil. Önceden görülmüş ilgili sonuçlar:
haftalık OI birikimi tek başına −0.13, haftalık funding carry 0.24 (`RESULTS_weekly_xs.md`), kesitsel göreli kalabalık 2024 ortasından sonra ters döndü.
Araç `tools/daily_xs_flush.py`. Evren: BTC, ETH, SOL + ciddi 20 altcoin (≥ 60 gün geçmiş). Her gün 00:00 UTC karar, 24 s tutma, ertesi 00:00 yeniden dengeleme.
Ölçüler (karar anında bilinen): OI = kontrat adedi (sıfırlar eksik), kalabalık = global hesap L/S oranı.
- oi_clean = −log(OI_t / OI_{t−72h}); price_drop = −(kapanış_t / kapanış_{t−72h} − 1); crowd_light = −z(log L/S oranı; coin'in kendi 90 günü, en az 30).
- XS1 skor = üç ölçünün o günkü kesitsel yüzdelik sıralarının ortalaması. XS2 = yalnız oi_clean ve crowd_light.
- Üst üçte bir LONG (0.5 / n), alt üçte bir SHORT (−0.5 / n).
Maliyet: değişen ağırlık × 7 bps (taker 5 + altcoin spread payı); funding gerçek.
Dönemler: seçim 2022-03 → 2025-10 (yarılar 2024-01), son 11 ay 2025-11 → 2026-10-14.
Kabul: seçim Sharpe ≥ 0.7, iki yarı > 0, son 11 ay > 0, permütasyon (skorlar günlük karıştırılır, 500) p ≤ 0.05, Holm 2 test ≤ 0.10.
Ek (karar dışı, rapor): CROWD-F1 ile günlük korelasyon; CROWD-F1 + K2C4 + TREND_LONG üçlüsüne eşit riskli eklenince seçim / son 11 ay Sharpe.
