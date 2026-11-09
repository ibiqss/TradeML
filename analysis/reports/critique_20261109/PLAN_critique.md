# Plan — dış değerlendirmenin 7 önerisi, CROWD-F1 üzerinde (2026-11-09, sonuçlardan önce yazıldı)

Taban: CROWD-F1. Dönem 2022-03 → 2026-10-14, BTC/ETH/SOL, REAL_USDT_BNB, limit emir modeli. Her varyant tek değişiklik; eşik 0.75, SMA200 boyutu, 00:00 karar, 24 s aynı.

Varyantlar (7, tek aile):
- LOG: z, oranın logaritmasından (90 gün, en az 30), 24 s ortalaması.
- REL: z24 eksi üç coinin ortalaması; önceki 365 günde (en az 120) z24 ile aynı dağılıma ölçeklenir, ısınmada ham z24.
- REL_NEUTRAL: REL ağırlıkları eksi günlük üç coin ortalaması (toplam ağırlık 0).
- HYST: |z24| > 0.75 ile gir; aynı yönde |z24| > 0.30 sürdükçe kal.
- INVVOL: F1 ağırlığı × (1/σ_i) / ortalama_j(1/σ_j); σ = 30 günlük (en az 20) günlük kapanış getirisi std'si.
- TOP: büyük hesap pozisyon oranının (toptrader_z) 24 s ortalaması; F1 günleri z24 ile "aynı yön" / "ayrışma". Yalnız seçim döneminde kontra getirisi yüksek olan grupta işlem.
- SPEED4: dz24 ile yığılan / çözülen; kalabalık long ve short için ayrı ayrı, yalnız seçim döneminde yüksek olan grupta işlem.

Olgu tabloları (kural değil): TOP iki grup, SPEED dört grup, kontra yönde sonraki 24 s bps ve gün kümeli t. F1 kırılımı: long / short taraf, coin, fiyat / funding / maliyet, BTC betası, gidiş-dönüş 20 ve 40 bps taker senaryosu.

Karar kuralı (sabit; en üst sonuç PAPER-İZLEME, veri görülmüş): tüm dönemde F1'e karşı eşli durağan blok bootstrap P(kazanç ≤ 0) ≤ 0.10, yedi varyant içinde Benjamini–Hochberg q = 0.20, Sharpe kazancı half1, half2 ve testte ≥ 0. Geçen, F1'in yerine geçmez; ayrı paper bacağı adayı olur.
