# Spot balina akışı ve C3 (spot–perp ayrışması) günlük — ön kayıt (2026-10-16, sonuçlardan önce)

Veri: Binance aggTrades 1h agregaları, spot (`refresh_20261016/microstructure_spot`) ve futures (`microstructure`), BTC/ETH/SOL,
2022-01 → 2026-10. Araç `tools/spot_whales_c3.py`. Saat kapanışı bilinir; günlük özellik 00:00 UTC'de son N saatten (N ∈ {24, 72}).
2022–23 BTC spot sıfır komisyon dönemi hacmi şişirdiği için yalnız oranlar ve 90 günlük z kullanılır (z = 90 günlük kayan, min 60).
Kitap: BTC/ETH/SOL perp eşit 1/3, taker 10 bps/taraf + gerçek funding, ufuk H ∈ {1 gün, 3 gün kademeli}. Seçim 2022-03 → 2025-10
(yarılar 2022-03 → 2023-12 / 2024-01 → 2025-10), test 2025-11 → 2026-10-14. Eksik gün (spot partisyonu yok) → sinyal 0.

Özellikler:
- W10, W50 = spot büyük işlem (≥ 10k $, ≥ 50k $) net alış quote'u / spot toplam quote hacmi, N saat; z.
- SC = spot tüm taker net quote / spot quote hacmi, N saat; z. PC = perp taker net quote / perp quote hacmi, N saat; z.

## Bağımsız kurallar (yön önceden sabit)
- WH (W10 ve W50): |z| > 1 → balina yönünde (devam). 2 eşik × 2 N × 2 H = 8 test.
- C3D: d = işaret(spot akışı z); spot z·d ≥ 1 ve perp z·d ≤ −1 → d yönünde (spot öncü, perp agresörleri sıkışır).
  Spot akışı ∈ {SC (eski C3 tanımı), W10}; 2 × 2 N × 2 H = 8 test.
16 test. Kabul (hepsi): seçim Sharpe ≥ 0.7; iki yarı pozitif; test Sharpe > 0; dairesel kaydırma (özellik 500 kez ≥ 90 gün) p ≤ 0.05 ve
Holm (16) ≤ 0.10; CROWD P3 ile seçim korelasyonu < 0.3; aynı riskte %30 eklenince birleşik seçim Sharpe > CROWD.

## Ek (2026-10-16, veri inmeden ve sonuç görülmeden): doğrulayıcılı kurallar
Kullanıcı: ham tek sinyalle işleme girilmez. Balina sinyali W10 (N = 24) üzerine tek ayarlı, önceden sabit doğrulayıcılar:
- K1 EMİLİM: |W10 z| > 1 ve aynı 24 saatteki fiyat getirisinin z'si |z| < 0.5 → balina yönünde (akış var, fiyat henüz gitmemiş).
- K2 AKILLI–PERAKENDE: W10 z > 1 ve Binance perakende kalabalığı z24 < −0.5 → long; W10 z < −1 ve z24 > +0.5 → short.
- K3 TREND: |W10 z| > 1 ve balina yönü 200 günlük SMA rejimiyle aynı → balina yönünde.
- K4 C3D + EMİLİM: C3D (W10, N = 24) koşulu ve fiyat |z| < 0.5.
4 × 2 ufuk = 8 test daha; Holm toplam 24 test üzerinden. Kabul kuralı aynı.

## CROWD katmanı
a = z(W10, N = 24) × CROWD işlem yönü; a yüksek (balinalar bizim yönümüzde) → büyüt, 0.5 / 1 / 1.5 (365 günlük yüzdelik). Kabul: seçim Sharpe ≥
M + 0.05 ve son 11 ay ≥ M + 0.05 (M 1.56 / 1.55).
