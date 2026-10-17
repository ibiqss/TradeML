# Net Fed likiditesi, Bitfinex balina pozisyonları, Kore primi — ön kayıt (2026-10-17, veri inerken, sonuçlardan önce)

Veri `data/snapshots/newdata3_20261017` (`tools/fetch_new_data3.py`). Araç `tools/newdata3_edge.py`. Kitap ve dönemler önceki bağımsız edge
testleriyle aynı: BTC/ETH/SOL perp eşit 1/3, 00:00 UTC karar, taker 10 bps/taraf + gerçek funding, ufuk 1g / 3g kademeli; seçim 2022-03 → 2025-10
(yarılar 2022-03 → 2023-12 / 2024-01 → 2025-10), test 2025-11 → 2026-10-14. z = 90 günlük kayan (min 60) günlük seride. Bilinme: FRED
gecikmeleri manifestte (WALCL/WTREGEN D+2, RRP D+1, KRW/USD D+7), Bitfinex saat sınırında, Upbit mum kapanışında.

Özellikler:
- NL = WALCL − WTREGEN − RRPONTSYD×1000 (milyon $), as-of günlük; ΔNL_L = L haftalık değişim (L ∈ {4, 13}).
- BF_SHARE = Bitfinex long / (long + short) pozisyon büyüklüğü (coin bazında); BF_D7 = BF_SHARE'in 7 günlük değişimi.
- KP = Upbit KRW kapanışı / (KRW/USD × Binance perp kapanışı) − 1, 00:00'da (coin bazında).

## Bağımsız kurallar (yön önceden sabit) — 10 test
- LIQ_L4, LIQ_L13: işaret(ΔNL_L) → long (+) / short (−), her gün (likidite genişlerken long). × 2 ufuk.
- BF_FOLLOW: z(BF_D7) > 1 → long, < −1 → short (balinalar pozisyon ekliyor → izle). × 2 ufuk.
- BF_SMART_DUMB: z(BF_SHARE) > 1 ve Binance perakende z24 < −0.5 → long; z(BF_SHARE) < −1 ve z24 > +0.5 → short. × 2 ufuk.
- KP_CONTRA: z(KP) > 1 → short (Kore coşkusu), < −1 → long. × 2 ufuk.
Kabul (hepsi): seçim Sharpe ≥ 0.7; iki yarı pozitif; test Sharpe > 0; dairesel kaydırma (özellik 500 kez ≥ 90 gün) p ≤ 0.05 ve Holm (10) ≤ 0.10;
CROWD P3 ile seçim korelasyonu < 0.3; aynı riskte %30 eklenince birleşik seçim Sharpe > CROWD.

## CROWD katmanları (M = P3 limit emirli, aynı riske ölçeklenir) — 4 test
- LIQ_REG_L4, LIQ_REG_L13: ΔNL_L > 0 → CROWD long'ları ×1.5 / short'ları ×0.5; < 0 → tersi.
- BF_ALIGN: a = z(BF_D7) × CROWD yönü; yüzdelik (365, min 120) → 0.5 / 1 / 1.5 (balinalar bizim yönümüzde ekliyor → büyüt).
- KP_ALIGN: a = −z(KP) × CROWD yönü; yüzdelik → 0.5 / 1 / 1.5 (Kore coşkusu yüksekken short'u büyüt).
Kabul: seçim Sharpe ≥ M + 0.05, son 11 ay ≥ M + 0.05, seçimin iki yarısında M'nin o yarıdaki değerinden düşük değil.
