# Rejim-önce çalışması (2026-10-12) — keşif, kanıt değil

Araç: `tools/regime_matrix_study.py` (tasarım koşudan önce docstring'de sabitlendi). Veri: refresh_20261011 perp/spot 1h → günlük kapanış, gerçek funding; stablecoin arzı newdata_20261012.
Rejim: TSMOM 7/14/28/56 skoru (UP/FLAT/DOWN) × 14g oynaklık / 180g medyan (HIGH > 1.25x). Arketipler %15 vol hedefli, 10 bps/taraf, funding dahil.

## Rejim × arketip (coin-gün başı ortalama net bps, 2022-03 → 2026-10; in-sample, betimleyici)
| rejim | gün | TREND | TREND_LONG | MEAN_REV | BREAKOUT | CARRY | al-tut |
|---|---:|---:|---:|---:|---:|---:|---:|
| UP/HIGHVOL | 559 | 6.5 | 6.0 | -1.4 | 6.6 | 3.5 | 41.4 |
| UP/NORMALVOL | 1521 | 6.1 | 5.0 | -6.2 | 4.3 | 1.9 | 22.2 |
| FLAT/HIGHVOL | 107 | -1.2 | -0.3 | 2.2 | -2.8 | 1.2 | 14.0 |
| FLAT/NORMALVOL | 820 | -1.3 | -0.4 | -2.0 | -4.4 | 0.9 | -6.9 |
| DOWN/HIGHVOL | 492 | 2.2 | 0.0 | 4.4 | 0.4 | -1.0 | -12.4 |
| DOWN/NORMALVOL | 1556 | 0.2 | -0.1 | -2.5 | -0.6 | 0.2 | -2.3 |

Not: FLAT hücrelerinde Sharpe (JSON'da −15/−19) artefakt — pozisyon çoğu gün sıfır, kalan sadece geçiş maliyeti; bps'e bakın.

## Walk-forward (2023-01 → 2026-10, 3 coin eşit)
| strateji | yıllık % | Sharpe | maks DD % |
|---|---:|---:|---:|
| REGIME_SELECTOR (önceden sabit, Sharpe ile seçim) | 4.7 | 0.99 | -5.5 |
| REGIME_SELECTOR_MEAN (post-hoc, ortalama ile seçim) | 4.9 | 0.54 | -12.8 |
| TREND_LONG | 9.8 | 1.32 | -7.1 |
| TREND (L/S) | 10.2 | 0.83 | -14.8 |
| CARRY (spot long + perp short) | 4.7 | 6.2 | -2.3 |
| BREAKOUT | 5.2 | 0.45 | -15.5 |
| MEAN_REV | -9.7 | -1.34 | -31.3 |
| Al-tut 1x | 63.9 | 1.08 | -64.3 |

## Sonuç
1. Para UP rejiminde. DOWN/FLAT'te hasat edilebilir günlük edge yok; tek istisna DOWN/HIGHVOL'de mean reversion (+4.4 bps/gün, 492 coin-gün, küçük örnek, 2022 forced-selling testinde tekrarlamamıştı).
2. Rejime göre arketip değiştirmek out-of-sample TREND_LONG'u geçmedi (iki varyant da). TREND_LONG zaten bir rejim stratejisi: DOWN'da düz duruyor.
3. Carry gerçek (yıllık vol %0.6) ama getirisi çöktü: 2024 ~%12 → 2025 BTC 4.4 / ETH 3.2 / SOL −6.3 → 2026 ~0. SOL 2022-11-09'da FTX çöküşünde spot perp'in %20 üstüne çıktı (gerçek olay).
4. Likidite rejimi bilgi taşıyor: EXPANDING'de al-tut Sharpe 1.38, CONTRACTING'de −0.23 (in-sample). Bir sonraki test önceden kaydedilip yapılmalı: TREND_LONG + likidite kapısı.
