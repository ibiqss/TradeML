# Tam Deribit opsiyon verisiyle bağımsız edge ve CROWD katmanı — sonuç (2026-10-16)

Plan: `PLAN_options_edge.md` (commit ed101bbd). JSON: `options_edge/options_edge.json`, post-hoc `options_edge/options_fear_posthoc.json`.
Özellikler `tools/deribit_daily_features.py` (27.7 M işlem, delta kapsamı %99.8). BTC + ETH perp eşit ağırlık, taker.

## Bağımsız hipotezler (ön kayıtlı yön) — 0 / 14 kabul
| hipotez | ufuk | seçim Sharpe (yarı 1 / yarı 2) | son 11 ay | şans p | Holm | CROWD korelasyonu |
|---|---|---|---|---|---|---|
| H1 opsiyon akışı (devam) | 1g / 3g | 0.00 / −0.10 | 0.00 / −0.26 | 0.21 / 0.33 | 1 | 0.41–0.45 |
| H2 blok akışı (devam) | 1g | 0.52 (1.18 / −0.31) | −1.94 | 0.042 | 0.59 | 0.24 |
| H3 büyük işlem akışı | 1g / 3g | −0.28 / −0.22 | 0.58 / 0.38 | 0.37 / 0.45 | 1 | 0.25 |
| H4 skew (karşıt) | 1g / 3g | −0.94 / −0.65 | −1.64 / −1.19 | 0.92 / 0.86 | 1 | −0.20 |
| H5 put talebi (karşıt) | 1g / 3g | −1.19 / −0.98 | −0.79 / 1.18 | 0.81 / 0.90 | 1 | −0.25 |
| H6 put/call (karşıt) | 1g / 3g | −1.12 / −0.09 | −1.39 / −1.29 | 0.84 / 0.33 | 1 | −0.30 |
| H7 VRP (prim yüksek → long) | 1g / 3g | 0.29 / 0.29 (−0.55 / 1.26) | −0.80 / −0.20 | 0.15 / 0.17 | 1 | −0.08 |

## CROWD katmanı (3A) — 0 / 5 kabul (M: seçim 1.56, son 11 ay 1.55)
FLOW 1.21 / 1.30, BLOCK 1.19 / 1.17, BIG 1.43 / 1.67, PUTDEM 1.38 / 1.40, SKEW 1.30 / 1.21 — hepsi seçimde M'nin altında.

## Post-hoc: "bilgili korku" (yüksek korku → short)
Karşıt yön tutarlı negatif çıktığı için ters yön sonradan ölçüldü: SKEW 1g seçim 0.49 (yarılar 0.15 / 0.82), son 11 ay 1.14, p 0.048;
PUTDEM −0.16; PCR −0.05; üçünün ortalaması FEAR 3g 0.48 (p 0.048), son 11 ay −0.16. Ters yön ayna değil (her iki yön de maliyet
ödüyor); ikisi de zayıf. Katman olarak ters yön: SKEW 1.57 / 1.60 (M + 0.01 / + 0.05, gürültü), diğerleri M'nin altında.
(Not: post-hoc 70/30 karışım satırlarındaki DD alanı ölçek hatası yüzünden anlamsız; Sharpe'lar geçerli.)

## Hüküm
REJECTED: tam opsiyon akışı (net delta talebi, blok, büyük işlem, skew, put talebi, put/call, VRP) günlük ufukta ne bağımsız edge ne de
CROWD katmanı veriyor. Eski örneklenmiş veriyle varılan "opsiyon akışında bilgi yok" sonucu tam veriyle teyit edildi.
