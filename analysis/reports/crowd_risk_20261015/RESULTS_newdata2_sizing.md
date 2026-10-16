# Yeni veri (newdata2) CROWD boyutlandırması — sonuç (2026-10-16)

Plan: `PLAN_newdata2_sizing.md` (commit ca08fd14). JSON: `newdata2_sizing/crowd_newdata2.json`, `newdata2_sizing/crowd_newdata2_check.json`.
M = limit emirli P3: Sharpe tüm 1.56, seçim 1.56, son 11 ay 1.55. COIN-M kalabalık oranı test dışı (arşiv 2026-06-30'dan beri).

| varyant | yön (seçimde seçildi) | tüm | seçim | son 11 ay | kabul |
|---|---|---|---|---|---|
| OC_FEES (BTC işlem ücreti) | yüksek → büyüt | 1.76 | 1.79 | 1.66 | EVET |
| CM_TAKER | yüksek → küçült | 1.73 | 1.79 | 1.52 | hayır |
| CFTC_LEV hizalı | yüksek → küçült | 1.69 | 1.82 | 1.09 | hayır |
| CM_OI hizalı | yüksek → büyüt | 1.62 | 1.64 | 1.57 | hayır |
| CFTC_AM | yüksek → büyüt | 1.56 | 1.53 | 1.71 | hayır |
| HL_FUND / HL_SPREAD (ham, hizalı) | — | 1.53–1.58 | 1.54–1.59 | 1.33–1.61 | hayır |
| OC_TX, OC_ADDR, CFTC_LEV ham, CFTC_AM hizalı, CM_OI ham, CM_TAKER hizalı | — | 1.41–1.64 | 1.45–1.71 | 1.09–1.58 | hayır |

15 varyanttan 1'i kabul (şansla ≥ 1 kabul olasılığı küçük değil).

## Sonradan (post-hoc) kontroller — OC_FEES
- Yıllık Sharpe M → OC_FEES: 2022 1.63 → 1.96, 2023 2.85 → 2.75, 2024 1.24 → 1.04, 2025 0.60 → 1.31, 2026 1.47 → 1.81 (3 yıl iyi, 2 yıl biraz kötü).
- Dairesel kaydırma şans testi (300): tüm dönem p 0.017, seçim p 0.03, son 11 ay p 0.16, ikisi birden p 0.007 (15 deneme için kaba Bonferroni ≈ 0.1).
- Eşik/çarpan platosu (9 ayar): tüm dönem Sharpe 1.67–1.79, hepsi M'nin üstünde.
- Korelasyon: hacim yüzdeliğiyle 0.25–0.32, BTC gerçekleşen oynaklıkla 0.02 — oynaklık vekili değil, hacimle kısmen örtüşüyor.

Yorum: umut verici ama kanıtlanmış değil (2023–24'te katkı yok, mekanizma belirsiz: ücretler zincir üstü yoğunluk / perakende ilgisi). Paper bacağı olarak
izlenmeye aday; canlı kurala eklenmez.
