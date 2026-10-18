# CROWD + yalnız-long trend (boğa piyasası) — sonuç (2026-10-18)

Plan: `PLAN_crowd_trend_long.md` (commit 20deaa6e). JSON: `trend_long/crowd_trend_long.json`. Eşit risk, M'nin riskine ölçekli.

| portföy | seçim (yarılar) | son 11 ay | son 3 ay | DD | yükseliş ayı ort. | düşüş ayı ort. | kabul |
|---|---|---|---|---|---|---|---|
| CROWD | 1.56 (2.14 / 0.80) | 1.55 (+%59) | +%5.7 | −22.8 | +%4.6 | +%4.1 | — |
| CROWD + TREND_LONG | 1.74 (2.13 / 1.26) | 1.35 (+%45) | +%18.3 | −23.1 | +%8.2 | +%0.7 | hayır (ilk yarı 2.13 < 2.14, 11 ay < M) |
| CROWD + TREND_LONG_BIN | 1.70 (2.03 / 1.30) | 1.37 (+%51) | +%22.5 | −24.1 | +%8.5 | +%0.2 | hayır |
| **CROWD + K2C4 + TREND_LONG** | **2.16 (2.60 / 1.60)** | **1.78 (+%62)** | **+%16.2** | **−19.6** | **+%7.1** | **+%4.5** | **EVET** |

Korelasyon (seçim / son 11 ay): CROWD–TREND_LONG 0.37 / 0.33; K2C4–TREND_LONG 0.02 / 0.01; CROWD–K2C4 0.09 / 0.29.
Son 12 ay aylık (%, piyasa / CROWD / üçlü): 2025-11 −21.2 / 12.8 / 15.3 · 2026-02 −26.9 / 4.1 / 3.9 · 2026-06 −15.9 / 17.3 / 12.4 · 2026-07 8.3 / −5.1 / −5.8 ·
2026-08 27.6 / 10.3 / 22.1 · 2026-09 11.9 / 0.7 / 2.0.
Etkin çarpanlar (normal boyuta göre): CROWD ×0.50, K2C4 ×1.31 (işlem başı sermayenin ~%33'ü), TREND_LONG ×1.74 (ortalama brüt ~%19, güçlü trendde en çok ~%87).
Uyarı: motivasyon son 3 aydan geldi; K2C4 seçim döneminin ilk yarısında örneklem içi. Trend kuralı literatür sabiti (optimize edilmedi). Forward / paper adayı.
