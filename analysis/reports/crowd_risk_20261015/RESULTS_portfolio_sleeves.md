# CROWD + trend + K2/C4 + C3 eşit riskli portföyler — sonuç (2026-10-18)

Plan: `PLAN_portfolio_sleeves.md` (commit 2a37a1b9). JSON: `portfolio_sleeves/portfolio_sleeves.json`.

## Bacaklar (tek başına, Sharpe)
| bacak | seçim | son 11 ay | DD | 2022 / 23 / 24 / 25 / 26 |
|---|---|---|---|---|
| CROWD | 1.56 | 1.55 | −22.8 | 1.63 / 2.85 / 1.24 / 0.60 / 1.47 |
| TREND (TSMOM, %20 vol) | 0.67 | 1.48 | −16.0 | 0.49 / 1.66 / 0.53 / 0.13 / 1.37 |
| K2C4 (tek üretici + yürütme, K2 168 s / C4 72 s) | 1.42 | 1.75 | −12.1 | 2.21 / 1.46 / 0.92 / 1.48 / 1.64 |
| C3 (spot–perp akış, 1 g) | 0.71 | 1.66 | −3.0 | 1.05 / −0.57 / 1.23 / 0.52 / 1.83 |
Korelasyon (seçim / son 11 ay): CROWD–TREND 0.46 / 0.85; CROWD–K2C4 0.09 / 0.29; CROWD–C3 −0.01 / −0.11; TREND–K2C4 0.40 / 0.31.

## Portföyler (eşit risk, M'nin riskine ölçekli)
| portföy | seçim (yarılar) | son 11 ay | DD | 2022 / 23 / 24 / 25 / 26 | kabul |
|---|---|---|---|---|---|
| **CROWD + K2C4** | **2.01 (2.52 / 1.34)** | **1.99** | −23.2 | 2.48 / 3.18 / 1.48 / 1.50 / 1.90 | **EVET** |
| CROWD + TREND | 1.31 | 1.58 | −26.3 | | hayır |
| CROWD + C3 | 1.61 | 2.30 | −20.7 | | hayır (+0.05) |
| CROWD + TREND + K2C4 | 1.65 | 1.86 | −21.4 | | hayır |
| CROWD + TREND + K2C4 + C3 | 1.74 | 2.30 | −21.6 | | hayır |

## Gerçekçilik kontrolü (CROWD + K2C4)
Eşit risk ağırlığı (CROWD %28, K2C4 %72 risk payı) → CROWD normal boyutunun ×0.68'i; K2C4 işlem başı sermayenin %44'ü (F = 0.25 × 1.77), en çok 3 eşzamanlı
pozisyon (~%132 brüt). K2C4: yılda ~24 işlem, %47'si yapısal stopla kapanıyor, işlem başı net +290 bps (2022 +608, 2023 +224, 2024 +87, 2025 +206, 2026 +271),
en kötü işlem −759 bps.

## Uyarılar
- K2/C4 kuralları 2022-03 → 2024-07 eğitim verisinde seçildi; bu portföyün seçim döneminin ilk yarısı K2C4 için örneklem içi. 2024-07 sonrası K2C4'ün kendi test
  dönemiydi (2026-10-12'de bir kez bakıldı); 2025 ve 2026'da işlem başı +206 / +271 bps ile devam ediyor.
- Trend bacağı CROWD ile son 11 ayda 0.85 korelasyonlu (CROWD'un trend yüzü) → çeşitlendirme vermiyor.
- C3 eşit riskte %91 ağırlık alıyor (çok seyrek ve düşük oynaklık) → olay günlerinde aşırı pozisyon; gerçekçi değil.
Hüküm: CROWD + K2C4 ön kayıtlı kuralı geçti — en güçlü portföy adayı; forward / paper izleme önerilir.
