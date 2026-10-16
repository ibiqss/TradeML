# Makro (FRED), Wikipedia ilgisi ve faiz rejimi — sonuç (2026-10-16)

Planlar: `PLAN_macro_attention_edge.md` (commit aa520142), `PLAN_rates_regime.md` (commit 938367d5). JSON: `macro_attention/`, `rates_regime/`.

## Bağımsız edge (BTC/ETH/SOL, taker) — 0 / 16 kabul
| kural | ufuk 1g / 3g seçim Sharpe | son 11 ay | not |
|---|---|---|---|
| M1 Nasdaq devamı | −1.09 / −0.53 | −0.35 / −0.75 | her yıl negatif |
| M2 VIX şoku → risk-off | −1.12 / −0.70 | −0.77 / −0.24 | her yıl negatif (2025 3g hariç) |
| M3 HY spread (2023-10'dan) | 0.26 / 0.32 | 0.00 / 0.58 | p 0.21 |
| M4 reel faiz 20g | 0.40 / 0.25 (yarılar 0.98 / −0.17) | 0.18 / 1.01 | 2022–23 iyi, 2024 kötü |
| M5 dolar 20g | −0.52 / −0.57 | −0.40 / 0.06 | |
| M6 hisse–kripto açığı | −0.03 / −0.09 | −0.52 / −0.88 | |
| A1 Wikipedia ilgisi (karşıt) | −0.23 / −0.19 | 1.47 / 1.66 | yalnız 2026 iyi |
| A2 FOMO | −0.83 / −0.60 | −1.24 / −0.72 | |
Post-hoc ters yön (kabul için kullanılmadı): Nasdaq dönüşü 1g 0.27 (p 0.11), VIX'te korkuyu al 1g 0.49 (yarılar 1.05 / −0.08, p 0.07) — zayıf.

## Faiz rejimi CROWD boyutu (gevşemede long'lar ×1.5 / short'lar ×0.5, sıkılaşmada tersi; M ile aynı risk) — 0 / 4 kabul
M: seçim 1.56 (yarılar 2.14 / 0.80), son 11 ay 1.55.
| seri, pencere | seçim (yarılar) | son 11 ay | şans p | yıllık 2022 / 23 / 24 / 25 / 26 |
|---|---|---|---|---|
| 10Y faiz, 60g | 1.56 (2.03 / 0.93) | 1.61 | 0.09 | 1.67 / 2.78 / 1.22 / 0.73 / 1.63 |
| 10Y faiz, 120g | 1.35 (1.54 / 1.12) | 1.53 | 0.33 | |
| 10Y reel faiz, 60g | 1.60 (2.03 / 1.03) | 1.55 | 0.06 | 1.71 / 2.68 / 1.28 / 0.91 / 1.53 |
| 10Y reel faiz, 120g | 1.34 (1.55 / 1.10) | 1.62 | 0.34 | |
Faiz yönü kriptoyu etkiliyor gibi ama CROWD'a eklenen katkı küçük (+0.00 … +0.06 Sharpe) ve tutarsız (ilk yarıda kötü, ikincide iyi).

## Hüküm
REJECTED: FRED makro serileri ve Wikipedia ilgisi günlük ufukta bağımsız edge vermiyor; faiz rejimi CROWD'a anlamlı katkı yapmıyor.
