# 7 öneri, metne birebir — sonuç (2026-11-09; görülmüş veri)

Plan: [PLAN_critique_v2.md](PLAN_critique_v2.md) (commit 3c8c3283). Araç `tools/crowd_critique_v2.py`, formül testleri `tests/test_critique_formulas.py` (12 test, elle hesaplanmış örnekler), ham `raw/crowd_critique_v2.json`. Tablolar ham JSON'dan üretildi.

Kontroller: F1 = `research_core.crowd(0.75)` (en büyük günlük fark 0.0); HOLD_1 = F1: True.

## Öneri ile kod karşılaştırması

| # | önerideki formül / kural | kodda | not |
|---|---|---|---|
| F2 | Δz24 = z24(t) − z24(t − 24 s); dört durum; z seviyesi aynı aralıkta | `crowd_critique_v2.py:116`, `pile_label:35`; seviye tablosu aşağıda | Metinle aynı |
| F3 | x = ln(LongAccounts / ShortAccounts), sonra 90 gün z | `:118` | Binance `count_long_short_ratio` = long / short hesap; aynı |
| F4 | z_rel = z_i − (zBTC + zETH + zSOL) / 3; beta dengesi | `relative:40`, `beta_neutral:45` | REL_RAW metindeki hali; REL_SCALED benim ölçekleme eklemem, ayrı raporlandı |
| F5 | w_i ∝ q / σ_i,30g, q = 1 | `inv_vol:51`, `side_only:57` | VOL_Q1 metindeki hali (SMA boyutu yok); VOL_SMA ilk koşudaki |
| F6 | 0.75 gir / 0.30 çık; 1, 3, 7, 14 gün sabit tutma | `crowd_critique_tests.hysteresis`, `fixed_hold:65` | 1 gün = F1 (kontrol) |
| F7 | Hesap kalabalığı × büyük hesap pozisyon ağırlığı, dört durum | `top_label:77` | `sum_toptrader_long_short_ratio` pozisyon oranı. Mutlak (oran > 1) ve z işareti ayrı ayrı |
| Funding | Fiyat ve funding ayrımı, 00:00 kronolojisi | `:140` (`annual_arithmetic_pct`), `combo_context_study.funding_hourly(accrual=True)` | Funding ödeme anındaki pozisyona yazılıyor (2026-10-19 denetimi) |
| Kırılım | coin, taraf, işlem başı bps, MaxDD, beta, işlem sayısı, 20 / 40 bps | `full:140`, `entry_stats:83` | Her varyant için |
| Walk-forward | Geçmişe bakarak seçim | `walk_forward_mask:92` | Yalnız grup seçen F2 ve TOPZ'de; diğerlerinde öğrenilen parametre yok, yıl yıl Sharpe var |

## Sonuç

| varyant | madde | Sharpe | half1 / half2 / test | yıllık | DD | işlem | bps / nominal | beta | taker 40 bps | F1'e kazanç | P(≤0) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **F1** | — | **1.8** | 2.56 / 0.87 / 1.64 | %66.3 | -22.1 | 575 | 184.8 | -0.061 | 1.46 | — | — |
| TOPZ_SAME | F7 | 1.86 | 2.56 / 1.0 / 1.64 | %53.0 | -25.1 | 401 | 226.9 | -0.059 | 1.58 | +0.065 | 0.355 |
| TOPZ_WF | F7 | 1.86 | 2.56 / 1.0 / 1.64 | %57.1 | -25.1 | 446 | 211.9 | -0.042 | 1.56 | +0.068 | 0.345 |
| VOL_SMA | F5 | 1.72 | 2.32 / 1.01 / 1.61 | %58.0 | -20.4 | 575 | 165.7 | -0.072 | 1.35 | -0.078 | 0.76 |
| TOPABS_DIV | F7 | 1.71 | 2.3 / 1.52 / 0.29 | %48.5 | -18.1 | 329 | 238.1 | 0.091 | 1.46 | -0.089 | 0.628 |
| LOG | F3 | 1.69 | 2.31 / 0.98 / 1.51 | %60.9 | -21.8 | 591 | 167.5 | -0.085 | 1.34 | -0.106 | 0.892 |
| VOL_Q1 | F5 | 1.54 | 2.28 / 0.8 / 1.3 | %63.8 | -28.6 | 575 | 134.8 | -0.06 | 1.15 | -0.258 | 0.965 |
| HYST | F6 | 1.54 | 2.28 / 0.8 / 1.16 | %59.7 | -25.2 | 396 | 254.9 | -0.072 | 1.33 | -0.252 | 0.944 |
| F2_PILE | F2 | 1.49 | 1.97 / 0.85 / 1.69 | %34.8 | -17.8 | 943 | 65.0 | -0.035 | 0.69 | -0.307 | 0.873 |
| TOPZ_DIV | F7 | 1.26 | 1.96 / 0.24 / 1.06 | %33.6 | -19.1 | 392 | 148.6 | -0.054 | 0.97 | -0.535 | 0.983 |
| REL_SCALED | F4 | 1.21 | 1.66 / 1.44 / -0.58 | %22.4 | -19.1 | 488 | 79.9 | 0.019 | 0.69 | -0.584 | 0.887 |
| HOLD_3 | F6 | 1.19 | 1.43 / 0.78 / 1.32 | %44.3 | -35.2 | 442 | 188.1 | -0.107 | 0.97 | -0.609 | 0.968 |
| F2_WF | F2 | 1.13 | 1.9 / 0.15 / 0.59 | %28.0 | -18.0 | 767 | 68.0 | -0.075 | 0.56 | -0.663 | 0.996 |
| TOPABS_SAME | F7 | 1.07 | 1.7 / -0.56 / 1.67 | %27.2 | -26.0 | 370 | 144.7 | -0.218 | 0.81 | -0.727 | 0.995 |
| F2_UNWIND | F2 | 1.05 | 1.84 / 0.16 / 0.39 | %20.0 | -21.3 | 664 | 57.1 | -0.025 | 0.44 | -0.751 | 0.991 |
| HOLD_7 | F6 | 1.03 | 1.22 / 0.69 / 1.22 | %34.3 | -31.9 | 292 | 230.7 | -0.053 | 0.88 | -0.763 | 0.986 |
| HOLD_14 | F6 | 0.94 | 1.4 / 0.18 / 1.11 | %31.6 | -38.3 | 185 | 349.4 | -0.025 | 0.85 | -0.852 | 0.987 |
| REL_NEUTRAL | F4 | 0.84 | 1.16 / 0.65 / 0.21 | %11.7 | -15.5 | 719 | 59.9 | 0.026 | 0.08 | -0.955 | 0.967 |
| REL_BETA | F4 | 0.73 | 1.11 / 0.57 / -0.2 | %7.3 | -9.2 | 731 | 40.9 | 0.012 | -0.29 | -1.071 | 0.974 |
| REL_RAW | F4 | 0.41 | 0.73 / 0.05 / 0.57 | %4.6 | -23.5 | 273 | 35.4 | 0.024 | 0.03 | -1.391 | 0.995 |

**Hüküm (plan kuralı):** 0 / 19 geçti.

Yıl yıl Sharpe, coin, taraf ve funding kırılımı:

| varyant | 2022 | 2023 | 2024 | 2025 | 2026 | BTC / ETH / SOL | long / short | fiyat / funding / maliyet (yıllık puan) |
|---|---|---|---|---|---|---|---|---|
| F1 | 2.19 | 3.12 | 1.48 | 0.72 | 1.35 | 1.34 / 1.23 / 1.4 | 1.59 / 0.88 | 57.5 / 0.1 / -2.1 |
| F2_PILE | 2.17 | 1.79 | 1.45 | 1.14 | 0.96 | 1.14 / 0.79 / 1.09 | 1.34 / 0.69 | 34.5 / 0.5 / -2.8 |
| F2_UNWIND | 1.17 | 2.71 | 0.42 | -0.54 | 0.91 | 0.56 / 0.86 / 0.76 | 0.93 / 0.58 | 23.0 / -0.4 / -2.6 |
| F2_WF | 2.19 | 1.79 | 0.4 | -0.54 | 0.96 | 0.15 / 0.81 / 1.19 | 0.62 / 0.87 | 29.6 / 0.3 / -2.4 |
| LOG | 1.84 | 3.02 | 1.47 | 0.83 | 1.27 | 1.17 / 1.13 / 1.39 | 1.61 / 0.77 | 54.1 / 0.2 / -2.0 |
| REL_RAW | 2.03 | -0.37 | -0.3 | 0.53 | 0.45 | 0.51 / -0.12 / 0.27 | 0.55 / -0.18 | 5.4 / 1.0 / -1.1 |
| REL_SCALED | 2.2 | 1.08 | 1.01 | 1.7 | -0.71 | 0.39 / 0.2 / 0.9 | 1.18 / -0.03 | 23.2 / 0.5 / -1.8 |
| REL_NEUTRAL | 1.66 | 0.64 | 0.18 | 1.43 | -0.32 | 0.24 / 0.03 / 0.51 | 1.01 / -0.47 | 11.7 / 2.3 / -2.0 |
| REL_BETA | 1.48 | 0.77 | 0.44 | 1.01 | -0.66 | 0.27 / 0.01 / 0.33 | 0.87 / -0.47 | 8.0 / 1.5 / -1.9 |
| VOL_Q1 | 1.72 | 3.08 | 1.34 | 0.74 | 0.86 | 1.19 / 1.1 / 1.15 | 1.3 / 0.79 | 58.0 / 0.8 / -3.0 |
| VOL_SMA | 1.96 | 2.93 | 1.64 | 0.8 | 1.29 | 1.32 / 1.31 / 1.27 | 1.6 / 0.83 | 52.3 / -0.3 / -2.2 |
| HYST | 2.1 | 2.59 | 1.22 | 0.48 | 1.13 | 1.35 / 1.1 / 1.03 | 1.28 / 0.79 | 53.9 / -0.1 / -1.4 |
| HOLD_3 | 0.72 | 2.83 | 0.78 | 1.07 | 1.17 | 1.13 / 1.08 / 0.72 | 1.26 / 0.5 | 47.7 / -1.9 / -2.1 |
| HOLD_7 | 1.02 | 1.49 | 0.54 | 1.32 | 0.82 | 0.46 / 1.05 / 0.66 | 0.72 / 0.6 | 35.8 / 0.6 / -1.2 |
| HOLD_14 | 1.1 | 1.88 | 0.33 | 0.4 | 0.96 | 0.91 / 0.84 / 0.41 | 0.83 / 0.36 | 34.1 / 0.3 / -0.6 |
| TOPZ_SAME | 2.19 | 3.55 | 1.51 | 0.88 | 1.19 | 0.95 / 1.35 / 1.51 | 1.38 / 1.13 | 45.8 / 0.9 / -1.3 |
| TOPZ_DIV | 2.19 | 1.91 | 0.59 | 0.27 | 0.91 | 1.08 / 0.73 / 0.94 | 1.16 / 0.61 | 33.8 / -0.3 / -1.4 |
| TOPABS_SAME | 1.96 | 1.64 | -0.18 | 0.3 | 1.3 | 0.49 / 0.6 / 1.09 | 0.59 / 0.85 | 27.0 / 1.4 / -1.2 |
| TOPABS_DIV | 2.15 | 2.84 | 2.01 | 0.74 | 0.42 | 1.41 / 1.2 / 1.18 | 1.48 / 0.75 | 44.7 / -0.9 / -1.2 |
| TOPZ_WF | 2.19 | 3.12 | 1.51 | 0.88 | 1.19 | 1.13 / 1.38 / 1.44 | 1.44 / 1.08 | 49.3 / 0.6 / -1.5 |

## F2: z seviyesi sabitken yığılma ve çözülme (kontra yönde sonraki 24 s, brüt bps; n)

| seviye | kalabalık | yığılıyor: tüm dönem | çözülüyor: tüm dönem | yığılıyor: test | çözülüyor: test |
|---|---|---|---|---|---|
| 0.75-1 | crowd_long | 56.2 (n 182, t 1.91) | 47.7 (n 144, t 1.0) | 89.8 (n 40, t 1.14) | -65.6 (n 29, t -0.84) |
| 0.75-1 | crowd_short | 52.1 (n 208, t 1.59) | 21.8 (n 202, t 0.77) | 109.7 (n 33, t 1.61) | 18.1 (n 35, t 0.4) |
| 1-1.5 | crowd_long | -1.0 (n 271, t -0.04) | 8.9 (n 197, t 0.33) | 40.5 (n 43, t 0.48) | 111.1 (n 35, t 1.72) |
| 1-1.5 | crowd_short | 60.5 (n 374, t 2.27) | 38.7 (n 328, t 1.67) | -17.9 (n 74, t -0.67) | 21.9 (n 70, t 0.63) |
| 1.5+ | crowd_long | 20.1 (n 364, t 0.91) | 37.2 (n 194, t 1.31) | 131.6 (n 62, t 2.63) | -20.9 (n 34, t -0.3) |
| 1.5+ | crowd_short | 23.8 (n 204, t 0.83) | 4.3 (n 112, t 0.1) | -66.0 (n 56, t -1.69) | -28.3 (n 26, t -0.44) |

## F7: dört durum (mutlak oran; kontra yönde sonraki 24 s, brüt bps)

| durum | tüm dönem | seçim | test |
|---|---|---|---|
| crowd_long|big_long | 12.4 (n 1090, t 0.88) | -1.6 (n 851, t -0.11) | 62.4 (n 239, t 1.67) |
| crowd_long|big_short | 74.1 (n 18, t 1.02) | 105.5 (n 14, t 1.16) | -35.9 (n 4, t -1.05) |
| crowd_short|big_long | 41.7 (n 1113, t 3.09) | 54.7 (n 858, t 3.41) | -2.2 (n 255, t -0.1) |
| crowd_short|big_short | 118.3 (n 79, t 1.79) | 218.7 (n 40, t 1.77) | 15.3 (n 39, t 0.43) |

Walk-forward seçimleri: {"F2": {"2022": null, "2023": "piling", "2024": "unwinding", "2025": "unwinding", "2026": "piling"}, "TOPZ": {"2022": null, "2023": null, "2024": "same", "2025": "same", "2026": "same"}}. Büyük hesap oranı neredeyse her zaman 1'in üstünde, bu yüzden mutlak tanım az bilgi taşıyor.

Sınırlar: veri görüldü; tek ayar; TOP 2022'de veri olmadığından filtresiz; taban aynı veride seçildiği için kıyas varyant aleyhine eğilimli ([NASIL_TEST_ETTIK.md](NASIL_TEST_ETTIK.md) bölüm 8).
