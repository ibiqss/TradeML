# CROWD-F1 karar zamanı ve daha sık analiz — sonuç (2026-11-09; görülmüş tarih)

Plan: [PLAN_f1_timing.md](PLAN_f1_timing.md) (commit 43ab010d). Araç `tools/crowd_f1_timing.py`, ham `raw/crowd_f1_timing.json`. Kontrol: FIXED_00 = `research_core.crowd(0.75)` (fark 0).

| varyant | Sharpe | seçim / test | yıllık | en derin düşüş | 00:00'a göre P(kazanç ≤ 0) |
|---|---|---|---|---|---|
| **00:00 UTC (mevcut)** | **1.80** | 1.84 / 1.64 | %66.3 | −%22.1 | — |
| Her saat bak, en az 24 s tut | 1.59 | 1.55 / 1.72 | %53.6 | −%21.3 | 0.84 |
| 4 saatte bir bak, en az 24 s tut | 1.53 | 1.51 / 1.62 | %50.7 | −%23.6 | 0.90 |
| 15:00–00:00 arası her saat | 1.74 | 1.82 / 1.44 | %61.3 | −%20.5 | 0.62 |
| Üç dilim 00 / 08 / 16 | 1.64 | 1.63 / 1.65 | %55.8 | −%17.6 | 0.94 |
| Üç dilim 16 / 20 / 00 | 1.67 | 1.74 / 1.41 | %58.5 | −%20.9 | 0.87 |

200 $ lot simülasyonunda aynı sıra: 00:00 1.82; her saat 1.57; 4 saat 1.53; 15–00 1.75. Dilimler 200 $'da lota sığmaz.

**Hüküm (plan kuralı):** 00:00 kalır; hiçbir varyant kabul şartını sağlamadı. Saat profili: seçimde en iyi 00:00 (1.84), 08:00 civarı 1.28; son 11 ayda ise 01–09 UTC 1.76–2.01,
00:00 1.64. Saat üstünlüğü dönemler arasında tutarlı değil; 00:00'ın seçimdeki birinciliği kısmen seçim etkisi olabilir, ama hiçbir saat onu kuralla geçmiyor.
Üç dilim düşüşü azaltıyor (−22.1 → −17.6) ama getiriyi de azaltıyor ve 200 $'da uygulanamıyor.
