# CROWD gürültü azaltma — sonuç (2026-10-17)

Plan: `PLAN_crowd_noise.md` (commit 84f4396c). JSON: `crowd_noise/crowd_noise.json`. Taban kural birebir yeniden üretildi (günlük ağırlık
uyumu %100). Hepsi M'nin seçim riskine ölçekli.

| varyant | seçim (yarılar) | son 11 ay | son 3 ay | DD | yıllık 2022 / 23 / 24 / 25 / 26 | kabul |
|---|---|---|---|---|---|---|
| M | 1.56 (2.14 / 0.80) | 1.55 | +%5.7 | −22.8 | 1.63 / 2.85 / 1.24 / 0.60 / 1.47 | — |
| ENSEMBLE (36 ayar ortalaması) | 1.54 (2.27 / 0.60) | 1.33 | −%0.7 | −25.4 | 1.73 / 2.99 / 1.09 / 0.33 / 1.28 | hayır |
| TRANCHE_8H (00/08/16 dilim) | 1.49 (2.11 / 0.66) | 1.47 | +%5.9 | −19.5 | 1.48 / 3.00 / 0.98 / 0.60 / 1.40 | hayır |
| STAGGER_3D (3 günlük dilim) | 0.91 (1.37 / 0.30) | 0.99 | +%1.9 | −31.8 | 0.74 / 2.16 / 0.23 / 0.61 / 0.91 | hayır |
| COV_TARGET (beklenen portföy riski sabit) | 1.42 (2.14 / 0.60) | 1.44 | +%7.5 | −23.7 | 1.89 / 2.37 / 0.76 / 0.71 / 1.29 | hayır |

Okuma: hiçbiri M'yi geçmiyor. 3 günlük dilimleme belirgin kötü → edge en taze sinyalde, bir günden sonra hızla sönüyor. 08:00/16:00 kararları
00:00'dan zayıf → günlük kapanış/fonlama döngüsüne denk gelen 00:00 kararı rastgele bir zamanlama şansı değil. Parametre topluluğu ve kovaryans
hedefleme de katkı yapmıyor: mevcut tanım sağlam bir yerel optimumda. REJECTED (4 / 4).
