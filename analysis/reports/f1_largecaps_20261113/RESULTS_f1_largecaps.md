# F1 büyük coinlerde — sonuç (2026-11-13)

Plan: [PLAN_f1_largecaps.md](PLAN_f1_largecaps.md) (commit 2c29db8a, sonuçlardan önce). Araç `tools/f1_largecaps.py`, testler `tests/test_f1_largecaps.py` (3 test), ham `raw/f1_largecaps_v1.json`. Eşik 0.75, coin'in kendi sinyali, taker maliyet (REAL_USDT_BNB), 2022-03 → 2026-10-14. Dokuz deneme deneme defterine yazıldı.

## Karar: 9 coinden 2'si paper adayı (DOGE, ADA); 7'si RED

| coin | seçim Sharpe | half1 / half2 / test toplam | yıllık Sharpe 2022 / 23 / 24 / 25 / 26 | p / q | üçlüyle korelasyon | üçlüye eklenince Sharpe (seçim / test) | en kötü düşüş | karar |
|---|---|---|---|---|---|---|---|---|
| **üçlü (BTC+ETH+SOL)** | **1.70** | +%332 / +%31 / +%53 | 2.07 / 2.94 / 1.31 / 0.60 / 1.24 | — | — | **1.70 / 1.54** | −%24.3 | taban |
| **DOGE** | 1.15 | +%43 / +%323 / +%18 | 1.01 / 0.03 / 1.71 / 0.99 / 1.29 | 0.010 / 0.052 | 0.22 | **1.88 / 1.59** | −%20.3 | **paper adayı** |
| **ADA** | 0.85 | +%121 / +%33 / +%38 | 1.75 / 0.70 / 1.34 / −0.66 / 2.00 | 0.012 / 0.052 | 0.23 | **1.75 / 1.76** | −%22.7 | **paper adayı** |
| TRX | 0.60 | +%56 / +%11 / +%2 | 1.19 / 0.30 / 0.25 / 0.51 / 0.19 | 0.066 / 0.177 | 0.16 | 1.71 / 1.59 | −%33.6 | RED (Sharpe < 0.7) |
| AVAX | 0.73 | +%597 / −%66 / −%29 | 2.92 / 1.66 / −0.36 / −1.39 / −1.15 | 0.203 / 0.365 | 0.33 | 1.63 / 1.25 | −%26.3 | RED |
| XRP | 0.36 | −%8 / +%36 / −%13 | −0.07 / 0.37 / 0.70 / 0.29 / −0.08 | 0.272 / 0.374 | 0.20 | 1.55 / 1.28 | −%26.5 | RED |
| LINK | 0.31 | +%30 / −%14 / +%123 | −0.01 / 1.04 / −0.06 / 0.10 / 3.27 | 0.079 / 0.177 | 0.18 | 1.52 / 2.43 | −%38.4 | RED |
| BCH | 0.26 | −%16 / +%25 / +%41 | −1.67 / 1.36 / 0.49 / 0.37 / 1.22 | 0.291 / 0.374 | 0.20 | 1.51 / 1.66 | −%31.3 | RED |
| BNB | 0.11 | +%20 / −%23 / +%7 | 0.49 / 0.42 / −0.08 / −0.43 / 0.36 | 0.378 / 0.425 | 0.15 | 1.55 / 1.42 | −%31.1 | RED |
| LTC | −0.54 | −%24 / −%59 / +%34 | 0.16 / −0.51 / −1.46 / −0.15 / 1.11 | 0.742 / 0.742 | 0.17 | 1.24 / 1.68 | −%31.8 | RED |

Karşılaştırma için çekirdek coinler aynı yöntemle (taker): BTC 1.30, ETH 1.09, SOL 1.27 seçim Sharpe. On iki coinin hepsi eşit ağırlıkla: 1.35 / 1.90, düşüş −%29.6 (üçlü 1.70 / 1.54, −%24.3): hepsini eklemek seçimde kötüleştiriyor.

## Okuma

- **DOGE ve ADA kuralın dört şartını da geçti.** Üç alt dönemin üçünde artıdalar, üçlüyle korelasyonları düşük (0.22 / 0.23; testte 0.13 / 0.10), eklendiklerinde Sharpe iki dönemde de yükseliyor ve en kötü düşüş sığlaşıyor. Bu, BTC sinyaliyle alt işlemindeki "kaldıraçlı kopya" durumundan farklı: coin'in kendi kalabalık sinyali ayrı bir bilgi taşıyor.
- **DOGE iki ayrı eşikte de geçti.** Ekim'de eski eşikle (0.5) de kabul edilmişti (0.91); ADA o zaman sınırın hemen altındaydı (0.69). BCH ve NEAR ise eski eşikte geçip burada (BCH) ya da sonraki dönemde (NEAR) bozuldu.
- **BNB çalışmıyor** (0.11, 2024–25 negatif). XRP, LINK, BCH, LTC de seçim döneminde zayıf. LINK ve LTC yalnız son 11 ayda iyi; önceki yıllar bunu desteklemiyor.
- **AVAX tipik tuzak örneği:** 2022–23'te çok iyi (2.92 / 1.66), sonraki üç yıl negatif.

## Neden temkinli olmalı
- Dokuz denemeden ikisi geçti. BH düzeltmesiyle q 0.05, yani tamamen şans değil gibi; ama Ekim'deki bulgu duruyor: hangi coinin iyi çalışacağı geçmişten öngörülemiyordu (ρ −0.07) ve seçim döneminde geçen coinlerin çoğu sonra bozuldu.
- Seçim ve test aynı görülmüş veri; son 11 ay bağımsız değil.
- ADA 2025'te negatif (−0.66), DOGE 2023'te sıfır (0.03): tek tek yıllar tutarsız.
- Maliyet taker; gerçek küçük hesapta lot ve kayma ayrıca etkiler.
- "DOGE ve ADA en perakende ağırlıklı büyük coinler, o yüzden kalabalık sinyali orada da çalışıyor" açıklaması akla yatkın ama sonuçtan sonra kurulmuş bir hikâyedir.

## Öneri
Ocak başlangıcı değişmez (BTC / ETH / SOL). DOGE ve ADA için F1 ayrı **paper** bacakları olarak izlenebilir; gerçek para kararı ancak ileriye dönük kayıtla verilir. Sunucu ADA verisini zaten topluyor, DOGE'yi toplamıyor; ikisi de sunucu değişikliği gerektirir ve kullanıcı onayı ister.
