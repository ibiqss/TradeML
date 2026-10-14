# Opsiyon risk primi koşulları ve opsiyon akışı bilgisi — sonuçlar (2026-10-14; görülmüş tarih, betimleyici)

Plan: PLAN.md (commit a8b59d14). Araç `tools/options_premia_flow.py`; ham `options_premia_flow.json`.
İlk koşuda O2 artımsal regresyonu sonsuz değerde (log(0)) çöktü; düzeltme yalnız ±inf → NaN, tanımlar değişmedi.

## O1 — Gerçek işlem fiyatlarıyla maliyet (ATM civarı, 14–45 gün; vol puanı)
| | BTC | ETH |
|---|---|---|
| etkin yarım spread (işlem fiyatı vs mark, medyan) | 0.06 (taker satış 0.11) | 0.12 (taker satış 0.14) |
| Deribit ücreti (0.03% × endeks, vega'ya bölünmüş) | 0.32 | 0.32 |
| kısa varyans swap 30 g ort. kâr brüt → net → stres (maliyet × 2) | 5.85 → **5.46** → 5.07 | 3.00 → 2.55 → 2.11 |
| net Sharpe (yıllık) / günlük NW t | **1.86 / 3.92** | 0.55 / 1.14 |
| net yıl: 2022 / 23 / 24 / 25 / 26 | 9.0 / 7.8 / 5.3 / 2.4 / 1.9 | 6.0 / 5.0 / 0.6 / −2.6 / 4.3 |

- Maliyet beklenenden küçük: ücret ~0.3 puan, spread 0.1 puan civarı. Uyarı: yarım spread mark fiyatına göre ölçüldü; mark işlemlere yakın
  izlediği için gerçek alış-satış farkını küçük gösterebilir. Delta hedge maliyeti ve teminat yine modellenmedi.
- BTC primi maliyetten sonra da anlamlı, ama 2025–26'da yılda ~2 puana düşmüş. ETH anlamsız.

## O1 — Hangi koşulda prim kuyruk riskini karşılıyor? (günlük net seri, tam örneklem üçte birlikleri)
| koşul | BTC alt / orta / üst | üst − alt (%90 GA) | yarılar | ETH üst − alt (%90 GA) | yarılar | en kötü %10 payı (BTC alt / üst) |
|---|---|---|---|---|---|---|
| **crowd_z (Binance kalabalık)** | 6.7 / 5.3 / 2.0 | **−4.7 [−8.1, −1.5]** | −5.0 / −4.9 | **−6.7 [−11.6, −2.1]** | −8.9 / −5.1 | **%5 / %16** |
| skew25 | 5.5 / 2.0 / 6.3 | +0.7 [−3.5, 4.6] | +2.7 / −1.3 | +6.0 [−0.9, 13.5] | −0.1 / +10.5 | — |
| funding 7 g | 6.3 / 2.4 / 5.2 | −1.0 [−4.4, 2.4] | −2.1 / −2.1 | −3.8 [−10.2, 2.0] | −2.8 / −8.3 | — |
| DVOL 24 s değişimi | 5.0 / 3.5 / 5.3 | +0.3 [−0.4, 1.1] | | −0.4 [−1.5, 0.8] | | — |
| IV − RV_geçmiş | 4.0 / 3.2 / 6.6 | +2.6 [−0.8, 5.9] | +0.9 / −0.0 | +2.9 [−4.5, 9.0] | | — |

- Ön kayıtlı ölçütü geçen **tek koşul kalabalık konumlanması**: kalabalık aşırı long iken oynaklık satmak kötü (BTC +2.0, ETH −1.7 puan) ve en kötü
  dönemlerin payı üç katına çıkıyor; kalabalık short/nötrken prim büyük (BTC +6.7, ETH +5.0). Bu, CROWD kenarıyla aynı bilgi: kalabalık long →
  sonrasında düşüş ve gerçekleşen oynaklık artışı. Bağımsız yeni bir kaynak değil, aynı bilginin opsiyon tarafındaki karşılığı.
- Skew, funding, IV − RV ve DVOL değişimi primi ayırmıyor.

## O2 — Opsiyon taker akışı (delta/vega ağırlıklı, vadeye göre) → sonraki perp getirisi / oynaklık
50 hücre (5 özellik × 5 hedef × 2 coin). **Ön kayıtlı ölçütü geçen yok.** Bütün |IC| ≤ 0.10, BH q ≥ 0.57; sıfırı dışlayan birkaç hücre
(BTC F3→24 s getiri +0.046, BTC/ETH büyük işlem deltası → oynaklık oranı) yarılarda veya pencerelerde (00/08/16 UTC) işaret değiştiriyor ve
mevcut perp özellikleri kontrol edilince artımsal t < 2. Getiri hedeflerinde 20 bps sonrası net neredeyse hep negatif.
Örneklem (günde 3 × ilk ≤1000 işlem) zayıf bir etkiyi gizleyebilir; ama bu veriyle opsiyon akışı funding/OI/akış/kalabalık üstüne bilgi eklemiyor.

## Sonuç
- BTC oynaklık primi gerçek işlem maliyetiyle de duruyor (net ~5.5 puan/30 g, t ≈ 3.9) ama daralıyor; delta hedge ve teminat ölçülmedi.
- Primi koşullandıran tek değişken kalabalık konumlanması (iki coin, iki yarı tutarlı) → yeni bir kaynak değil, CROWD bilgisinin başka araçta görünümü.
- Opsiyon akışından yön veya oynaklık bilgisi çıkmadı.
