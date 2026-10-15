# CROWD_MA200 risk paketi — sonuç (2026-10-15; görülmüş tarih)

Plan: PLAN_risk_package.md (f509bfb1). Araç `tools/crowd_risk_package.py`; ham `crowd_risk_package.json`.

## Hedef %15 oynaklık, sabit ölçek (CONST)
| | yıllık getiri | oynaklık | Sharpe | en büyük düşüş | en kötü ay | son 11 ay | en yüksek brüt maruziyet | −15% kill-switch |
|---|---|---|---|---|---|---|---|---|
| Resmî | 22.4% | 15.0% | 1.42 | −11.7% | −4.5% | +22.3% | 0.45× | hiç tetiklenmedi |
| Aday (limit + hacim) | 25.7% | 15.0% | 1.60 | −9.3% | −5.1% | +27.8% | 0.55× | hiç tetiklenmedi |
12 ay bootstrap, kenar yarıya inerse: resmî medyan +10.9%, %5 kötü −11.2%, zarar olasılığı %23, %95 kötü düşüş −19.3%; aday +11.6% / −10.7% / %23 / −18.6%.

## Dinamik oynaklık hedefleme (DVT) — ön kayıtlı karar: **reddedildi**
Ön kayıtlı koşuda bütün DVT'ler gerçekleşen oynaklıkta %17–20'ye çıktı ve en büyük düşüş −15.6% (2022-03, ilk günler): ısınma döneminde çarpan
1.0 (doğal boyut) kalmıştı. SONRADAN KONTROL (kanıt değil): ısınmada sabit ölçek kullanılınca DVT_60 Sharpe'ı artırıyor (resmî 1.42 → 1.60, aday
1.60 → 1.79) ama gerçekleşen oynaklık hedefin üstünde (17–19%) ve en büyük düşüş CONST'tan biraz derin (−12.9 vs −11.7; −10.8 vs −9.3). Stratejinin
oynaklığı sıçramalı olduğundan geçmiş oynaklık hedefi tutturamıyor. Eşit oynaklığa indirildiğinde düşüş benzer, Sharpe daha yüksek → ayrı ön kayıtla
(hedef kalibrasyonu dahil) paper'da yan bacak olarak denenebilir.

## Felaket stopu (resmî, her gün girişten 4σ, 5m yolu)
Tetiklenme: 16 gün (pozisyonlu günlerin %0.45'i). %15 oynaklıkta yıllık getiri 21.7% → 20.8%, en büyük düşüş −11.5% → −11.2%, Sharpe 1.38 → 1.33.
Sigorta maliyeti yılda ~1 puan; kesinti senaryosunda sınırsız kaybı önlediği için **tutulur**.

## Önerilen paket
Sabit ölçek %15 hedef oynaklık (resmî: doğal boyutun 0.45'i; aday: 0.37'si) + 4σ felaket stopu + −15% kill-switch (tarihte hiç ulaşılmadı;
kenar yarıya inerse bir yılda ulaşma olasılığı düşük ama sıfır değil: %95 kötü düşüş ≈ −19%).
