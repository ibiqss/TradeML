# Zaman ölçeği atlası — sonuçlar (2026-10-14; görülmüş tarih, betimleyici)

Plan: PLAN.md (commit 4d64bab7). Ham: `time_scale_atlas.json` (ön kayıtlı tahminci), `time_scale_atlas_check.json` (SONRADAN kontrol).
Saatler: takvim (24 bar/gün), hacim ve oynaklık saatleri (son 30 gün ortalamasına normalize, ~24 bar/gün). 8 özellik × 6 ufuk × 3 saat = 144 hücre.

## 1. Ön kayıtlı tahminci yanlı çıktı
Ön kayıtlı ölçüm (her takvim ayının içinde Spearman IC) 54 "aday ölçek" üretti, ama:
- **Fiyat özellikleri:** fiyatı tamamen rastgele yürüyüşle değiştirince (gerçek öngörü sıfır) aynı tahminci momentum için IC −0.15 (mom24, 168 bar)
  ve −0.28 (mom_h, 168 bar) veriyor. Uzun ufukta "momentum ters dönüyor" görüntüsü büyük ölçüde mekanik: ay içinde geçmiş ve gelecek getiriler
  aynı kısa pencereden geliyor.
- **Kalıcı göstergeler (funding, kalabalık, top-trader):** aylık IC'ler büyük (funding 168 bar −0.17), tam örneklem karşılıkları ~0. Bu,
  gösterge yeniliği ile getirinin birlikte hareket etmesinden doğan küçük örneklem (Stambaugh tipi) yanlılığı; rastgele fiyatlı null bunu
  üretemiyor çünkü orada bu ortak hareket yok.
- Sonuç: ön kayıtlı 54 adaydan, yanlılıksız tahminciyle (tam örneklem, çakışmayan gözlemler, 30 günlük blok bootstrap %90 GA) **9'u** anlamlı kalıyor,
  hepsi küçük (|IC| 0.013–0.087).

## 2. Yanlılıksız tahminciyle öngörülebilirlik haritası (tam örneklem IC; * = %90 GA sıfırı dışlıyor)
| özellik | takvim saati 1 / 8 / 24 / 72 / 168 | hacim saati 1 / 8 / 24 / 72 / 168 | oynaklık saati 1 / 8 / 24 / 72 / 168 |
|---|---|---|---|
| mom (son h) | −0.051* / −0.012* / −0.034* / +0.004 / −0.058 | −0.014* / +0.004 / −0.009 / +0.015 / +0.034 | −0.018* / −0.004 / −0.012 / +0.008 / −0.000 |
| akış (flow4) | −0.035* / −0.021* / −0.025* / +0.010 / −0.055 | −0.017* / +0.012 / +0.001 / +0.015 / −0.003 | −0.017* / −0.000 / −0.006 / −0.007 / +0.038 |
| OI 24 | −0.007* / −0.016* / −0.021 / −0.037 / −0.022 | −0.008* / −0.006 / −0.019 / −0.023 / −0.033 | −0.006* / −0.005 / −0.035* / −0.069* / +0.025 |
| kalabalık z | −0.001 / −0.009 / −0.027* / −0.060* / +0.018 | −0.009* / −0.034* / −0.046* / −0.071* / −0.064* | −0.008* / −0.036* / −0.063* / −0.091* / −0.125* |
| top-trader z | ~0 her yerde | ~0 | ~0 |
| oynaklık oranı | +0.008* / +0.019* / +0.016 / … | +0.007* / +0.020* / +0.028* / +0.025 / +0.010 | +0.006* / +0.017* / +0.015 / … |
| funding | −0.001 / −0.016* / −0.018 / +0.004 / −0.031 | ~0 / −0.013* / … | ~0 |

## 3. Cevaplar
- **S1 — hangi ufukta:** (a) 1–8 saatlik geri dönüş (fiyat ve akış, IC −0.02…−0.05) gerçek ama ekonomik olarak küçük — beşte birlik farkı 1–15 bps,
  20 bps maliyetin altında; önceki 5 dakikalık bulgularla aynı. (b) 24–168 bar ufkunda tek tutarlı öngörücü **kalabalık konumlanması**
  (yüksek kalabalık long → düşük gelecek getiri): bu, CROWD kenarının kendisi.
- **S3 — piyasa zamanı daha mı iyi:** karışık. Kısa vadeli geri dönüş takvim saatinde güçlü, aktivite saatinde zayıf (1 saatlik mom −0.051 → −0.014/−0.018):
  büyük ölçüde mikroyapı/gürültü etkisi. **Kalabalık sinyali ise oynaklık saatinde belirgin biçimde daha güçlü**
  (24 bar −0.027 → −0.063, 72 bar −0.060 → −0.091, 168 bar +0.018 → −0.125). OI değişimi de oynaklık saatinde 24–72 barda anlamlı hale geliyor.
- **S2 / ömür:** rejim ayrımları ön kayıtlı (yanlı) tahminciyle hesaplandı; yorumlanmadı.

## 4. Okuma
Zaman ölçeğini değiştirmek yeni, maliyet sonrası güçlü bir öngörücü ortaya çıkarmıyor. İki somut iz var:
1. Kalabalık konumlanması "piyasa zamanında" (oynaklık saati) takvim saatindekinden daha güçlü öngörüyor — CROWD'u oynaklık saatinde örneklemek
   / tutmak yeni bir varyant olabilir (görülmüş veride; ayrı ön kayıt ve forward gerekir).
2. Kısa vadeli geri dönüş gerçek ama maliyetin altında; bu ölçek bizim maliyet yapımızla erişilebilir değil.
Ders: aylık (pencere içi) IC tahmincisi uzun ufuklarda kullanılmamalı; tam örneklem + çakışmayan gözlem + blok bootstrap kullanılmalı.
