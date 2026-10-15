# CROWD_MA200 akıllı çıkışlar — sonuç (2026-10-15; görülmüş tarih) + Sharpe artırıcıların birleşimi (sonradan, taslak)

Plan: PLAN_smart_exits.md (443df8c9). Araç `tools/crowd_smart_exits.py`; ham `crowd_smart_exits.json`.

Stopsuz: Sharpe 1.42 (seçim 1.42, son 11 ay 1.42), yıllık 52.6%, en büyük düşüş −25.3%, ortalama zararlı işlem −0.87%, en kötü −5.4%.
| çıkış sinyali (2. günden itibaren) | tetiklenen gün (işlem günlerinin %'si) | tetiklenen günlerde pozisyon kalsaydı (bps) | FLAT: Sharpe sel / 11m, düşüş | HALF: Sharpe sel / 11m, düşüş |
|---|---|---|---|---|
| X1 kalabalık kazanıyor (fiyat + OI) | %9 | +6.6 | 1.29 / 1.16, −30.6% | 1.37 / 1.30, −27.9% |
| X2 kalabalık daha aşırı | %33 | +7.5 | 1.11 / 0.44, −19.7% | 1.32 / 1.07, −19.8% |
| X3 akış kalabalıkla | %20 | +1.3 | 1.24 / 1.50, −18.4% | 1.36 / 1.47, −19.8% |
| X4 funding kalabalıkla | %19 | +7.2 | 1.24 / 1.03, −22.9% | 1.36 / 1.27, −19.4% |
| X5 hacim düşük | %26 | +2.3 | 1.33 / 1.33, −22.7% | 1.41 / 1.40, −23.9% |
| X6 yaygınlık düşük | %11 | −2.4 | 1.34 / 2.01, −24.1% | 1.39 / 1.74, −24.0% |
Karar: **hiçbiri kabul edilmedi.** Çıkış sinyallerinin tetiklendiği günlerde pozisyon ortalamada hâlâ kazanıyor (X6 hariç, +1 … +7.5 bps):
"gerekçe bozuldu" görünen günler zararlı değil. Bazıları düşüşü azaltıyor (X2/X3 −25 → −18…−20%) ama Sharpe'ı düşürüyor. Açık işlemin içinde zararı
önceden ayırt eden bir koşul bulunamadı; zararlı işlemler zaten küçük (ortalama −0.87%), kazançlar büyük ve seyrek.

## Sharpe'ı artıran parçalar (giriş/boyut tarafı) — birleşim, SONRADAN taslak (`tools/crowd_stack_sketch.py`)
| kitap | Sharpe tüm / 2022-25 / son 11 ay | %25 oynaklıkta yıllık / en büyük düşüş / son 11 ay |
|---|---|---|
| P3 resmî | 1.42 / 1.42 / 1.42 | 38.3% / −19.1% / +38% |
| P3 limit + hacim boyutu | 1.60 / 1.58 / 1.67 | 44.7% / −15.3% / +49% |
| + altcoin sepeti %30 | 1.65 / 1.62 / 1.74 | 46.4% / −18.8% / +48% |
| + dinamik oynaklık hedefleme | 1.81 / 1.62 / 2.43 | 52.3% / −19.6% / +87% |
| P3 limit + hacim + yaygınlık + altcoin + DVT | **1.85 / 1.63 / 2.56** | **53.9% / −19.7% / +94%** |
Aynı riskte (%25 oynaklık, en büyük düşüş ~−19…−20%) getiri %38 → %54. Seçim dönemi Sharpe artışı 1.42 → 1.63 (sağlam kısım); son 11 aydaki büyük artış
kısmen o döneme uydurma olabilir (yaygınlık ve DVT'nin etkisi en çok orada). Parçaların hepsi aynı tarihten → paper'da doğrulanmalı.
