# Tükenen yastık testi — sonuç (2026-11-12; görülmüş veri)

Plan: [PLAN_f1_cushion.md](PLAN_f1_cushion.md) (commit 8138b8d4, sonuçlardan önce). Araç `tools/f1_cushion.py`, testler `tests/test_f1_cushion.py` (4 test), ham `raw/f1_cushion.json`, coin-günler `raw/coin_days.csv`. 2780 aktif, 2284 pasif coin-gün. İşlem kuralı türetilmedi.

## Hüküm (plan kuralı, erken pencere 4 saat): BELİRSİZ; pratikte destek yok

| | erken 4 saat (birincil) | erken 8 saat (ikincil) |
|---|---|---|
| Aktif günler: aleyhe başlayınca geç getiri − lehe başlayınca | +0.22 puan | +0.29 puan |
| Pasif günler: aynı fark | −0.05 puan | +0.28 puan |
| **Fark-farkı (DD)** | **+0.27 puan** | **+0.01 puan** |
| %90 aralık | [−0.29, +0.80] | [−0.51, +0.57] |
| P(DD ≤ 0) | 0.22 | 0.50 |
| half1 / half2 / test | −0.11 / +0.41 / +0.42 | −1.03 / +0.43 / +0.92 |
| BTC / ETH / SOL | +0.19 / −0.13 / +0.63 | −0.01 / +0.05 / −0.04 |
| En iyi 5 gün çıkınca DD | −0.01 | −0.21 |
| Ölçeklenmiş getiriyle DD | +0.09 σ [−0.09, +0.27] | +0.02 σ [−0.19, +0.23] |

4 saatte işaret beklenen yönde ve üç dönemin ikisinde pozitif, ama aralık sıfırı rahatça içeriyor ve fark beş güne dayanıyor (2022-11-09, 2026-02-05, 2025-05-08, 2022-07-18, 2022-11-10 çıkınca sıfır). 8 saatte fark yok. Doz-tepki de beklenen gibi artmıyor (|z24| dilimlerinde D: −0.52 / +0.42 / +0.19 / +0.26 puan).

**Sonuç:** "aleyhe başlayan hareket F1 günlerinde daha çok devam eder" öngörüsü doğrulanmadı.

## Altı hücre (erken 4 saat)

| grup | erken durum | n | erken getiri | geç getiri ort. / medyan | geç getiri pozitif | geç pencerede kalabalık (dCROWD) |
|---|---|---|---|---|---|---|
| aktif | aleyhe | 637 | +%1.82 | +%0.45 / −%0.08 | %48 | −0.034 |
| aktif | düz | 1485 | +%0.02 | +%0.22 / +%0.03 | %51 | −0.038 |
| aktif | lehe | 658 | −%1.59 | +%0.23 / +%0.03 | %50 | −0.073 |
| pasif | aleyhe | 514 | +%1.64 | −%0.07 / +%0.02 | %50 | +0.025 |
| pasif | düz | 1264 | +%0.01 | −%0.17 / −%0.08 | %47 | −0.025 |
| pasif | lehe | 506 | −%1.65 | −%0.02 / −%0.03 | %49 | −0.054 |

## Okuma

- **Kalabalık tarafı yeniden doğrulandı.** Erken hareket kalabalığın aleyhine olduğunda, günün kalanında pasif günlerde kalabalık ekliyor (+0.025), aktif günlerde küçülüyor (−0.034). Fark-farkı −0.040, %90 aralık [−0.069, −0.011]; 8 saatte de aynı (−0.037 [−0.067, −0.006]). "Dolu kalabalık ekleyemiyor" bulgusu farklı bir kesitle tekrar çıktı.
- **Fiyat tarafı çıkmadı.** Kalabalığın ekleyememesi, fiyatın o gün daha çok devam ettiği anlamına gelmiyor. Açıklamanın ikinci yarısı (yastık tükenince hareket uzar) bu veriyle gösterilemedi.
- **F1'in kazancı günün nasıl başladığına bağlı değil.** Aktif günlerde geç getiri üç durumda da pozitif (+%0.45 / +%0.22 / +%0.23); pasif günlerde üçünde de sıfır ya da negatif. Kazanç, erken hareketin devamı olarak değil, aktif günlerin tümüne yayılmış bir ortalama olarak görünüyor.
- **O ortalama da birkaç büyük günden geliyor.** Aleyhe başlayan aktif günlerde medyan geç getiri −%0.08, pozitif payı %48; ortalama +%0.45. Tipik gün bir şey kazandırmıyor, seyrek büyük gün kazandırıyor.

## Açıklamanın durumu

| parça | durum |
|---|---|
| Aşırılıkta kalabalık aleyhine harekete ekleyemiyor | iki ayrı kesitte görüldü |
| En iyi günlerde kalabalık tarafı tasfiyesi olağanın katları | görüldü (16 aylık veri) |
| Bu yüzden hareket uzuyor (nedensellik) | **gösterilemedi** |
| Karşı taraf büyük hesaplar | desteklenmedi |

F1'in "neden"i hâlâ tam değil: kalabalığın o anda ne durumda olduğunu biliyoruz, kazancın hangi yolla ortaya çıktığını bilmiyoruz. Veri şunu destekliyor: dolu kalabalık, kalabalığa karşı seyrek büyük hareketlerin daha olası olduğu bir durumu işaret ediyor; sıradan günlerde bir avantaj yok.

## Sınırlar
- Tüm dönem görülmüş veri. Erken / geç ayrımı 00:00 UTC'ye göre; hareketin günün başka saatinde başladığı günler bu testte "düz" görünür.
- Günde yaklaşık 600 gözlemlik hücrelerde 0.3 puanlık bir fark ancak sınırda görülebilir; "etki yok" değil, "bu büyüklükte gösterilemiyor" demektir.
- Pasif günlerin sözde yönü z24'ün işaretidir; zayıf kalabalık günleri gerçek bir kontrol grubu kadar temiz değildir.
