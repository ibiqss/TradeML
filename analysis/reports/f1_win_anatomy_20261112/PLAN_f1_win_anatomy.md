# Plan — F1 kazanç gününün anatomisi (2026-11-12; sonuçlardan önce yazıldı)

**Soru.** F1 pozisyondayken geçen 24 saatin içinde ne oluyor? Kalabalık zorla mı çıkarılıyor, pozisyonda kalıp zarar mı ediyor; karşı tarafta büyük hesaplar mı var; hareket birkaç saate mi sıkışıyor?

**Tür.** Betimleyici. İşlem kuralı yok, karar kapısı yok, deneme defterine satır yazılmaz. Buradan çıkan hiçbir bulgu bu çalışmada kurala çevrilmez; kural fikri ayrı plan ister.

**Görülen.** Tüm dönem görülmüş veridir. Bilinenler: kazanç kalabalığın fiyattan bağımsız kısmından geliyor (`facts_20261031`), aşırılıkta girmek çözülmeyi beklemekten iyi (`critique_20261109`), en iyi 20 gün kârın %63'ü ve çoğu üç coinin aynı yönde olduğu büyük hareket günleri (`mechanism_20261109`). Bilinmeyen: o 24 saatin içi.

## Birim ve veri
- Birim: F1 hedefinin sıfır olmadığı coin-gün (`research_core.crowd_targets`, eşik 0.75), BTC / ETH / SOL, 2022-03-01 → 2026-10-14. Yön s = hedefin işareti; kalabalığın yönü −s. Pencere [t, t + 24 s], t = 00:00 UTC.
- Karşılaştırma grubu: F1 hedefi sıfır olan coin-günler; sözde yön s = −işaret(z24).
- Saatlik seriler `crowd_context_all` ile aynı kaynaktan ve aynı "t anında bilinen" hizalamayla: kapanış, `count_long_short_ratio` (kalabalık), `sum_open_interest` (kontrat adedi), `sum_toptrader_long_short_ratio` (büyük hesap pozisyon oranı), `toptrader_z`.
- Likidasyon: `data/snapshots/cryptohftdata_20261018` (2025-06-28 → 2026-10-14), saatlik long / short tasfiye USD. Eksik saat içeren pencere likidasyon ölçümünde atlanır.

## Ölçüler (pencere başına)
| ad | tanım | okuma |
|---|---|---|
| R | s · (c[t+24] / c[t] − 1) | F1'in brüt getirisi |
| dCROWD | −s · ln(oran[t+24] / oran[t]) | > 0: kalabalık kendi tarafına ekliyor; < 0: çekiliyor |
| dOI | ln(OI[t+24] / OI[t]) | < 0: pozisyon kapanıyor |
| OI_MIN | pencere içinde ln(OI[t+h] / OI[t]) en düşük değeri | gün içi en derin boşalma |
| TOP0 | s · `toptrader_z`[t] | > 0: büyük hesaplar girişte bizim tarafta |
| dTOP | s · ln(büyük oran[t+24] / büyük oran[t]) | > 0: büyük hesaplar bizim tarafa kayıyor |
| LIQ_C, LIQ_O | penceredeki kalabalık tarafı / karşı taraf tasfiyesi ÷ o tarafın önceki 30 gündeki günlük medyanı | zorla çıkış yoğunluğu (yalnız 2025-07-28 sonrası) |
| BEST4 | pencere içinde en iyi ardışık 4 saatin kontra getirisi | hareketin sıkışması |
| dCROWD_NEXT | −s · ln(oran[t+48] / oran[t+24]) | ertesi gün kalabalık ne yapıyor |

## Gruplar
Aktif coin-günler R'ye göre beş gruba ayrılır: en kötü %10, %10–40, %40–60, %60–90, en iyi %10. Her ölçünün grup ortalaması, medyanı ve n'i raporlanır; half1 / half2 / test ayrıca.

## Olağan tepkiden ayırma
Kalabalık oranı fiyata mekanik tepki verir (fiyat düşünce long artar). Bunu ayırmak için karşılaştırma grubunda dCROWD = a + b·R ve dOI = a + b·R + c·|R| doğruları kurulur (tüm dönem, örneklem içi). Aktif günlerde bu doğrulardan artık (gerçekleşen − beklenen) grup bazında raporlanır. Belirsizlik: gün bloklu bootstrap (2000 çekiliş, aynı günün üç coini bir blok), %90 aralık.

## Önceden yazılan beklentiler
| hipotez | en iyi %10 grubunda beklenen |
|---|---|
| **Zorla çıkış (kaskad)** | dOI belirgin negatif ve artığı negatif; dCROWD artığı negatif (kalabalık küçülüyor); LIQ_C ≫ 1 ve LIQ_C > LIQ_O; BEST4, R'nin büyük kısmı |
| **Kalıp zarar etme** | dCROWD artığı ≥ 0 (kalabalık olağandan fazla ekliyor ya da yerinde); dOI ≥ 0; LIQ_C ılımlı |
| **Karşıda büyük hesaplar** | TOP0 > 0 payı %50'nin üstünde (tüm aktif günler); kazanç gruplarında TOP0 ve dTOP kayıp gruplarından yüksek |

Bir hipotez "destekleniyor" sayılır: beklenen işaret havuzda %90 aralıkla sıfırdan ayrılıyor ve üç dönemin en az ikisinde aynı işarette. Aksi "desteklenmiyor" ya da "belirsiz" yazılır. Hipotezler birbirini dışlamaz; karışık sonuç olduğu gibi raporlanır.

## Ek tablolar
- En iyi 20 ve en kötü 20 aktif coin-gün: tarih, coin, yön, R, dCROWD, dOI, OI_MIN, TOP0, dTOP, LIQ_C, LIQ_O, BEST4.
- Pencere içi saatlik ortalama yol (kontra getiri, kalabalık oranı, OI), en iyi %10 ve en kötü %10 için.

Araç `tools/f1_win_anatomy.py`, testler `tests/test_f1_win_anatomy.py`. Çıktı `raw/f1_win_anatomy.json`, `raw/coin_days.csv`.
