# Not — durum göstergesine geriye dönük bakış (2026-11-13; plansız hızlı bakış, kanıt değil)

Soru (kullanıcı): "1 M USD üstü hesaplar bizim tarafta mı" göstergesi geçmişte F1'in kötü dönemlerini haber veriyor muydu?
Veri: `raw/f1_days.csv` (509 F1 coin-günü, 2025-07-29 → 2026-10-14). Önceden plan yazılmadı; güven aralığı hesaplanmadı; araç kaydedilmedi. Hyperliquid verisi 2025-07'den önce olmadığı için daha uzun bir geriye dönük test mümkün değil.

## 1. Aynı gün
| F1 yönü | B5 bizim tarafta | n | ortalama R, bps | medyan, bps | kazanma |
|---|---|---|---|---|---|
| short (kalabalık long) | evet | 185 | +45.8 | +10.7 | %52 |
| short (kalabalık long) | hayır | 25 | −47.5 | +8.3 | %56 |
| long | evet | 160 | +3.3 | +5.9 | %51 |
| long | hayır | 139 | −2.7 | −7.4 | %48 |

Ortalama fark büyük, medyan ve kazanma oranı farkı yok: fark birkaç büyük günden geliyor; "hayır" grubu 25 coin-gün.

## 2. Gösterge → sonraki 30 gün
Gösterge: son 30 günün F1 coin-günlerinde B5'in bizim tarafta olduğu pay. Sonuç: sonraki 30 günün ortalama F1 getirisi (bps / coin-gün).

| gösterge | gün | Spearman ρ | düşük üçte bir | yüksek üçte bir |
|---|---|---|---|---|
| tüm F1 günleri | 239 | +0.26 | +7.0 | +46.8 |
| yalnız kalabalık long günleri | 154 | +0.31 | −23.0 | +30.4 |

Pencereler örtüşüyor; bağımsız gözlem sayısı yaklaşık 8–10. Aylık, örtüşmesiz: önceki ayın göstergesi ile bu ayın F1 getirisi ρ = +0.41, **12 ay** (şansla uyumlu).

## 3. Aylık tablo
| ay | F1 coin-günü | F1, bps / gün | B5 bizimle (tümü) | B5 bizimle (kalabalık long) |
|---|---|---|---|---|
| 2025-08 | 45 | −40.9 | 0.69 | 0.97 |
| 2025-12 | 16 | +53.5 | 1.00 | 1.00 |
| 2026-01 | 56 | +18.9 | 0.50 | 0.90 |
| 2026-02 | 39 | −57.4 | 0.69 | 0.81 |
| 2026-03 | 53 | −27.0 | 0.89 | 1.00 |
| 2026-04 | 47 | +15.2 | 0.89 | 1.00 |
| 2026-05 | 61 | +27.3 | 0.90 | 0.97 |
| 2026-06 | 40 | +157.0 | 0.57 | 0.59 |
| 2026-07 | 23 | −54.0 | 0.17 | 1.00 |
| 2026-08 | 45 | +60.5 | 0.56 | 0.83 |
| 2026-09 | 54 | +14.6 | 0.54 | 1.00 |
| 2026-10 | 22 | −19.4 | 0.59 | 1.00 |

Karşı örnekler var: F1'in en iyi ayı (2026-06) göstergenin en düşük olduğu ay; 2026-03 göstergesi tam iken F1 negatif.

## Okuma
Yön beklenenle uyumlu (gösterge düşükken sonraki dönem zayıf), ama 12–13 aylık veride yaklaşık 10 bağımsız gözlem var; şanstan ayırt edilemez. Gösterge **doğrulanmış bir alarm değildir**; ileriye dönük planındaki gibi yalnız izlenecek bir durum notudur. Eşik (%70) örneklem içinde 172 günün 21'inde aşılmıştı.

## 4. Alarm kural olarak uygulansaydı (aynı gün eklendi; plansız, örneklem içi)
278 karar günü (2025-07-29 → 2026-10-13, boşluk hariç), coin başına 1/3 ağırlık, brüt, maliyetsiz. Resmî F1 defteri değil, basit karşılaştırma.

| varyant | coin-gün | toplam | Sharpe | en kötü düşüş |
|---|---|---|---|---|
| F1 (taban) | 509 | +%21.2 | 0.84 | −%28.9 |
| Alarm, ileri planda yazıldığı gibi: gösterge (kalabalık long, 30 gün) < 0.70 iken F1 kapalı | 481 | +%20.8 | 0.83 | −%28.9 |
| Aynı koşulda yarı boyut | 509 | +%21.0 | 0.84 | −%28.9 |
| Gösterge tüm F1 günlerinden, < 0.70 iken kapalı | 269 | +%7.1 | 0.48 | −%25.5 |
| Günlük: dün B5 bize karşıysa o coin kapalı | 391 | +%39.1 | 1.41 | −%22.5 |
| Günlük: yalnız dün B5 bizimleyse işlem | 269 | +%8.4 | 0.53 | −%20.0 |

- Yazıldığı haliyle alarm yalnız 28 coin-günü kapatıyor (2026-06 ve 07) ve sonucu değiştirmiyor. Aynı uzunlukta rastgele bir dönemi kapatmak %46 olasılıkla daha iyi sonuç veriyor: alarmın bu dönemde ölçülebilir faydası yok.
- "Dün B5 bize karşıysa kapat" varyantı iyi görünüyor, ama burada denenen beş varyanttan biri, sonuç görüldükten sonra tanımlandı ve kardeşi ("yalnız bizimleyse işlem") tabandan kötü. Fark şuradan geliyor: epizodun ilk günü (dünkü görüntüde F1 aynı yönde değil, 122 coin-gün) ortalama +65 bps kazandırıyor; B5'in dün bize karşı olduğu günler (118) ortalama −32 bps, bizimle olduğu günler (269) +12 bps. Önceki raporda aynı değişkenin üçte birlik grupları tekdüze değildi (−31 / +31 / −5 bps). Kural adayı sayılmaz.
