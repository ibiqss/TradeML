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
