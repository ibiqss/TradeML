# CROWD karar saati ve pencere içi tarama — sonuç (2026-10-17, betimleyici / post-hoc)

JSON: `decision_hour/crowd_decision_hour.json`, `decision_hour/crowd_scan_window.json`. Aynı risk (M'ye ölçekli), net = limit emir modeli.

## Karar saati hassasiyeti (aynı kural, 24 saat tutma; net seçim / son 11 ay)
00 UTC 1.56 / 1.55 · 01–03 1.40–1.45 / 1.42–1.52 · 04–13 1.10–1.37 / 1.07–1.55 · 14–18 1.32–1.73 / 1.02–1.24 · 19–23 1.57–1.70 / 1.38–1.55.
Brüt sonuçlar aynı şekli taşıyor (maliyet farkı değil, zamanlama). 15:00–00:00 UTC geniş iyi bölge; Avrupa/Asya sabahı (04–13 UTC) zayıf.
2025'te akşam kararları 0.9–1.2, 00:00 0.60.

## Pencere içi tarama (post-hoc tasarım)
| varyant | seçim (yarılar) | son 11 ay | son 3 ay | DD | yıllık 2022 / 23 / 24 / 25 / 26 |
|---|---|---|---|---|---|
| FIXED_00 (M) | 1.56 (2.14 / 0.80) | 1.55 | +%5.7 | −22.8 | 1.63 / 2.85 / 1.24 / 0.60 / 1.47 |
| SCAN 15:00–00:00, saatlik, en az 24 s | 1.66 (2.26 / 0.91) | 1.33 | +%4.2 | −23.2 | 1.26 / 3.36 / 1.47 / 0.35 / 1.47 |
| SCAN tüm gün | 1.49 (2.15 / 0.67) | 1.42 | +%4.8 | −26.2 | 1.32 / 3.17 / 1.35 / −0.04 / 1.69 |
| 3 dilim 16 / 20 / 00 UTC | **1.69 (2.23 / 1.00)** | 1.45 | +%5.4 | **−19.0** | 1.59 / 3.09 / 1.30 / 0.94 / 1.29 |

Okuma: saatlik tarama (sinyal oluşunca gir) seçimde M'den iyi ama son 11 ayda kötü ve 2025'te zayıf — tutarlı değil. Akşam bölgesine yayılmış 3 dilim
seçimde ve iki yarıda M'nin üstünde, DD daha sığ, 2025 belirgin iyi; son 11 ayda biraz geride (1.45 / 1.55). Tasarım sonuç görüldükten sonra
yapıldığı için kanıt değil; paper bacağı (F) olarak forward'da izlenmeye aday.
