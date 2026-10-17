# CROWD çıkış saati ve indikatör doğrulayıcıları — sonuç (2026-10-17)

Plan: `PLAN_exit_hours_indicators.md` (commit 3f005bba). JSON: `exit_ind/crowd_exit_ind.json`. Aynı risk; M seçim 1.56 (2.14 / 0.80), son 11 ay 1.55.

| varyant | seçim (yarılar) | son 11 ay | DD | kabul |
|---|---|---|---|---|
| çıkış 8 saat | 0.56 (0.69 / 0.40) | −3.01 | −49.7 | hayır |
| çıkış 12 saat | 0.76 (0.97 / 0.52) | −1.08 | −38.6 | hayır |
| çıkış 16 saat | 0.70 (1.11 / 0.15) | 0.34 | −29.2 | hayır |
| çıkış 20 saat | 0.99 (1.67 / 0.13) | 1.05 | −31.2 | hayır |
| 48 saat (2 günlük dilim) | 1.10 (1.67 / 0.32) | 1.07 | −28.2 | hayır |
| RSI(14) doğrulayıcı | 1.53 (2.27 / 0.74) | 1.31 | −28.7 | hayır |
| Bollinger z doğrulayıcı | 1.54 (2.21 / 0.75) | 1.35 | −28.4 | hayır |
| MA20 uzaklığı doğrulayıcı | 1.60 (2.30 / 0.80) | 1.24 | −30.6 | hayır |
| MACD doğrulayıcı | 1.55 (2.18 / 0.77) | 1.38 | −26.9 | hayır |

Okuma: 24 saatlik tutma açık ara en iyisi. Erken çıkmak hem getiriyi (kazancın büyük kısmı kararın 8.–24. saatleri arasında) hem de ek çıkış
maliyetini kötüleştiriyor; 48 saat de zayıf (sinyal ikinci gün sönüyor). İndikatörler seçimde M civarında, son 11 ayda M'nin altında ve DD daha
derin — fiyat aşırı uzaması kalabalık sinyaline bilgi katmıyor. REJECTED (9 / 9).

## Ek: tutma süresi hassasiyeti 21–33 saat (betimleyici, seçim değil; `exit_ind/crowd_hold_grid*.json`)
Net (maker maliyet): 24 s seçim 1.56 / 11 ay 1.55; komşular 0.94–1.33 / 0.29–1.18 — sivri tepe. Brüt (sıfır maliyet): seçimde 21–33 s arası düz
bir plato 1.40–1.65 (24 s 1.62); son 11 ayda 21–25 s 1.45–1.65, 26 s ve üstü 0.59–1.01. Yorum: net sivrilik zamanlama etkisi değil, maliyet:
24 saatte çıkış ertesi kararla çakışıyor ve yön değişmiyorsa işlem yapılmıyor; 23 / 25 saatte her gün kapat-aç maliyeti ödeniyor. Edge 25 saatten
sonra son dönemde zayıflıyor. 24 saat hem platonun ortasında hem de maliyet açısından en verimli nokta.

## Ek 2: kısa tutmalar net ve brüt (`exit_ind/crowd_hold_grid*_short.json`)
| tutma | net seçim / son 11 ay | brüt seçim / son 11 ay |
|---|---|---|
| 8 s | 0.56 / −3.01 | 1.37 / −1.87 |
| 12 s | 0.76 / −1.08 | 1.36 / −0.31 |
| 16 s | 0.70 / 0.34 | 1.16 / 0.80 |
| 20 s | 0.99 / 1.05 | 1.46 / 1.45 |
| 24 s | 1.56 / 1.55 | 1.62 / 1.60 |
Düzeltme: yukarıdaki "kazancın büyük kısmı 8.–24. saatlerde" yorumu seçim dönemi için yanlıştı — orada brüt kazancın çoğu ilk 8 saatte de var,
kısa tutmayı öldüren maliyet. Son 11 ayda ise ilk saatler brüt olarak bile negatif, kazanç günün ikinci yarısında geliyor. İki dönemde de 24 saat en iyisi.
