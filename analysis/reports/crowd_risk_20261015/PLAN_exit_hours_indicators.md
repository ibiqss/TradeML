# CROWD çıkış saati ve indikatör doğrulayıcıları — ön kayıt (2026-10-17, sonuçlardan önce)

Araç `tools/crowd_exit_ind.py`. M = P3 CROWD_MA200 limit emirli (seçim 1.56, yarılar 2.14 / 0.80, son 11 ay 1.55). Adaylar M'nin seçim riskine
ölçeklenir. Kabul (her biri): seçim Sharpe ≥ M + 0.05, son 11 ay ≥ M + 0.05, seçimin iki yarısında M'nin o yarıdaki değerinden düşük değil.

## A — Sabit çıkış saati
00:00 UTC kararı aynen; pozisyon H saat sonra kapanır (çıkış da limit emir modeliyle), sonraki 00:00'da yeniden karar. H ∈ {8, 12, 16, 20}.
H = 48: iki günlük dilim (bugünkü ve dünkü kararın ortalaması). 5 test.

## B — İndikatör doğrulayıcısı (boyut çarpanı)
Günlük 00:00 kapanışlarından: RSI(14) − 50; Bollinger z = (kapanış − SMA20) / std20; MA20 uzaklığı = (kapanış / SMA20 − 1) / 60 günlük günlük
oynaklık; MACD histogramı (12, 26, 9) / 60 günlük oynaklık × kapanış. Hizalı değer a = gösterge × (−işlem yönü) (fiyat kalabalığın yönünde aşırı
uzamışken karşı işlemi destekler). a'nın 365 günlük yüzdeliği (min 120) → 0.5 / 1 / 1.5 (yüksek → büyüt). 4 test.
