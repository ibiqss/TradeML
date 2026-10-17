# CROWD'un gürültüsünü azaltarak Sharpe'ı artırmak — ön kayıt (2026-10-17, sonuçlardan önce)

Edge'i değiştirmeyen, yalnız aynı sinyalin gürültüsünü / zamanlama şansını / yoğunlaşmasını azaltan 4 yapısal değişiklik. Araç
`tools/crowd_noise.py`. Taban M = P3 CROWD_MA200 limit emirli (`crowd_stack_robust.Lab`), seçim 1.56 (yarılar 2.14 / 0.80), son 11 ay 1.55.
Her aday M'nin seçim dönemi oynaklığına ölçeklenir (aynı risk).

1. ENSEMBLE — 36 ayarın CROWD_MA200 ağırlıklarının ortalaması: z penceresi W ∈ {30, 60, 90, 180} gün (min W/3), z ortalaması S ∈ {12, 24, 48}
   saat, eşik k ∈ {0.25, 0.5, 0.75}; SMA200 yarım boyut kuralı her ayarda aynı. Ham kalabalık oranı `ctx_frame` ile aynı bilinme kuralı.
2. TRANCHE_8H — üç alt kitap: 00:00, 08:00, 16:00 UTC'de aynı kuralla karar, her biri 24 saat tutar, her biri 1/3 boyut (maker modeli kendi
   karar saatinde).
3. STAGGER_3D — ağırlık = son 3 günlük 00:00 kararlarının ortalaması (her gün yeni 1/3 dilim, 3 gün tutulur).
4. COV_TARGET — günlük pozisyon vektörü (coin başı w/3) ile son 60 günlük (min 30, bir gün gecikmeli) günlük getiri kovaryansından beklenen portföy
   oynaklığı; çarpan = hedef / beklenen, [0.25, 2] sınırlı; hedef = M'nin seçim dönemi gerçekleşen yıllık oynaklığı.
Kabul (her biri ayrı): seçim Sharpe ≥ M + 0.05 ve son 11 ay Sharpe ≥ M + 0.05 ve seçimin iki yarısında M'nin o yarıdaki değerinden düşük değil.
Ayrıca raporlanır: yıllık Sharpe, DD, devir (turnover). Kabul edilenler birleştirilirse (post-hoc) ayrıca raporlanır.
