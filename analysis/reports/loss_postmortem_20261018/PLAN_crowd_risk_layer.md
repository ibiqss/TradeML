# CROWD-F1 risk katmanı: korelasyon tavanı, oynaklık-ölçekli günlük stop ve kâr al — ön kayıt (2026-10-19, sonuçlardan önce)

Kullanıcı: "CROWD'u güçlendiremedik; risk boyutlandırma, TP/SL, dinamik risk katmanı kalıyor." Daha önce reddedilenler (tekrarlanmıyor): girişten sabit % stop,
DD merdiveni, sinyal çıkışları, INVVOL; DVT zaten paper'da (B bacağı). Araç `tools/crowd_risk_layer.py`. Temel: CROWD-F1 (eşik 0.75), P3, gerçek ücret.
Dönemler: seçim 2022-03 → 2025-10 (yarılar 2024-01), son 11 ay 2025-11 → 2026-10-14. σ_d = coin'in son 30 günlük 00:00→00:00 getiri std'si (karar anında bilinen).
- R1 korelasyon tavanı: o gün üç coin'in CROWD-F1 pozisyonu da aynı yöndeyse her birinin ağırlığı × 0.6 (üç ilişkili pozisyon ≈ tek bahis).
- R2 günlük σ-stop: pozisyonlu coin-günde saatlik kapanış o günün 00:00 fiyatından bizim aleyhimize ≥ 2σ_d giderse o saatin kapanışında çık, günün kalanı düz;
  ertesi 00:00 kararı normal.
- R3 günlük σ-kâr al: aynı, lehimize ≥ 2σ_d.
Maliyet: R2 / R3 çıkış ve ertesi gün yeniden giriş taker 5.5 bps / taraf. Hepsi risk eşitli (seçim oynaklığı = CROWD-F1).
Kabul (her biri): seçim Sharpe ≥ F1 + 0.05, son 11 ay ≥ F1 + 0.05, iki yarı F1'den kötü değil. Ek rapor: maks. DD, en kötü gün, CROWD-F1 + K2C4 portföyüne etkisi.
