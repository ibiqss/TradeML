# CROWD_MA200 risk paketi: hedef oynaklık %15, dinamik oynaklık hedefleme, felaket stopu, kill-switch — ön kayıt (2026-10-15, sonuçlardan önce)

Önceki sonuç: sert stoplar ve düşüş merdiveni reddedildi; kayıp sınırı pozisyon büyüklüğüyle. Araç `tools/crowd_risk_package.py`.
Kitaplar: RESMÎ (P3 taker sabit boyut) ve ADAY (P3 limit emir + hacim boyutu), crowd_risk_report.books(); 2022-03 → 2026-10-14.

- CONST: günlük getiri × sabit k, k = %15 / tüm dönem yıllık oynaklık (referans; geleceği bilerek ölçekler).
- DVT_L: ertesi gün çarpanı m = clip(%15 / son L günün yıllık oynaklığı, 0.25, 2.0), yalnız geçmiş getiriler; L ∈ {60, 90, 180}.
  Brüt maruziyet = m × doğal brüt; en yüksek değeri raporlanır (kaldıraç ihtiyacı).
- Felaket stopu: RESMÎ kitap 5m yolunda, her gün girişten 4σ (son 30 gün günlük oynaklık) sabit stop (crowd_timestop FIXED (4,4)); tetiklenme oranı
  ve getiri farkı.
- Kill-switch −15%: CONST ve DVT eğrilerinde zirveden −15% görüldü mü, ne zaman.
Raporlanan: yıllık getiri, gerçekleşen oynaklık, Sharpe, en büyük düşüş, son 11 ay; en iyi DVT için 12 ay bootstrap (kenar yarıya inerse).
Karar: DVT kabul = gerçekleşen oynaklık %13–17 VE en büyük düşüş CONST'tan daha küçük VE Sharpe CONST'tan en fazla 0.05 düşük. Kabul eden en kısa L.
