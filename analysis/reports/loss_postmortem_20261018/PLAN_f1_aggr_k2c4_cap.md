# F1'in daha sert hâlleri ve K2C4 aynı yön eşzamanlılık sınırı — ön kayıt (2026-10-18, sonuçlardan önce)

Kullanıcı: "F1'deki zayıf kalabalıkta daha agresif ol ve K2C4'ü dene." Yorum: zayıf kalabalığı daha sert ele (eşik yukarı) / güçlü kalabalıkta büyüt.
F1 (eşik 0.75) sonuçları görüldü (`RESULTS_loss_postmortem.md`); seçim dönemi gün taraması da görüldü (z 0.75–1: +13 bps, 1–1.5: +8.8, > 1.5: +7.4 → daha yüksek
eşiğin iyi günleri de atacağı biliniyor). Araç `tools/f1_aggr_k2c4_cap.py`. Gerçek ücret profili. Kabul (her varyant, kendi temeline göre, risk eşitli):
seçim Sharpe ≥ temel + 0.05, son 11 ay ≥ temel + 0.05, iki yarı temelden kötü değil. CROWD varyantlarının temeli BASE (ayrıca F1 ile karşılaştırma raporlanır).

## CROWD
- T100: eşik 1.0 (|z24| < 1.0 → 0).
- T125: eşik 1.25.
- F1B: eşik 0.75 ve |z24| ≥ 1.0 iken boyut × 1.5 (güçlü kalabalıkta agresif; risk eşitleme sonrası göreli ağırlık).

## K2C4 (temel: mevcut K2C4, coin başı tek pozisyon)
Gerekçe: en büyük K2C4 düşüşleri 3–4 coin'de aynı anda açık aynı yönlü short'lardan (2022-06, 2025-04; `RESULTS_loss_postmortem.md`).
- KC1: aynı yönde açık pozisyon varken yeni sinyal atlanır (aynı yönde en çok 1).
- KC2: aynı yönde en çok 2.
- KS: yeni pozisyon boyutu = 1 / (1 + aynı yönde açık pozisyon sayısı).
Atlanan sinyalin coin'i meşgul sayılmaz. Ek rapor: K2C4 DD, işlem sayısı, CROWD + K2C4 portföyü (CROWD = BASE ve F1 ile).
Not: K2C4 kuralları 2022–23 verisiyle kurulmuştu (seçimin ilk yarısı örneklem içi).
