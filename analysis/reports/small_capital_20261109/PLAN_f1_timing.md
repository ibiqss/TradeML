# Plan — CROWD-F1 karar zamanı ve daha sık analiz (2026-11-09, sonuçlardan önce yazıldı)

Soru (kullanıcı): neden yalnız 00:00'da bakıyoruz; pozisyon 24 saat dursun ama analiz daha sık yapılsa? 2026-10-17 çalışmaları (`crowd_decision_hour`, `crowd_scan_window`) bunu
eşik 0.5 (A) için ölçtü; F1 (eşik 0.75) için ölçülmedi.

Kural aynı (90 gün z, 24 s ortalama, |z24| ≥ 0.75, SMA200 boyutu). Dönem 2022-03 → 2026-10-14, REAL_USDT_BNB, limit emir modeli.

Varyantlar:
- FIXED_hh: tek karar saati hh = 0 … 23, 24 s tutma (profil; hh ≠ 0 tek başına aday değil).
- SCAN_ALL: her saat bak; düzsen sinyal gelince gir; pozisyondaysan en az 24 s tut, sonra ilk saat hedefe geç (`crowd_scan_window.scan`).
- SCAN_4H: aynı kural, 00/04/08/12/16/20 UTC. SCAN_15_00: aynı kural, 15:00–00:00 UTC.
- TRANCHE_00_08_16 ve TRANCHE_16_20_00: 1/3'lük üç kitap, her biri kendi saatinde 24 s tutma.
SCAN varyantları ve FIXED_00 ayrıca 200 $ lot simülasyonuyla (`small_capital.real_w`). Dilimler 200 $'da lota sığmaz, yalnız sınırsız sermayede ölçülür.

Karar kuralı: FIXED_00 kalır; bir varyant ancak eşli blok bootstrap P(kazanç ≤ 0) ≤ 0.10 ve seçim / test kazançları ≥ 0 ise paper adayı olur. Kontrol: FIXED_00 = `research_core.crowd(0.75)`.
Görülmüş veri: sonuç en fazla paper adayı.
