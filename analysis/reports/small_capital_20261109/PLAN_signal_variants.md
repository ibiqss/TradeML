# Plan — CROWD-F1 sinyal tanımı: artık, yüzdelik sıra, yığılma hızı (2026-11-09, sonuçlardan önce yazıldı)

Taban: CROWD-F1 (|z24| ≥ 0.75, SMA200 boyutu, 00:00 karar, 24 s, limit emir modeli, REAL_USDT_BNB). Dönem 2022-03 → 2026-10-14 (tüm geçmiş), BTC/ETH/SOL.
Yalnız sinyal değişir; eşik 0.75, boyut ve yürütme aynı. Kontrol: `x = z24` ile kurulan taban `research_core.crowd(0.75)` ile aynı olmalı.

Varyantlar:
- **RESID** (Olgu 1'den): 00:00'daki z24, geçmiş log getirilerle (1, 4, 24, 72, 168 s) coin başına doğrusal regresyona sokulur. Eğitim yalnız D'den önceki günler, son 365 gün, en az 120 gün.
  Sinyal = artık × (eğitim z24 std / eğitim artık std); böylece 0.75 eşiği aynı ölçekte kalır. Isınma dolmadan ham z24 kullanılır.
- **RANK**: oranın 90 günlük (en az 30) yuvarlanan yüzdelik sırası, normal skora çevrilir (Φ⁻¹, sıra [0.0005, 0.9995] içine kırpılır), 24 s ortalaması.
- **SPEED**: dz = z24(D) − z24(D − 24 s). "Yığılıyor" = dz, z24 ile aynı işarette; "çözülüyor" = ters işarette. Önce olgu: |z24| ≥ 0.75 günlerinde kontra yönde sonraki 24 s getirisi
  (bps, gün kümeli t), iki grup, seçim yarıları ve test. Kural: yalnız **seçim** döneminde ortalaması yüksek olan grupta işlem (diğer grupta düz).

Karar kuralı (sabit; PAPER-İZLEME en üst sonuç, veri görülmüş):
- Tüm dönemde F1'e karşı eşli durağan blok bootstrap P(kazanç ≤ 0) ≤ 0.10, üç varyant içinde Benjamini–Hochberg q = 0.20,
- ve Sharpe kazancı half1, half2 ve testte ≥ 0.
Geçen, F1'in yerine geçmez; ayrı paper bacağı adayı olur (sunucuya kullanıcı onayıyla). Ayrıca 200 $ lot simülasyonu raporlanır. Hiçbiri geçmezse F1 aynen kalır.
