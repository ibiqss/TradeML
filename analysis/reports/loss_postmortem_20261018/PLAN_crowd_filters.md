# CROWD testere / "kalabalık haklı" filtreleri — ön kayıt (2026-10-18, son 11 ay sonuçlarından önce)

Kullanıcı: "Kayıpların %30'u haklı çıkan trend ve kısa ömürlü sinyaller; filtreleyebilir miyiz?" Kaynak: `RESULTS_loss_postmortem.md` ve yalnız seçim
döneminde yapılan gün taraması `raw/crowd_filter_scan.json` (`tools/crowd_filter_scan.py`): z 0.5–0.75 günleri −2.8 bps (kısa ömürlü %38),
TSMOM bize karşı günleri +3.3 bps ("kalabalık haklı" %15). **Filtreler seçim döneminden seçildi → seçim örneklem içi; gerçek sınav son 11 ay.**
Önceki ilgili sonuçlar (görülmüş): CONV (boyut ∝ |z|) seçim 1.51 / test 1.52, Q0 (200 günlüğe karşı 0) 1.38 / 1.55 (BASE 1.42 / 1.42).
Araç `tools/crowd_filters.py`. Kitap: P3 CROWD, coin başı 1/3, limit emir modeli, gerçek ücret (maker 1.8, yedek 5 bps).

Varyantlar (günlük 00:00 kararına uygulanır; aksi halde BASE ağırlığı):
- F1 ZAYIF_YOK: |z24| < 0.75 ise pozisyon 0 (eşik 0.5 → 0.75).
- F2 TREND_KARŞI_YOK: sign(TSMOM) bizim yönümüzün tersiyse pozisyon 0.
- F3 = F1 + F2.
Kabul (her biri): risk eşitlenmiş (seçim oynaklığı = BASE) seçim Sharpe ≥ BASE + 0.05 ve son 11 ay Sharpe ≥ BASE + 0.05, iki yarı BASE'ten kötü değil.
Ek rapor: CROWD + K2C4 portföyüne etkisi, işlem sayısı, son 3 ay.
