# CROWD-F1 sinyal tanımı: artık, yüzdelik sıra, yığılma hızı — sonuç (2026-11-09; görülmüş tarih)

Plan: [PLAN_signal_variants.md](PLAN_signal_variants.md) (commit 6a261784, sonuçlardan önce). Araç `tools/crowd_signal_variants.py`, ham `raw/crowd_signal_variants.json`. Kontrol: taban = `research_core.crowd(0.75)` (fark 0).

| sinyal | Sharpe | half1 / half2 / test | yıllık | en derin düşüş | F1'e göre P(kazanç ≤ 0) | 200 $ Sharpe | PAPER-İZLEME |
|---|---|---|---|---|---|---|---|
| **F1 (mevcut z24)** | **1.80** | 2.56 / 0.87 / 1.64 | %66.3 | −%22.1 | — | 1.82 | — |
| RESID (nedensel fiyat arındırma) | 1.71 | 2.53 / 0.83 / 1.43 | %50.2 | −%17.8 | 0.62 | 1.70 | hayır |
| RANK (yüzdelik sıra) | 1.60 | 2.20 / 0.81 / 1.54 | %54.4 | −%21.0 | 0.95 | 1.61 | hayır |
| SPEED (seçim kuralı: yığılan grup) | 1.49 | 1.97 / 0.85 / 1.69 | %34.8 | −%17.8 | 0.87 | 1.42 | hayır |

**Hüküm (plan kuralı):** üçü de geçmedi, F1 aynen kalır, yeni paper bacağı yok.

**Yığılma hızı olgusu** (|z24| ≥ 0.75 günleri, kontra yönde sonraki 24 s, bps, gün kümeli t):
| dönem | yığılıyor | çözülüyor |
|---|---|---|
| tüm dönem | +34.7 (t 2.99, n 1603) | +28.4 (t 2.10, n 1177) |
| half1 | +48.4 | +54.2 |
| half2 | +17.8 | +9.1 |
| test | +39.3 | +11.8 |
Beklentinin (yığılırken girmek zararlı) aksine yığılan günler daha kötü değil; iki grup arasında tutarlı bir fark yok. Hız filtresi yalnız işlem sayısını azaltıyor.

**Olgu 1'in takibi:** örneklem içi korelasyon kazancı (−0.049 → −0.059) nedensel kurulumda Sharpe kazancına dönüşmedi. RESID düşüşü azaltıyor (−22.1 → −17.8) ve 2025'te daha iyi (1.12 / 0.72), ama getiri ve testte geride; "fiyata tepki kısmı salt gürültü" yorumu işlem düzeyinde doğrulanmadı.
