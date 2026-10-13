# DVOL korku kuralı — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (commit 86bae8c6). Araç `tools/dvol_fear.py`; ham dvol_fear.json. Toplam % / Sharpe / maks DD.

Seçilen (2022-03 → 2024-06, plato): p = 0.9, H = 3 gün, yalnız long (DVOL 90 g yüzdeliği ≥ 0.9 → 3 gün long).
| dönem | sonuç |
|---|---|
| seçim 2022-03 → 2024-06 | +130.9 / 1.09 / −20.6, 41 işlem |
| **temiz test 2024-07 → 2026-04** | **+18.1 / 0.46 / −30.1**, 57 işlem, kazanma %60 |
| keşif (son 6 ay) | +0.5 |
| son 11 ay | −10.6 / −0.27 / −22.2 |
Izgara testi: 12 noktanın %58'i pozitif, medyan +2.3%; yalnız-long noktaların test düşüşleri −30 … −51%, iki yönlülerin −47 … −71%.
Sepete kabul: **hayır** — seçim döneminde sepetle korelasyon 0.51 (> 0.3). Eklense: test Sharpe 0.82 → 1.18, son 11 ay +26.5% → +17.8%.
Okuma: DVOL seviyesinin getiriyle doğrusal ilişkisi (IC) uygulanabilir bir kurala dönüşmüyor; "korkuda al" kuralı büyük ölçüde zamanlanmış long
maruziyeti (sepetle 0.51 korelasyon) ve testte derin düşüşler veriyor.
