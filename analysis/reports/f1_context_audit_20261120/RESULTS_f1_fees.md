# BTC zincir üstü ücret çarpanı F1 / G üstünde (DXG) — sonuç (2026-11-20)

Plan `PLAN_f1_fees.md` (commit 94b964f2, sonuçlardan önce). Araç `tools/f1_fees.py`, testler `tests/test_f1_fees.py`. Ham `raw/f1_fees.json`, `raw/f1_fees_daily.csv`.
Defter satırı `F1_FEES` ilk çalışmadan; ardından yalnız brüt pozisyon betimleyicisindeki birim hatası (1/3 ölçeği) düzeltilip `--no-ledger` ile yeniden
çalıştırıldı (hüküm ve test sayıları değişmedi). Hacim ikizi planda "BTC günlük hacmi" diye yazıldı; uygulamada lab'daki BTC `volume_z` (24 s ortalama) kullanıldı.

**Hüküm: RED (sınırda).** P(kazanç ≤ 0) 0.139 > 0.10 ve half1 kazancı −0.003 < 0. Diğer koşullar sağlandı (p_shift 0.05, hacim ikizini geçiyor).

| | toplam | DD | Sharpe | half1 / half2 / test |
|---|---|---|---|---|
| F1 | +951.8 % | −22.1 % | 1.80 | 2.56 / 0.87 / 1.64 |
| F1 × ücret | +1971.2 % | −24.4 % | 1.95 | kazanç −0.003 / +0.40 / +0.13 |
| F1 × hacim ikizi | +1612.7 % | −27.2 % | 1.81 | −0.01 / +0.10 / −0.06 |
| G (F1 × DVT) | +1526.0 % | −26.4 % | 1.93 | 2.64 / 0.86 / 2.37 |
| **DXG** (G × ücret) | **+3432.7 %** | **−18.0 %** | **2.15** | 2.69 / 1.31 / 2.46 |

Eşli kazanç (F1 → F1 × ücret): Sharpe +0.156, %90 GA [−0.08, +0.44], P 0.139. Dairesel kaydırma (300): p 0.05, kaydırılmış ortalama kazanç −0.14.
En iyi 5 gün çıkarılınca kazanç +0.20 → tek güne dayanmıyor (paper'daki 14 Kasım durumunun aksine).

- Yıllık Sharpe F1 → ücret: 2022 2.19 → 2.45, 2023 3.12 → 2.93, 2024 1.48 → 1.17, 2025 0.72 → 1.45, 2026 1.35 → 1.79. M'deki desenle aynı: 2023–24 kötü.
- Çarpan dilimine göre F1 günlük getirisi (bps, 0.5 / 1 / 1.5): BTC 0.1 / 5.6 / 13.8; ETH 3.5 / 0.6 / 16.2; SOL 9.0 / 2.5 / 29.1. Yüksek ücret günleri her coinde
  en iyi; düşük ücret günleri ETH / SOL'de ortadan iyi → etkinin hepsi "yüksekte büyüt" tarafında, "düşükte küçült" tarafı boş.
- Çarpan payları 0.33 / 0.32 / 0.35; ücret çarpanı ile hacim çarpanı ilişkisi 0.26.
- Brüt pozisyon (üç coin toplam): G ortalama 0.45, en fazla 2.0, > 1 gün payı %6.3; DXG ortalama 0.47, en fazla 3.0, > 1 gün payı %10.1. Canlıda kaldıraç yok:
  DXG kurulursa üst sınır (ör. toplam ≤ 1) gerekir ve sonuç o sınırla yeniden ölçülmeli.

Okuma: DXG ham getiriyi iki katına çıkarıyor ve DD'yi düşürüyor, ama kapı (P ≤ 0.10, her dönemde ≥ 0) geçilmedi; 2023–24'te katkı yok, mekanizma hâlâ
belirsiz (zincir üstü yoğunluk / perakende ilgisi). Paper D bacağı zaten izleniyor; canlı kurala eklenmez.
