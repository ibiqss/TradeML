# Dış değerlendirmenin 7 önerisi, CROWD-F1 üzerinde — sonuç (2026-11-09; görülmüş tarih)

Plan: [PLAN_critique.md](PLAN_critique.md) (commit 3c4936d1, sonuçlardan önce). Araç `tools/crowd_critique_tests.py`, ham `raw/crowd_critique_tests.json`.

| varyant | Sharpe | half1 / half2 / test | yıllık | en derin düşüş | F1'e göre P(kazanç ≤ 0) | PAPER-İZLEME |
|---|---|---|---|---|---|---|
| **F1** | **1.80** | 2.56 / 0.87 / 1.64 | %66.3 | −%22.1 | — | — |
| LOG (log oran z) | 1.69 | 2.31 / 0.98 / 1.51 | %60.9 | −%21.8 | 0.89 | hayır |
| INVVOL (oynaklığa göre boyut) | 1.72 | 2.32 / 1.01 / 1.61 | %58.0 | −%20.4 | 0.76 | hayır |
| HYST (0.75 gir, 0.30 çık) | 1.54 | 2.28 / 0.80 / 1.16 | %59.7 | −%25.2 | 0.94 | hayır |
| SPEED4 (yön başına hız) | 1.42 | 1.92 / 1.57 / −0.06 | %30.7 | −%23.0 | 0.90 | hayır |
| TOP (büyük hesap ayrışması) | 1.26 | 1.96 / 0.24 / 1.06 | %33.6 | −%19.1 | 0.98 | hayır |
| REL (göreli kalabalık) | 1.21 | 1.66 / 1.44 / −0.58 | %22.4 | −%19.1 | 0.89 | hayır |
| REL_NEUTRAL (göreli, nötr) | 0.84 | 1.16 / 0.65 / 0.21 | %11.7 | −%15.5 | 0.97 | hayır |

**Hüküm (plan kuralı):** 0 / 7. F1 aynen kalır.

Olgular (kontra yönde sonraki 24 s, bps; tüm dönem / test):
- Büyük hesap aynı yön +30.3 / +22.9; ayrışma +33.4 / +33.8: fark yok.
- Kalabalık long yığılıyor +21.2 / +93.1; long çözülüyor +29.6 / +13.0; kalabalık short yığılıyor +48.8 / −8.6; short çözülüyor +27.4 / +10.9: dönemler arasında yer değiştiriyor.

F1 kırılımı (ayrı kitaplar): long taraf Sharpe 1.59 (%36.7; test 0.39), short taraf 0.88 (%21.0; half2 −0.57, test 1.62). Coinler BTC 1.34, ETH 1.23, SOL 1.40.
Aritmetik yıllık: fiyat +57.5, funding +0.1, maliyet −2.1, net +55.5 puan. BTC betası −0.06, korelasyon −0.10. Taker gidiş-dönüş 20 bps: Sharpe 1.66; 40 bps: 1.46.
