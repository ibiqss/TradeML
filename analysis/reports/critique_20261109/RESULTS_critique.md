# Dış değerlendirmenin 7 önerisi, CROWD-F1 üzerinde — sonuç (2026-11-09; görülmüş tarih)

Plan: [PLAN_critique.md](PLAN_critique.md) (commit 3c4936d1, sonuçlardan önce). Araç `tools/crowd_critique_tests.py`, ham `raw/crowd_critique_tests.json`. Açıklama ve bağımsız kontroller: [NASIL_TEST_ETTIK.md](NASIL_TEST_ETTIK.md).

**Düzeltme (aynı gün, sonuçlar görüldükten sonra):** ilk koşuda büyük hesap verisinin eksik olduğu günler (F1 günlerinin ~%20'si, 2022 başta) yanlışlıkla "ayrışma" grubuna yazıldı. Düzeltildi: eksik günler gruba girmiyor, kural o günlerde filtre uygulamıyor. İlk sonuç commit e6eff7c1'de duruyor (TOP Sharpe 1.26, seçilen grup "ayrışma"). Diğer altı varyant bundan etkilenmedi.

| varyant | Sharpe | half1 / half2 / test | yıllık | en derin düşüş | F1'e göre P(kazanç ≤ 0) | PAPER-İZLEME |
|---|---|---|---|---|---|---|
| **F1** | **1.80** | 2.56 / 0.87 / 1.64 | %66.3 | −%22.1 | — | — |
| TOP (büyük hesap aynı yönde) | 1.86 | 2.56 / 1.00 / 1.64 | %53.0 | −%25.1 | 0.36 | hayır |
| INVVOL (oynaklığa göre boyut) | 1.72 | 2.32 / 1.01 / 1.61 | %58.0 | −%20.4 | 0.76 | hayır |
| LOG (log oran z) | 1.69 | 2.31 / 0.98 / 1.51 | %60.9 | −%21.8 | 0.89 | hayır |
| HYST (0.75 gir, 0.30 çık) | 1.54 | 2.28 / 0.80 / 1.16 | %59.7 | −%25.2 | 0.94 | hayır |
| SPEED4 (yön başına hız) | 1.42 | 1.92 / 1.57 / −0.06 | %30.7 | −%23.0 | 0.90 | hayır |
| REL (göreli kalabalık) | 1.21 | 1.66 / 1.44 / −0.58 | %22.4 | −%19.1 | 0.89 | hayır |
| REL_NEUTRAL (göreli, nötr) | 0.84 | 1.16 / 0.65 / 0.21 | %11.7 | −%15.5 | 0.97 | hayır |

**Hüküm (plan kuralı):** 0 / 7. TOP sayıca F1'in üstünde (+0.065) ama kazanç istatistiksel olarak tutmuyor; yarıların ikisinde ~0, testte ~0.

Olgular (kontra yönde sonraki 24 s, bps):
| grup | tüm dönem | half1 | half2 | test |
|---|---|---|---|---|
| büyük hesap aynı yönde | +30.3 (t 2.52) | +66.0 | +19.7 | +22.9 |
| büyük hesap ayrışıyor | +16.2 (t 1.19) | +17.9 | +5.5 | +33.8 |

Hız: kalabalık long yığılıyor +21.2 / test +93.1; long çözülüyor +29.6 / +13.0; kalabalık short yığılıyor +48.8 / −8.6; short çözülüyor +27.4 / +10.9: dönemler arasında yer değiştiriyor.

F1 kırılımı (ayrı kitaplar): long taraf Sharpe 1.59 (%36.7; test 0.39), short taraf 0.88 (%21.0; half2 −0.57, test 1.62). Coinler BTC 1.34, ETH 1.23, SOL 1.40.
Aritmetik yıllık: fiyat +57.5, funding +0.1, maliyet −2.1, net +55.5 puan. BTC betası −0.06. Taker gidiş-dönüş 20 bps: Sharpe 1.66; 40 bps: 1.46.
Ortak bahis: pozisyonlu günlerin %23'ünde üç coin aynı yönde; bu günlerde BTC betası +0.75 (üçü long) / −0.89 (üçü short).
