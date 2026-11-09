# Kalabalığın davranışı, 3 soru — sonuç (2026-11-09; görülmüş veri)

Plan: [PLAN_crowd_behavior.md](PLAN_crowd_behavior.md) (commit cecfd600). Araç `tools/crowd_behavior.py`, formül testleri `tests/test_crowd_behavior.py` (5 test). Ham: `raw/crowd_behavior_stage1.json` (seçim, commit fde7152f), `raw/crowd_behavior_final.json`.

| kural | Sharpe | half1 / half2 / test | yıllık | DD | işlem | F1'e kazanç | P(≤0) | PAPER-İZLEME |
|---|---|---|---|---|---|---|---|---|
| **F1** | **1.80** | 2.56 / 0.87 / 1.64 | %66.3 | −%22.1 | 575 | — | — | — |
| Q1 WAIT (ilk çözülmeyi bekle) | 1.17 | 1.85 / 0.42 / 0.79 | %28.1 | −%20.5 | 349 | −0.624 | 0.995 | hayır |
| Q2 `own` epizotları | 1.79 | 2.57 / 0.86 / 1.53 | %63.5 | −%18.9 | 546 | −0.007 | 0.53 | hayır |
| Q3 `with` epizotları | 0.92 | 1.44 / 0.48 / 0.20 | %12.0 | −%13.3 | 158 | −0.875 | 0.98 | hayır |

**Hüküm (plan kuralı):** 0 / 3.

Olgular (kontra yönde sonraki 24 s, brüt bps; n):
| soru | grup | seçim | half1 | half2 | test | tüm dönem |
|---|---|---|---|---|---|---|
| Q1 | erken (çözülme öncesi) | +40.1 | +58.7 | +20.2 | +49.2 | +41.8 (n 1041, t 3.00) |
| Q1 | geç (çözülme sonrası) | +28.9 | +46.1 | +10.4 | +15.1 | +26.2 (n 1739, t 2.27) |
| Q2 | own | +32.0 | +48.3 | +16.2 | +27.5 | +31.1 (n 2415) |
| Q2 | price | −6.0 | −32.0 | −4.5 | +28.3 | +4.0 (n 161) |
| Q3 | with | +47.3 | +53.7 | +38.8 | +11.7 | +40.8 (n 642) |
| Q3 | against | +28.8 | +49.9 | +7.6 | +32.0 | +29.4 (n 2138) |

**Q1:** aşırılık anında girmek, çözülmeyi beklemekten iyi. Erken günler dört dönemin dördünde geç günlerin üstünde; WAIT kuralı F1'den açıkça kötü. Fark (15.6 bps) tek başına istatistiksel eşiğin altında, tutarlılığı anlamlı.

**Q2 tasarım hatası:** "fiyat dışı yığılma" etiketi epizot başında verildi. O gün z24 zaten eşiği yukarı geçtiği için dz neredeyse her zaman z ile aynı işarette; gruplar 2415 / 161 çıktı (plandaki güç hesabı ~1400 varsayıyordu). Bu tanım soruyu ayıramıyor: Q2 **cevaplanmadı**, "etki yok" sonucu çıkarılamaz.

**Q3:** seçimde `with` önde, testte tersine dönüyor; tutarlı bir ayrım yok.

Sınırlar: veri görüldü; F1 aynı veride seçildiği için kıyas varyant aleyhine eğilimli.
