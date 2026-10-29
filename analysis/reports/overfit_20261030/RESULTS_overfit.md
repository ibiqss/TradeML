# CROWD-F1 / K2C4: ne kadarı seçim şansı? — sonuç (2026-10-30)

Araç `tools/overfit_audit.py`; ham `overfit_audit.json`. Fonksiyonlar `tools/research_core.py` (psr, dsr, min_trl, pbo_cscv, cpcv_select),
formüller `pypbo` ile birebir doğrulandı (`tests/test_overfitting.py`). Dönem 2022-03 → 2026-10-14, gerçek ücret (REAL_USDT_BNB).

## 1. Deneme dağılımı (kendi çalışmalarımızdan)
Kayıtlı 66 günlük sinyal adayının (opsiyon, makro, newdata3, balina, haftalık kesit) seçim Sharpe'ı: ortalama 0.02, standart sapma 0.53.
Yani denediklerimizin tipik olanı sıfır edge. Gerçek kalitesi sıfır olan N denemenin en iyisinin beklenen Sharpe'ı:
N = 20 → 1.00, 50 → 1.20, 100 → 1.33, 300 → 1.52.

## 2. Deflated Sharpe (gerçek Sharpe'ın "en şanslı sahte"yi geçme olasılığı)
| | Sharpe | çarpıklık / basıklık | DSR N=20 | N=50 | N=100 | N=300 | yıllık 2022 / 23 / 24 / 25 / 26 |
|---|---|---|---|---|---|---|---|
| CROWD-F1 | 1.80 | 3.1 / 37 | 0.97 | 0.93 | 0.87 | 0.75 | 2.19 / 3.12 / 1.48 / 0.72 / 1.35 |
| K2C4 | 1.50 | 2.2 / 79 | 0.86 | 0.75 | 0.64 | 0.48 | 2.24 / 1.52 / 1.03 / 1.55 / 1.71 |
| CROWD-F1 + K2C4 | 2.18 | 4.5 / 81 | 1.00 | 0.99 | 0.98 | 0.95 | 2.76 / 3.50 / 1.73 / 1.62 / 1.80 |

Projenin toplam deneme sayısı gerçekçi olarak ≥ 100: CROWD-F1'in gerçek olma olasılığı ~%85–90, K2C4 yazı-tura ile ~%65 arası; ikisinin birleşimi
çeşitlenme sayesinde ~%95–98. Uyarı: portföy ağırlıkları ve K2C4'ün kuralları seçim döneminin bir kısmında belirlendi (iyimser yön).

## 3. F1 eşiği (0.75) aşırı uyum mu?
Eşikler 0.25 … 1.50 (tüm dönem Sharpe 1.56 / 1.56 / **1.80** / 1.48 / 1.49 / 0.97).
- PBO (CSCV, S = 16, 12 870 bölme): **0.28**. Eğitimde en iyi eşiğin testte medyanın altında kalma olasılığı ~%28; düşük-orta.
- CPCV (10 kat, 2 test katı, 45 bölme): eğitim katlarında 45 bölmenin **45'inde 0.75 seçildi**, dışı-örnek yol Sharpe'ı 1.80. Seçim istikrarlı.
Okuma: 0.75 tesadüfi bir tepe değil, ama komşu eşikler (0.5, 1.0) 1.5 civarında; gerçekçi beklenti 1.5 civarı.

## 4. Paper'ın karar verebilmesi için gereken süre (portföy momentleriyle, %95 güven, gerçek Sharpe > 0)
| gerçek Sharpe | 2.0 | 1.5 | 1.0 | 0.7 | 0.5 |
|---|---|---|---|---|---|
| gereken gün | 185 | 338 | 808 | 1 735 | 3 536 |

Gerçekçi beklenti (indirimli Sharpe ~1.0–1.5) ile paper'ın stratejiyi **istatistiksel olarak kanıtlaması 1–2 yıl** sürer. 15 gün ya da 3 ay kanıt
üretmez. Kısa vadede yapılabilecek tek dürüst karar "geçmişle çelişiyor mu?" sorusudur: örneğin geçmişin en kötü düşüşünü (−%22) ya da en uzun su
altı süresini (277 gün) belirgin aşan bir kayıp.
