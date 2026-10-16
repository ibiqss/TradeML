# Altcoinler bilgi mi katıyor, BTC'nin yansıması mı? — betimleyici ayrıştırma (2026-10-16, post-hoc)

Araç `tools/crowd_alt_beta.py`; JSON `alt_beta/crowd_alt_beta.json`. Görülmüş tarih; seçim/kabul için kullanılmadı.

## (a) Altcoin işlemi — BTC'nin CROWD kitabına ve BTC fiyatına regresyon (günlük, Newey-West)
| kitap | alpha (yıllık) | alpha t | BTC-CROWD betası | R² |
|---|---|---|---|---|
| BTC sinyaliyle alt sepeti | +%8 | 0.57 | 1.19 | 0.63 |
| tek tek BTC sinyali (20 coin) | −65 … +30 % | hepsi |t| < 1.7 | 0.80 … 1.67 | 0.21 … 0.55 |
| kendi sinyaliyle alt sepeti | +%12 | 1.11 | 0.19 | 0.05 |

BTC sinyaliyle altcoin işlemi = BTC'nin CROWD işleminin ~1.2 kat kaldıraçlı, gürültülü kopyası; kendine ait alpha yok.
Kendi sinyali BTC'den bağımsız (R² 0.05) ama zayıf ve gürültülü (yalnız ZEC t 2.27; 20 denemede beklenir).

## (b) Yaygınlık — altcoin kalabalığı bilgi mi?
- Altcoin z24'lerinin BTC z24 ile ortalama korelasyonu 0.10 → altcoin kalabalığı BTC kalabalığının yankısı değil.
- Altcoin long/short aşırılık payının çekirdek coinlerin kendi z24'üyle korelasyonu: BTC 0.27, ETH 0.47, SOL 0.39.
- ARTIK yaygınlık (her alt z24'ünden 90 günlük kayan regresyonla BTC z24 etkisi çıkarıldı, sonra aynı 0.5/1/1.5 çarpanı):

| | seçim Sharpe / DD | son 11 ay Sharpe | yıllık 2022 / 23 / 24 / 25 / 26 |
|---|---|---|---|
| M (çekirdek) | 1.56 / −22.8 | 1.55 | 1.63 / 2.85 / 1.24 / 0.60 / 1.47 |
| ham alt yaygınlığı (1B-ALT) | 1.47 / −32.8 | 2.16 | 1.24 / 2.82 / 1.12 / 0.74 / 2.15 |
| **artık alt yaygınlığı** | **1.60 / −25.9** | **2.14** | 1.86 / 2.17 / 1.64 / 0.62 / 2.15 |

Okuma: yaygınlıktaki bilgi BTC'den gelmiyor; BTC etkisi çıkarılınca seçim dönemi de M'nin üstüne çıkıyor ve DD daha sığ. Ön kayıtlı
1B kuralını sağlayan sayılar, ama bu varyant sonuçlar görüldükten sonra tasarlandı → kanıt değil, paper bacağı adayı.
