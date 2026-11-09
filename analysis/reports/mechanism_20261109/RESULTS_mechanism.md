# F1'in mekanizması, 3 soru — sonuç (2026-11-09; görülmüş veri)

Plan: [PLAN_mechanism.md](PLAN_mechanism.md) (commit ca0debe0, sonuçlardan önce). Araç `tools/crowd_mechanism.py`, testler `tests/test_crowd_mechanism.py` (7 test), ham `raw/crowd_mechanism.json`. Tablolar ham JSON'dan üretildi.

**Düzeltme:** ilk koşuda `oi_72h_z` içindeki sonsuz değerler (veride sıfır OI kaydı) S2'de OI satırını bozdu; sonsuzlar eksik sayıldı ve aynı tohumlarla yeniden çalıştırıldı. Plan değişmedi.

Kontrol: F1 = `research_core.crowd(0.75)`, en büyük günlük fark 0.0. F1: Sharpe 1.8, half1 / half2 / test 2.56 / 0.87 / 1.64, yıllık %66.3, DD -22.1.

## S1 Kalabalık verisinin bağımsız katkısı

| kontrol | Sharpe | half1 / half2 / test | yıllık | DD | F1 ile korelasyon | aktif gün |
|---|---|---|---|---|---|---|
| MOM24 | -0.05 | -0.08 / -0.52 / 0.85 | %-9.3 | -65.5 | 0.387 | 0.501 |
| MOM72 | 0.32 | 0.54 / -0.02 / 0.41 | %4.9 | -40.2 | 0.548 | 0.505 |
| TREND_SMA | 0.43 | 0.4 / 0.13 / 1.14 | %9.6 | -50.6 | 0.237 | 0.501 |
| PRICE_PROXY | 0.66 | 1.28 / -0.31 / 0.77 | %19.5 | -45.8 | 0.694 | 0.464 |

F1 aktif gün payı 0.549. PRICE_PROXY'nin girdisi fiyat, eğitim hedefi kalabalık; saf fiyat kontrolü MOM24 / MOM72 / TREND_SMA.

Yayılma regresyonu (F1 = a + dört kontrol, Newey-West 10):

| dönem | alfa (yıllık %) | t | R² | PRICE_PROXY beta |
|---|---|---|---|---|
| all | 41.7 | 3.83 | 0.498 | 0.59 |
| half1 | 53.7 | 2.66 | 0.554 | 0.67 |
| half2 | 23.5 | 1.48 | 0.303 | 0.29 |
| test | 31.8 | 1.99 | 0.741 | 0.76 |

Kural sonucu (bağımsız katkı): **True**. F1 − en iyi kontrol (PRICE_PROXY) Sharpe farkı +1.136, %90 aralık [0.557, 1.678].

Plasebo (epizot takvimi sabit, yönler aynı SMA rejimi × 24 s getiri hücresinde karıştırılıyor, 300 çekiliş): ortalama 0.41, %95 1.11, en yüksek 1.46, F1'e ulaşan pay 0.0. Takvim hâlâ kalabalıktan gelir; bu test yalnız yön bilgisini ölçer.

## S2 Büyük kazançların anatomisi (betimleyici, kural türetilmedi)

Aktif gün 1454. En iyi 20 gün net kârın %63.4'i, 46 farklı epizot. %5 grubu 73 gün. p: rastgele aktif gün çekilişi; `*` = aynı grupta BH q = 0.20.

| özellik | tüm aktif | en iyi 20 | en kötü 20 | en iyi %5 | en kötü %5 |
|---|---|---|---|---|---|
| n_active | 1.912 | 2.65 (p 0.0*) | 2.2 (p 0.123*) | 2.548 (p 0.0*) | 2.397 (p 0.0*) |
| all_same_side | 0.232 | 0.7 (p 0.0*) | 0.35 (p 0.264) | 0.603 (p 0.0*) | 0.452 (p 0.0*) |
| abs_z | 1.336 | 1.45 (p 0.2255) | 1.333 (p 0.9735) | 1.38 (p 0.373) | 1.37 (p 0.5145) |
| age | 6.014 | 6.417 (p 0.7465) | 4.8 (p 0.318) | 5.397 (p 0.3325) | 5.461 (p 0.382) |
| pile | 0.134 | 0.205 (p 0.446) | 0.08 (p 0.592) | 0.108 (p 0.5905) | 0.118 (p 0.755) |
| r24 | 0.009 | 0.037 (p 0.0*) | 0.043 (p 0.0005*) | 0.023 (p 0.0*) | 0.022 (p 0.002*) |
| r72 | 0.031 | 0.077 (p 0.0*) | 0.092 (p 0.0*) | 0.059 (p 0.0*) | 0.057 (p 0.0*) |
| tsmom | 0.423 | 0.733 (p 0.0145*) | 0.821 (p 0.002*) | 0.622 (p 0.004*) | 0.57 (p 0.0265*) |
| funding | 0.232 | 0.849 (p 0.0205*) | 0.601 (p 0.123*) | 0.438 (p 0.1145) | 0.234 (p 0.9775) |
| oi | 0.099 | -0.018 (p 0.59) | -0.399 (p 0.017*) | 0.126 (p 0.822) | -0.033 (p 0.239) |
| rv | 0.953 | 1.089 (p 0.048*) | 1.184 (p 0.0025*) | 1.008 (p 0.1395) | 1.058 (p 0.0035*) |
| volume | 0.079 | 1.055 (p 0.0005*) | 0.574 (p 0.0505*) | 0.497 (p 0.002*) | 0.321 (p 0.065*) |
| taker | -0.002 | 0.108 (p 0.302) | 0.299 (p 0.005*) | 0.011 (p 0.8305) | 0.076 (p 0.1675) |

En iyi 20 gün:

| gün | net % | BTC % | coinler | yön | epizot yaşı |
|---|---|---|---|---|---|
| 2022-11-09 | 24.06 | -14.18 | BTC SOL | S S | 1 2 |
| 2026-02-05 | 13.21 | -14.04 | BTC ETH SOL | S S S | 1 2 1 |
| 2026-01-31 | 10.11 | -6.54 | BTC ETH SOL | S S S | 2 1 2 |
| 2023-01-14 | 8.79 | 5.21 | BTC ETH SOL | L L L | 5 10 15 |
| 2023-10-23 | 8.35 | 10.31 | BTC ETH SOL | L L L | 7 2 7 |
| 2026-06-02 | 7.99 | -6.53 | BTC ETH SOL | S S S | 1 7 8 |
| 2022-11-08 | 7.76 | -9.94 | SOL | S | 1 |
| 2022-08-19 | 7.31 | -10.18 | BTC SOL | S S | 3 3 |
| 2023-01-20 | 7.26 | 7.56 | BTC ETH SOL | L L L | 11 3 21 |
| 2022-05-09 | 6.76 | -11.68 | BTC ETH | S S | 10 10 |
| 2024-07-15 | 6.59 | 6.44 | BTC ETH SOL | L L L | 1 2 1 |
| 2023-07-13 | 6.56 | 3.53 | BTC SOL | L L | 2 11 |
| 2025-05-08 | 6.49 | 6.43 | BTC ETH SOL | L L L | 27 30 28 |
| 2022-09-18 | 6.44 | -3.47 | BTC ETH SOL | S S S | 4 4 4 |
| 2026-06-05 | 6.32 | -4.43 | BTC ETH SOL | S S S | 4 10 11 |
| 2024-11-11 | 6.05 | 10.35 | BTC ETH SOL | L L L | 5 4 5 |
| 2025-11-21 | 6.01 | -1.74 | BTC ETH SOL | S S S | 10 8 23 |
| 2024-08-05 | 5.91 | -7.12 | BTC ETH | S S | 2 4 |
| 2023-10-01 | 5.72 | 3.82 | BTC ETH SOL | L L L | 2 2 2 |
| 2025-11-04 | 5.41 | -4.78 | BTC ETH SOL | S S S | 5 6 6 |

## S3 Kalabalığın geleceği

Mekanik pay (Δz varyansında 90 günlük pencere kayması): 24 s {'BTC': 0.004, 'ETH': 0.002, 'SOL': 0.003}, 72 s {'BTC': 0.013, 'ETH': 0.007, 'SOL': 0.009}.

OOS R² (M0 = değişim yok):

| ufuk | dönem | M1 devam | M2 ortalamaya dönüş | M3 fiyat | M4 kalabalık + fiyat | M5 + OI, funding, taker, hacim, büyük hesap |
|---|---|---|---|---|---|---|
| 24 s | havuz | -1.4417 | 0.0721 | 0.0867 | 0.1069 | 0.0949 |
| 24 s | test öncesi | -1.4675 | 0.0712 | 0.0873 | 0.1069 | 0.0938 |
| 24 s | son 11 ay | -1.3384 | 0.0759 | 0.0845 | 0.1069 | 0.0992 |
| 24 s | M4 − en iyi (M3) | | | | +0.0202 | %90 aralık [0.0101, 0.0291] |
| 72 s | havuz | -1.5293 | 0.1355 | 0.1265 | 0.1666 | 0.1484 |
| 72 s | test öncesi | -1.5035 | 0.131 | 0.1244 | 0.1627 | 0.1425 |
| 72 s | son 11 ay | -1.6271 | 0.1525 | 0.1346 | 0.1817 | 0.1709 |
| 72 s | M4 − en iyi (M2) | | | | +0.0311 | %90 aralık [0.0134, 0.0492] |

Kapı (24 s): **True**.

PnL aşaması (epizot başında tahmini yığılma, kendi önceki 365 gün medyanına göre):

| grup | n | kontra 24 s bps | t |
|---|---|---|---|
| high | 496 | 9.6 | 0.55 |
| low | 1424 | 28.7 | 2.52 |

`high` epizotları: Sharpe 1.2, half1 / half2 / test 2.01 / 0.21 / -0.02, yıllık %27.8, DD -16.2; F1'e kazanç -0.593, P(≤0) 0.975. PAPER-İZLEME: **False**. Gruplar dengesiz (kendi medyanı tüm günlerden, etiket epizot başından); yön sonuç görüldükten sonra ters çevrilmedi.

## Yorum

| | Bulgu | Etiket |
|---|---|---|
| S1 | Yalnız fiyatla aynı maruziyette kontroller F1'e yaklaşmıyor (MOM24 −0.05, MOM72 0.32, TREND_SMA 0.43). Fiyat kontrollerine göre alfa pozitif, plan kuralı geçti | KANIT (görülmüş veride); test ve half2 alfası zayıf t |
| S1 | F1 günlük getirisinin yaklaşık yarısı kalabalığın fiyat tepkisini taklit eden vekille ortak (R² 0.50, beta 0.59) | KANIT |
| S1 | Takvim sabitken yön karıştırılınca Sharpe ortalama 0.41, 300'ün hiçbiri 1.80 değil: yön bilgisi önemli | KANIT |
| S2 | Büyük kazanç günleri çoğunlukla üç coinin aynı yönde olduğu ve büyük piyasa hareketli günler; ama benzer koşullar büyük kayıp günlerinde de var. Kârı önceden ayıran özellik gösterilmedi | ZAYIF; çoklu test, 20 gün |
| S3 | Kalabalık ham oranının değişimi kısmen tahmin edilebiliyor (24 s R² ~0.11, 72 s ~0.17), son 11 ayda da benzer; ortalamaya dönüş ve fiyata tepkinin üstüne küçük ek var (+0.02 / +0.03) | KANIT (tahmin); ek kısım küçük |
| S3 | Tahmin edilen yığılma F1'i iyileştirmedi | KANIT (kural); karşı yön test edilmedi |

F1'i değiştirmeyi haklı çıkaran sonuç yok. Kontrol seti sınırlı (dört kontrol); F1 aynı veride seçildi; son 11 ay bağımsız değil.
