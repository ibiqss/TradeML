# newdata2 kaynakları tek başına bacak olarak — sonuç (2026-11-25)

Plan: [PLAN_newdata2_standalone.md](PLAN_newdata2_standalone.md) (commit bda857bf, bu kurallar koşulmadan). Araç `tools/newdata2_standalone.py`,
testler `tests/test_newdata2_standalone.py` (3/3). Ham: `raw/newdata2_standalone.json`, `raw/daily.parquet`. Defter `ND2_*_E1`
(`PARTIAL_DATA_SEEN`). BTC/ETH/SOL, coin başı 1/3, e = 1.0, taker + gerçek funding.

## Hüküm: 0 / 9 — hepsi RED (en iyi BH q 0.975)

| değişken (yön) | Sharpe | seçim | test | 2024+ | e 0.5 / 1.0 / 1.5 (seçim) | F1 korel. | pozisyonda | yıllar |
|---|---|---|---|---|---|---|---|---|
| CFTC_LEV (karşıt) | 0.38 | 0.58 | −0.53 | 0.46 | 0.58 / 0.58 / 0.56 | −0.11 | %100 | −1.1 / 2.3 / 1.3 / 0.0 / 0.0 |
| CFTC_AM (takip) | 0.28 | 0.57 | −1.21 | 0.22 | 0.60 / 0.57 / 0.58 | −0.14 | %99 | −1.5 / 2.3 / 1.2 / −0.3 / −0.8 |
| OC_FEES (takip) | −0.08 | 0.19 | −1.31 | −0.70 | −0.19 / 0.19 / 0.25 | −0.14 | %27 | 0.5 / 0.3 / 0.3 / −0.4 / −1.8 |
| OC_ADDR (takip) | −0.19 | −0.09 | −0.68 | −0.73 | | −0.14 | %34 | |
| OC_TX (takip) | −0.32 | −0.48 | 0.60 | 0.04 | | −0.10 | %38 | |
| CM_OI (karşıt) | −0.45 | −0.45 | −0.46 | −0.01 | | 0.31 | %26 | |
| CM_TAKER (takip) | −0.62 | −0.56 | −1.09 | −0.33 | | 0.02 | %11 | |
| HL_FUND (karşıt) | −0.87 | −1.12 | −0.09 | −0.47 | −1.31 / −1.12 / −0.86 | −0.22 | %19 | 2023'ten beri her yıl eksi |
| HL_SPREAD (karşıt) | −1.17 | −1.18 | −1.17 | −0.92 | −1.49 / −1.18 / −1.48 | −0.15 | %18 | 2023'ten beri her yıl eksi |

## Okuma
- **CFTC iki değişkeni** neredeyse her gün pozisyonda: 90 günlük z haftalık seride çoğu gün ±1'in dışında. Pratikte bu, yavaş bir yön rejimi.
  2023–24'te iyi (Sharpe 2.3 / 1.2–1.3), son 11 ayda eksi. Fed likiditesiyle aynı hikâye: kripto boğasının yönünü taşımış, 2025 sonrası taşımıyor.
- **Zincir üstü** (ücret / işlem / adres) yön söylemiyor. OC_FEES'in F1 boyutundaki kabulü, kendi başına yön bilgisi olduğu anlamına gelmiyor.
- **COIN-M** OI ve taker akışı gürültü. CM_OI F1 ile 0.31 korelasyonlu, aynı kalabalık bilgisi.
- **Hyperliquid funding'e karşıt gitmek düzenli olarak kaybettiriyor** (2023'ten beri her yıl, üç eşikte de). Ters yönün, yani HL
  kalabalığını takip etmenin pozitif olması beklenir. Ama bu, sonucu gördükten sonra yön seçmek olur; maliyet de ters yönde iki kat
  çalıştığından kabaca seçim Sharpe'ı ~+0.5 civarı kalır. Ayrı ön kayıt ve ileri veri olmadan iddia edilmez.
