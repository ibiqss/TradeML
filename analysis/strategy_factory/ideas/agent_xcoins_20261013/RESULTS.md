# Kalabalık-karşıtı kural başka coinlerde — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (sonuçtan önce yazıldı, değişmedi). Kural değişmedi (CROWD_MA200; ikincil TOP_FOLLOW).
Veri: `data/snapshots/xcoins_20261013/` (`tools/agent_xcoins_download.py`; manifest.json: kaynaklar, satır, ilk/son, sha256, boşluklar).
Araç: `tools/agent_xcoins_study.py`; ham çıktı `run/xcoins_study.json`.

## Veri kapsamı (XRP/BNB/DOGE/ADA/LINK, hepsi aynı)
- 1h kline 2022-01-01 → 2026-10-10 23:00, 41 856 saat, eksik yok. XRP: Vision 2022-02 arşivinde 26.02–02.03 arası 120 saat yoktu → fapi REST ile dolduruldu (`source` kolonu).
- metrics_5m 502 138–139 satır; `count_long_short_ratio` 2022-01-01 → 2022-01-19 boş (BTC/ETH/SOL'da da aynı) → z ilk değer 2022-02-18 13:00.
  2024-02-16 13:30 → 2024-02-17 arası 10.5 saatlik boşluk (2h eskime sınırıyla düz). ~133 eksik 5 dk slot.
- Funding 5 232 satır (8 saatlik), 2026-10-10 16:00'a kadar.

## Doğrulama
Benim kodum BTC/ETH/SOL CROWD_MA200'ü `crowd_basket.daily_book` ile birebir verdi (maks günlük fark 3e-17): seçim +363.9%, test +51.4%.

## CROWD_MA200 (toplam % / Sharpe / maks DD % / işlem; tek coin tam boyut ±1)
| | seçim 2022-03 → 2025-10 | test 2025-11 → 2026-10-11 | son 3 ay |
|---|---|---|---|
| XRP | −28.5 / 0.12 / −75.2 / 162 | +12.8 / 0.50 / −36.9 / 39 | −33.5 |
| BNB | +4.7 / 0.23 / −49.1 / 147 | −2.0 / 0.09 / −28.3 / 37 | +7.4 |
| DOGE | +295.1 / 0.91 / −56.7 / 175 | +23.8 / 0.73 / −28.8 / 44 | −12.0 |
| ADA | +131.4 / 0.69 / −54.3 / 196 | +35.4 / 0.94 / −31.1 / 44 | −1.2 |
| LINK | −41.6 / 0.05 / −83.2 / 158 | +55.6 / 1.38 / −26.2 / 41 | +38.5 |
| **5 coin (±1/5)** | +85.7 / 0.69 / −38.3 | +30.5 / 1.28 / −15.9 | −1.0 |
| 3 coin BTC/ETH/SOL (±1/3) | +363.9 / 1.42 / −25.3 | +51.4 / 1.41 / −17.8 | +2.7 |
| 8 coin (±1/8) | +177.6 / 1.17 / −29.5 | +40.2 / 1.69 / −11.2 | +0.6 |

5-coin yıllar: 2022 +10, 2023 +14, 2024 +55, 2025 −4 (seçim); test 2025 −12, 2026 +48. DOGE'un seçim getirisinin çoğu 2024 (+262%).
Korelasyon 5-coin vs 3-coin (günlük): seçim 0.34, test 0.26, son 3 ay 0.41. 8 coin: testte Sharpe/DD daha iyi, seçimde ikisi de daha kötü.

## Önceden yazılı karar: **DOES NOT GENERALISE**
1. ≥4/5 coin seçimde pozitif → **3/5** (XRP, LINK negatif) — sağlanmadı.
2. 5-coin seçim Sharpe ≥ 0.7 → **0.69** — sınırda, sağlanmadı.
3. 5-coin test pozitif → +30.5% — sağlandı.

## TOP_FOLLOW (ikincil, karar yok)
5 coin: seçim +50.8 / 0.56 / −37.2, test −14.5 / −0.86, son 3 ay +5.6. 3 coin: +22.9 / 0.37, test +23.5 / 0.94.
ADA ve LINK her iki dönemde negatif; yeni coinlerde testte çalışmadı.

## Yorum / uyarılar
- Etki tamamen yok değil (5-coin seçimde pozitif, testte +30%, 3-coin'le düşük korelasyon), ama BTC/ETH/SOL'daki gücüyle aynı değil ve coin bazında dağınık.
- Kalabalık oranı sinyali alt-coinlerde (özellikle XRP: 2023 SEC rallisi, LINK) büyük ters trendlerde ağır kayıp veriyor; tek coin DD'leri −50…−83%.
- 8 coin testte daha iyi görünüyor (Sharpe 1.69, DD −11%), ama bu tek 11 aylık pencere ve seçimde 3 coin'den kötü; eklemek için seçim kanıtı yok.
- Koşul 2 eşiğin 0.01 altında; sonuç eşik seçimine duyarlı. Coinler arası aynı z/eşik; coin seçimi (likit 5 coin) önceden sabitlendi.
