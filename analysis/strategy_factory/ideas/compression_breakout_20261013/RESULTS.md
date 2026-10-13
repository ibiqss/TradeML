# Sıkışmadan kırılım + trend sürme — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (commit 60a3deae, sonuçtan önce). Araç `tools/compression_breakout.py`; ham compression_breakout.json.
İşlem başı %1 risk, coin başına en çok 2x notional, 10 bps/taraf + funding, ortak cüzdan, bileşik.

Seçilen (2022-03 → 2025-11, plato): N = 20 gün, sıkışma filtresi açık, iz süren stop 3 × ATR, OI teyidi açık.

| dönem | toplam % | Sharpe | maks DD % | işlem | kazanma | ort. kazanç / kayıp % |
|---|---:|---:|---:|---:|---:|---|
| seçim 2022-03 → 2025-11 | +58.8 | 1.18 | −11.3 | 43 | %47 | +34.6 / −9.0 |
| **test: son 11 ay** | **0.0** | 0.03 | −6.7 | 14 | %29 | +20.7 / −6.6 |
| son 3 ay | +0.9 | 0.60 | −2.5 | 3 | %33 | |
Yıllar: 2022 +6.3, 2023 +43.7, 2024 +2.3, 2025 +1.2, 2026 +0.3.
36 noktanın son 11 ay testi: medyan +5.2%, %92'si pozitif, en kötü −4.3%, en iyi +16.9%.
Son 11 ay karşılaştırma: al-tut (BTC/ETH/SOL eşit) −32.8%, TREND_LONG +2.8%.

Bugünkü seviyeler (2026-10-10 kapanışı, 20 günlük aralık): BTC 82 941 (aralık 80 345 – 87 385), ETH 2 505 (2 405 – 2 807),
SOL 110.0 (105.6 – 125.0). Sıkışma oranı 0.73 / 0.76 / 0.75 (filtre sağlanıyor); OI 3g −3.6 / −2.3 / −0.9% (teyit şu an yok).
Veri sonunda açık pozisyon yok.
