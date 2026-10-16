# "Tutarlı coinleri seç" ileriye dönük testi — sonuç (2026-10-16)

Plan: `PLAN_consistent_coins.md` (commit 841d4974). JSON: `consistent/crowd_consistent.json`. 20 ciddi alt, taker, eşit ağırlık.
TUTARLI = geçmişteki her tam yılda Sharpe > 0 ve tüm geçmiş Sharpe ≥ 0.5; yalnız seçim yılından önceki veriyle.

| sinyal | yıl | TUTARLI coinler | TUTARLI Sharpe / toplam | EN İYİ | TÜMÜ | geçmiş→gelecek sıra korelasyonu |
|---|---|---|---|---|---|---|
| OWN | 2024 | BNB ADA ZEC LINK AVAX AAVE BCH NEAR DOT | 0.73 / +%18 | 0.73 / +%18 | 0.56 / +%12 | 0.25 |
| OWN | 2025 | ADA ZEC BCH NEAR DOT | 1.53 / +%65 | 1.17 / +%45 | 0.87 / +%22 | −0.05 |
| OWN | 2026 | ZEC BCH NEAR DOT | 0.50 / +%9 | −0.22 / −%9 | 0.47 / +%6 | −0.01 |
| BTC | 2024 | 9 coin | 0.62 / +%19 | 0.66 / +%22 | 0.79 / +%27 | −0.07 |
| BTC | 2025 | 8 coin | −0.59 / −%40 | −0.71 / −%46 | −0.57 / −%35 | −0.36 |
| BTC | 2026 | BNB | 1.03 / +%28 | 0.63 / +%17 | 0.86 / +%28 | −0.32 |

Birleşik 2024–2026: OWN TUTARLI Sharpe 1.00 vs TÜMÜ 0.66 (3/3 yılda ≥ TÜMÜ), rastgele aynı sayıda coin p = 0.175 → kural (p ≤ 0.10)
GEÇMEDİ. BTC sinyalinde TUTARLI 0.18 vs TÜMÜ 0.29, p 0.69 → işe yaramıyor (2025'te altcoinlerde BTC sinyali −%35..−46).

Hüküm: tutarlılık seçimi ileriyi kanıtlanabilir biçimde göstermiyor. Sıra korelasyonu her yılda ~0 ya da negatif (coin performansı
kalıcı değil). OWN sinyalindeki 3/3 üstünlük ve 1.00 Sharpe şans sınırında (p 0.175); çekirdeğin (P3 ~1.5) altında.
