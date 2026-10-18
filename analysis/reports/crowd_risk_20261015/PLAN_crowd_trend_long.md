# CROWD + yalnız-long trend bacağı (boğa piyasasını yakalamak) — ön kayıt (2026-10-18, sonuçlardan önce)

Gerekçe (kullanıcı): CROWD yükseliş aylarında piyasanın çok gerisinde (son 3 ay piyasa +%34, CROWD +%5.7). Hipotez: düşüşlerde nakitte duran, yükselişte long
olan bir trend bacağı CROWD'un zayıf olduğu rejimi tamamlar. Motivasyon son 3 aydan geldi (görülmüş) → kanıt değil, forward adayı. Araç `tools/crowd_trend_long.py`.
TREND_LONG: BTC/ETH/SOL, coin başı 1/3; ağırlık = max(tsmom, 0) (7/14/28/56 gün getiri işaretlerinin ortalaması) × (%20 / 30 günlük yıllık oynaklık, en çok 2);
00:00 kararı, limit emir modeli. Varyant TREND_LONG_BIN: tsmom > 0 ise 1 × aynı oynaklık çarpanı, değilse 0.
Portföyler: CROWD + TREND_LONG ve CROWD + TREND_LONG_BIN, eşit risk (seçim oynaklığının tersi), M'nin seçim riskine ölçekli; ayrıca CROWD + K2C4 + TREND_LONG.
Kabul: seçim Sharpe ≥ M + 0.05, son 11 ay ≥ M, iki yarı M'den düşük değil, seçim DD M'den en çok 3 puan derin. Rapor: aylık getiri tablosu, yükseliş / düşüş aylarında
ortalama, son 3 ay.
