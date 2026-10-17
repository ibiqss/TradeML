# CROWD + trend + K2/C4 + C3 portföyü (eşit risk) — ön kayıt (2026-10-18, sonuçlardan önce)

Soru: bağımsız alfa olmasa da CROWD ile düşük korelasyonlu bacaklar portföy Sharpe'ını artırır mı? Araç `tools/portfolio_sleeves.py`.
Bacaklar (günlük net getiri, BTC/ETH/SOL):
- CROWD = M (P3 CROWD_MA200 limit emirli).
- TREND = TSMOM: ağırlık = tsmom (7/14/28/56 gün getiri işaretlerinin ortalaması, −1…1) × (%20 / 30 günlük gerçekleşen yıllık oynaklık, en çok 2),
  coin başı 1/3, 00:00 kararı, limit emir modeli.
- K2C4 = `tools/k2c4_core` (tek karar üreticisi + yürütme: yapısal stop, K2 168 s, C4 72 s, 20 bps gidiş-dönüş, funding), işlem başı %25 sermaye,
  günlük MTM (`k2c4_reeval.daily_mtm`).
- C3 = günlük spot–perp taker akış ayrışması (C3D_flow_N24, 1 gün tut, `tools/spot_whales_c3.py`).
Ağırlıklar optimize EDİLMEZ: her bacak seçim dönemi oynaklığının tersiyle (eşit risk); portföy M'nin seçim oynaklığına ölçeklenir.
Portföyler: CROWD+TREND, CROWD+K2C4, CROWD+C3, CROWD+TREND+K2C4, CROWD+TREND+K2C4+C3.
Kabul (her biri): seçim Sharpe ≥ M + 0.10, son 11 ay Sharpe ≥ M, seçimin iki yarısında M'nin o yarıdaki değerinden düşük değil, seçim DD M'den en çok 3 puan
derin. Rapor: bacakların tek tek Sharpe'ı, seçim dönemi korelasyon matrisi, yıllık Sharpe.
