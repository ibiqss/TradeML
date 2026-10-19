# Likidasyonun diğer bacaklara katkısı — ön kayıt (2026-10-19, sonuçlardan önce)

Kullanıcı: "CROWD'a katkısı yok da trende falan kesin olur; ölçmeden konuşma; likidasyon her yerde yok." Soru tek başına anlamlılık değil, portföy katkısı.
Araç `tools/liquidation_sleeves.py`. Dönemler `PLAN_liquidations.md` ile aynı (KURMA 2025-06-28 → 2026-02-28, TEST 2026-03-01 → 2026-10-14).
Gerçek ücret profili (USDT + BNB). Bacak günlük getirileri: CROWD-F1 (sunucudaki), K2C4, TREND_LONG (sunucudaki tanım), C1 ve C1a.
C1 / C1a günlük MTM: işlem başı coin başı 1/3 notional, olay barından sonraki açılışta giriş, 24 s tutma, saatlik getirilerle, taker 5.5 bps/taraf + funding.

## S1 — C1 / C1a bacak olarak eklenince
Eşit risk ağırlıkları (KURMA oynaklığının tersi), toplam risk temel portföyün KURMA riskine eşitlenir. Karşılaştırmalar:
TREND_LONG vs TREND_LONG + C1; K2C4 vs K2C4 + C1; CROWD-F1 + K2C4 + TREND_LONG vs aynısı + C1 (C1a için aynı üçü).
Kabul: eklenmiş portföy Sharpe ≥ temel + 0.05 hem KURMA hem TEST.

## S2 — trend içinde sıkışma (TREND_LONG × likidasyon)
TREND_LONG coin ağırlığı > 0 iken son 24 saatte o coin'de short tasfiye olayı (LQ1b short tarafı: saatlik short tasfiye > önceki 720 saatin %99'u ve ≥ +1.5σ saat
getirisi) varsa o günün 00:00 kararında ağırlık × 1.5, yoksa × 1. Risk eşitli TREND_LONG ile karşılaştırma. Kabul: Sharpe ≥ TREND_LONG + 0.05 hem KURMA
hem TEST. Kabul edilenler yalnız paper adayıdır (16 ay).
