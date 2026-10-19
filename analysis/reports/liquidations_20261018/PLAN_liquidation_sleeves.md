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

## Ek (2026-10-19, S1/S2 sonuçları görüldükten sonra, T1–T3 sonuçlarından önce): likidasyon doğrudan trend bacağında
Kullanıcı: "İlla C1 değil, likidasyon da eklenebilir." TREND_LONG coin ağırlığı > 0 iken, 00:00 kararında çarpan (olaylar LQ1b tanımı, olay barları d−24h … d−1h):
- T1: son 24 s'te long tasfiye olayı (LL > %99 ve ≤ −1.5σ) → × 0.5 (trend kırılgan; LQ1b'de kaskad sonrası düşüş sürdü), yoksa × 1.
- T2: T1 + S2 birlikte (long tasfiyesi → × 0.5; short sıkışması → × 1.5; ikisi birden → × 1).
- T3: önceki 72 saatte short tasfiye payı LS / (LL + LS) ≥ 0.6 → × 1.5, ≤ 0.4 → × 0.5, arası × 1.
Kabul S2 ile aynı (risk eşitli TREND_LONG'a göre Sharpe ≥ + 0.05 KURMA ve TEST). Kabul edilenler için CROWD-F1 + K2C4 + trend portföyü ayrıca raporlanır.

## Ek 2 (2026-10-19, CROWD'dan bağımsız likidasyon bacakları; sonuçlardan önce)
Kullanıcı: "CROWD'la örtüşmeyen, farklı korelasyonlu olanlar lazım." C1'in CROWD-F1 korelasyonu 0.45 (görüldü). Adaylar (olay / giriş / tutma / maliyet aynı):
- X1: C1 yalnız o gün o coin'de CROWD-F1 pozisyonu 0 iken (C1 sonuçlarında bu kısım +18.6 bps görüldü — kısmen görülmüş).
- X2: C3 (short tasfiyesi + yükseliş + funding z ≤ 0 → LONG; ayna) — kalabalık oranı kullanmaz (C3 işlem sonuçları görüldü: KURMA +25.6 / TEST +2.6 bps).
Ölçüler: CROWD-F1 ile günlük korelasyon (KURMA ve TEST), tek başına Sharpe, CROWD-F1 + K2C4 + TREND_LONG üçlüsüne eşit riskli eklenince Sharpe.
Kabul (bağımsız bacak): |CROWD korelasyonu| ≤ 0.2 her iki dönemde, tek başına Sharpe > 0 her iki dönemde, üçlüye eklenince Sharpe ≥ + 0.05 her iki dönemde.
