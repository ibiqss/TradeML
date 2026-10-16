# Yeni veri (newdata2) CROWD boyutlandırması — ön kayıt (2026-10-16, sonuçlardan önce)

Soru: hiç kullanılmamış kaynaklar CROWD_MA200'ü (P3 BTC/ETH/SOL, limit emir) pozisyon büyüklüğüyle iyileştiriyor mu? Araç `tools/crowd_newdata2.py`,
motor `crowd_stack_robust.Lab` (maker P3, merkez eşik 1/3–2/3, çarpan 0.5/1.5, `crowd_sizing.pct` 365 gün yüzdelik, min 120).
Veri: `data/snapshots/newdata2_20261016`. COIN-M kalabalık oranı yok (Binance arşivi 2026-06-30'dan beri yayınlıyor) — test dışı.

## Değişkenler (00:00 UTC kararında bilinen değer)
- CFTC_LEV: CME kaldıraçlı fonların net payı (% OI uzun − kısa), BTC sözleşmesi; ETH için Ether; SOL → BTC. known_at = rapor salısı + 4 gün.
- CFTC_AM: varlık yöneticilerinin net payı, aynı eşleme.
- HL_FUND: Hyperliquid 24 saatlik funding toplamı, 90 günlük z (2023-05'ten).
- HL_SPREAD: Hyperliquid 24s funding − Binance 24s funding, 90 günlük z.
- OC_FEES, OC_TX, OC_ADDR: BTC işlem ücreti (USD), işlem sayısı, tekil adres; günlük, D+1'de bilinir, 90 günlük z; tüm coinlere piyasa seviyesi.
- CM_OI: COIN-M açık pozisyonunun (coin cinsi) 72 saatlik log değişimi, 90 günlük z.
- CM_TAKER: COIN-M taker al/sat oranının 24 saat ortalaması, 90 günlük z.
Yönlü değişkenler (CFTC_LEV, CFTC_AM, HL_FUND, HL_SPREAD, CM_OI, CM_TAKER) ayrıca işlem yönüyle hizalı (x × işlem yönü) olarak test edilir.

## Kural
Her varyant için çarpan = yüzdelik terciline göre 0.5 / 1 / 1.5; yön (yüksek değer → büyüt ya da küçült) yalnız seçim döneminde
(2022-03 → 2025-10) Sharpe'a göre seçilir. Kabul: seçimde Sharpe ≥ M + 0.05 VE son 11 ayda (2025-11 → 2026-10-14) Sharpe ≥ M + 0.05,
M = limit emirli P3, boyut yok. ~15 varyant: tek tek kabul edilen sonuçlar çoklu deneme şansıyla birlikte raporlanır.
