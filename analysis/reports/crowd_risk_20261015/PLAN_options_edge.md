# Tam Deribit opsiyon verisiyle bağımsız edge ve CROWD katmanı — ön kayıt (2026-10-16, sonuçlardan önce)

Veri: `analysis/strategy_factory/ideas/options_full_20261016/{BTC,ETH}_options_daily.parquet` (`tools/deribit_daily_features.py`, tam
işlem geçmişi 2022-01 → 2026-10-15; D günü özelliği D+1 00:00 UTC'de bilinir). Araç `tools/options_edge.py`. Yalnız günlük ufuk.
Seçim 2022-03 → 2025-10 (yarılar 2022-03 → 2023-12 / 2024-01 → 2025-10), test 2025-11 → 2026-10-14, son 3 ay ayrıca.
Kitap: BTC ve ETH perp (kendi opsiyonlarıyla) eşit ağırlık 1/2; SOL (BTC özellikleriyle) yalnız raporlanır. 00:00 karar, taker 10 bps/taraf
+ gerçek funding. z = 90 günlük (min 60) kayan z; sinyal |z| > 1'de ±1, arası 0. Ufuk H ∈ {1 gün, 3 gün} (3 gün = son 3 günlük
sinyalin ortalaması, kademeli).

## Bağımsız hipotezler (yön mekanizmadan, önceden sabit)
| kod | özellik | yön |
|---|---|---|
| H1 FLOW | opsiyon taker'larının net delta talebi, 3 gün toplamı | devam (bilgili akış) |
| H2 BLOCK | blok işlemlerin net delta talebi, 3 gün toplamı | devam (kurumsal akış) |
| H3 BIG | büyük (≥250k $) blok dışı işlemlerin net delta talebi, 3 gün | devam |
| H4 SKEW | 25-delta skew (put IV − call IV) | karşıt: yüksek korku → long |
| H5 PUTDEM | OTM put net alımı / hacim | karşıt: yoğun put alımı → long |
| H6 PCR | put/call hacim oranı | karşıt |
| H7 VRP | ATM IV − 30 günlük gerçekleşen oynaklık | yüksek prim → long (risk primi) |
14 test (7 × 2 ufuk). Kabul (hepsi): seçim Sharpe ≥ 0.7; seçimin iki yarısı da pozitif; test Sharpe > 0; dairesel kaydırma şans testi
(özellik serisi 500 kez ≥ 90 gün kaydırılır) seçim Sharpe p ≤ 0.05 ve 14 test üzerinde Holm sonrası ≤ 0.10; CROWD P3 (maker) ile seçim
korelasyonu < 0.3; aynı riskte %30 ağırlıkla CROWD'a eklenince birleşik seçim Sharpe'ı artıyor.

## CROWD katmanı (3A)
Hizalı özellik a = z(özellik) × CROWD işlem yönü (long +1, short −1), özellikler FLOW, BLOCK, BIG, PUTDEM, SKEW. Yön önceden sabit ve
hepsi için aynı: a yüksek → büyüt. (FLOW/BLOCK/BIG: opsiyon akışı bizim yönümüzde delta alıyor; PUTDEM/SKEW: long'dayken korku/put talebi
yüksek ya da short'tayken düşük — karşıt mantığı destekler.) Çarpan 0.5 / 1 / 1.5 (a'nın 365 günlük yüzdeliği, min 120), P3 limit emirli. Kabul: seçim Sharpe ≥ M + 0.05 ve son 11 ay
Sharpe ≥ M + 0.05 (M = 1.56 / 1.55). SOL için BTC özellikleri.
