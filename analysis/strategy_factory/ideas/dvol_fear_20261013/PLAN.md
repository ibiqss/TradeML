# DVOL korku kuralı — plan (2026-10-13, sonuç hesaplanmadan)

Kaynak: analysis/strategy_factory/ideas/lessons40_20261013/RESULTS.md — DVOL 90 g yüzdeliği ile sonraki 3–7 g getiri ilişkisi son 6 ayda
keşfedildi ve 2022-03 → 2026-04'te genelleşti (IC). Keşif penceresi (2026-04-11 → 2026-10-11) son 11 ayın içinde olduğu için temiz bölme:
**seçim 2022-03-01 → 2024-06-30, test 2024-07-01 → 2026-04-10 (dokunulmadan)**; keşif penceresi ve son 11 ay yalnız bilgi.
Araç `tools/dvol_fear.py`. Keşif seviyesi.

## Kural (coin başına, günlük 00:00 UTC; DVOL: BTC ve SOL için BTC, ETH için ETH; `dvol_pct90` = son 90 g yüzdeliği)
- Tetik: dvol_pct90 ≥ p → LONG; iki yönlü varyantta ayrıca dvol_pct90 ≤ 1 − p → SHORT.
- Tutma: son tetikten itibaren H gün (yeni tetik süreyi uzatır). Boyut: ±1/3 özsermaye / coin; 10 bps/taraf + funding.
- Izgara: p ∈ {0.7, 0.8, 0.9} × H ∈ {3, 7} gün × yön {yalnız long, iki yönlü} = 12.
- Seçim: seçim dönemi Sharpe platosu (nokta + tek adım komşuları medyanı), en az 30 işlem.

## Sepete kabul (önceden sabit)
Seçim döneminde: Sharpe > 0, mevcut EW sepetle (A CROWD_MA200, B TOP_FOLLOW, C TREND_LONG; B için 2023-03 sonrası) günlük korelasyon < 0.3
ve eşit ağırlıkla 4. kol olarak eklenince sepet Sharpe'ı artıyor (ortak pencere 2023-03-01 → 2024-06-30).
Raporlanır: seçim / test / keşif (son 6 ay) / son 11 ay — toplam, Sharpe, maks DD, işlem, kazanma; sepet ±D; 12 noktanın test dağılımı.
