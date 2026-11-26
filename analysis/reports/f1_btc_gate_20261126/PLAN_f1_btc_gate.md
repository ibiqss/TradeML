# F1: ETH / SOL işlemini BTC kalabalık teyidine bağlamak — ön kayıt (2026-11-26, POSTHOC)

Sonuçlardan önce yazıldı ve commit edildi. Yakın akraba `f1_consensus_age_20261122` (A1: tek başına kalan coinde ×0.5, RED) görüldü →
`posthoc`, `DATA_SEEN`; hüküm en fazla **PAPER-İZLEME**.

## Fikir (kullanıcı)
BTC piyasanın ana kalabalığı. ETH ve SOL'de F1 işlemi ancak BTC kalabalığı da aynı tarafa yığılmışsa açılsın; BTC sinyal vermiyorsa ya da
ters taraftaysa ETH / SOL o gün düz kalsın. BTC'nin kendi F1 kuralı değişmez.

## Kural (tek birincil aday `BTC_GATE`)
- Taban: `rc.crowd_targets(s, 0.75)` (BTC / ETH / SOL), `f1_fund_oi.book` (maker, gerçek ücret), research_core dönemleri.
- 00:00 karar günü d: `W_ETH(d)` ve `W_SOL(d)` yalnız `sign(W_BTC(d)) == sign(W_s(d))` ve `W_BTC(d) != 0` iken korunur, aksi halde 0.
  (Aynı gün aynı kararda bilinen bilgi; gecikme yok.)

## Karar kapıları (tek set)
1. `research_eval.overlay_paired_gain(F1, BTC_GATE)` Sharpe kazancı > 0, `P(kazanç ≤ 0) ≤ 0.10`.
2. half1, half2, test dönemlerinin her birinde kazanç ≥ 0.
Geçerse PAPER-İZLEME, değilse RED. Defter `F1_BTC_GATE` (`posthoc`, `DATA_SEEN`).

## Betimleyici (karara girmez)
- Canlı benzeri SOL tek başına: SOL F1 vs SOL F1 × BTC teyidi (Sharpe, toplam, DD, işlem günü sayısı).
- SOL'ün F1 kârının BTC teyitli / teyitsiz günlere bölünmesi; aynısı ETH için.
- G (× DVT) üzerinde aynı karşılaştırma.
