# F1: ETH / SOL işlemini BTC kalabalık teyidine bağlamak — sonuç (2026-11-26)

Plan `PLAN_f1_btc_gate.md` (commit bd832465, sonuçlardan önce, posthoc). Kod `tools/f1_btc_gate.py` + `tests/test_f1_btc_gate.py` (1/1), commit db118919.
Ham `raw/f1_btc_gate.json`, `raw/f1_btc_gate_daily.csv`. Defter `F1_BTC_GATE`.

**Hüküm: RED.** Canlı ve paper değişmez.

| | toplam | DD | Sharpe |
|---|---|---|---|
| F1 (3 coin) | +952 % | −22.1 % | 1.80 |
| BTC teyitli | +605 % | −17.3 % | 1.60 |
| kazanç | | | **−0.19**, P(≤0) 0.76; half1 −0.48 / half2 +0.34 / test −0.38 / son 3 ay −0.51 |
| G (× DVT) | +1526 % / −26.4 % / 1.93 | teyitli +1129 % / −16.1 % / 1.90 | |

## Coin bazında (tam boy, betimleyici)
| | aktif gün | BTC teyitli gün | teyitli gün ort. | teyitsiz gün ort. | kâr payı teyitli / teyitsiz (puan) |
|---|---|---|---|---|---|
| SOL | 909 | 536 | **+58.5 bps** | +19.2 bps | 314 / 72 |
| ETH | 932 | 552 | +29.3 bps | +10.2 bps | 162 / 39 |

SOL tek başına (canlının benzeri): F1 +1986 % / DD −45.0 % / Sharpe 1.40; BTC teyitli +1126 % / −30.1 % / **1.40**.

## Okuma
- Sezgi doğru yönde: BTC de aynı tarafa yığılmışken SOL / ETH günleri **günlük 3 kat** daha çok kazanıyor (58 vs 19 bps).
- Ama teyitsiz günler de **artıda**. Onları atmak kârın bir kısmını atıyor; oynaklık da aynı oranda düştüğü için SOL'de Sharpe değişmiyor
  (1.40 → 1.40), yalnız boyut küçülmüş gibi davranıyor (getiri ~yarı, DD −45 → −30).
- Portföy düzeyinde kazanç dönemler arasında tutarsız (−0.48 / +0.34 / −0.38) ve negatif. Tam filtre olarak RED. 3-coin uyum ailesinin
  (`f1_consensus_age_20261122`) sonucuyla aynı yere çıkıyor.
