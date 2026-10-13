# Derivatives-positioning strategies — results (exploration only, not evidence)

Plan: `PLAN.md` (written before outcomes, unchanged). Tool: `tools/agent_positioning_study.py` -> `results.json`.
Post-hoc diagnostics (written after seeing the test; no re-selection): `tools/agent_positioning_diag.py` -> `diagnostics_posthoc.json`.
Wallet: +-1/3 equity per coin (gross <= 1x), daily decision at 00:00 UTC known time, 10 bps/side + actual funding.
Selection 2022-03-01 -> 2025-10-31; test 2025-11-01 -> 2026-10-11; last 3 months 2026-07-11 -> 2026-10-11.

## Pre-registered outcome
| rule (chosen on selection) | sel total / Sharpe / MDD | test 11m total / Sharpe / MDD / trades / win | last 3m | test grid (6 pts) |
|---|---|---|---|---|
| **P1 crowd contrarian** (L=24, k=0.5) — best by selection | +371% / 1.16 / -41% | **+46.2% / 1.17 / -26.5% / 122 / 40%** | +0.5% | all 6 positive, median +17% |
| P2 smart-minus-crowd (L=24, k=1.0) | +26% / 0.36 / -40% (from 2023) | +21.4% / 0.76 / -30.1% / 83 / 43% | +13.7% | all positive, median +15% |
| P3 trapped crowd (L=24, k=0.5) | +140% / 0.79 / -48% | +46.9% / 1.21 / -23.5% / 125 / 38% | -0.9% | all positive, median +22% |
| P4 leverage-cost contrarian (L=72, k=0.5) | +17% / 0.29 / -33% | -1.5% / 0.07 / -27.1% / 110 / 45% | -7.0% | 0/6 positive |
| P5 OI-confirmed trend (m=0.5, k=1.0) | +8% / 0.21 / -39% | +7.4% / 0.41 / -26.9% / 173 / 45% | -2.0% | 4/6 positive |
| COMBO (P1..P5 equal weight) | +125% / 1.18 / -24% | +27.6% / 1.19 / -14.3% / 167 / 39% | +1.3% | - |
| Buy & hold 1/3 each | +139% / 0.69 / -79% | -32.7% / -0.47 / -58.6% | +37.1% | - |

P1 test per coin: BTC +10.7%, ETH +8.4%, SOL +26.2%. Test side split: long-only -5.7%, short-only +54.2%.
In the selection window it was the opposite (long-only +295%, short-only +13%): the contrarian side that pays follows the regime.

## Post-hoc diagnostics (P1)
- Beta to buy-and-hold ~0 (sel 0.06, test -0.13); alpha t-stat 2.1 in selection, only 1.07 in the 11-month test.
- Positioning beyond price: global L/S z regressed on past returns (R^2 0.17-0.36, crowd buys dips). Residual-only P1:
  sel +179%, test +28.7%; the price-fitted proxy: sel -25%, test +9.1%. The edge is mostly not a disguised price rule.
- Decision hour 08/16 UTC: test +47% / +26%; 1h execution delay +50%; 20 bps/side +35%.
- Concentration: 2025-11 alone +18.5% and 2026-06 +15.7%; Jul-Oct 2026 rebound roughly flat while B&H +37% in last 3m.
- P2 short side lost -39% in selection; its test gain is short-side only (+27%) — likely regime luck.

## Positioning read at data end (2026-10-11 00:00 UTC)
- BTC: crowd L/S 1.48 (z +0.37, 72h mean +0.91); top-trader position L/S z -0.99 (smart money cutting longs);
  smart-minus-crowd 72h -1.7; funding z -1.4, premium z -0.96, basis z -0.96; OI 72h -3.4%. -> mildly bearish/neutral
  (crowd longer than smart money; no leverage froth). Live: P2 short, P1/P3 flat.
- ETH: crowd L/S 3.01 (z +1.58, 72h +2.0) and top-trader *accounts* z +1.7 while price -7% over 7d; premium z -1.7,
  basis z -2.2; OI 72h -2.4%. -> bearish (crowd long into a falling price, perp at a discount). Live: P1 short, P3 short.
- SOL: crowd L/S 2.43 (z +0.80, 72h +0.53), price -8.3% over 7d, funding z +0.36, OI 72h -1.1%. -> mildly bearish.
  Live: P1 short, P3 short.
- COMBO book at data end: BTC -0.2, ETH -0.4, SOL -0.4 (x 1/3 equity).

## Caveats
- One 11-month test with a bear regime that favours the short side; the long side lost in test. 122 trades, alpha t ~1.1.
- Hourly constant-weight mark-to-market (continuous rebalance) instead of fixed quantity; no slippage beyond 10 bps.
- Crowd L/S z uses a 90-day rolling window; Binance account ratios only (not Bybit/OKX crowd).
- Last 3 months (rebound) were flat for P1/P3; P2 was the only rule positive there (+13.7%), but it was weak in selection.
