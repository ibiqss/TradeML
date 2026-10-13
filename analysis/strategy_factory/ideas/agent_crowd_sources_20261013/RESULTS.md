# Crowd signal sources — results (exploration only, not evidence)

Plan: `PLAN.md` (written before outcomes, unchanged). Tool: `tools/agent_crowd_sources_study.py` -> `results.json`.
Post-hoc (after seeing the test, no re-selection): `tools/agent_crowd_sources_posthoc.py` -> `posthoc.json`.
Execution identical to P1 (functions imported from `tools/agent_positioning_study.py`); P1 reproduces exactly (+370.9% / +46.2%).
Pick window (common, all sources valid): 2023-03-01 -> 2025-10-31. Test 2025-11-01 -> 2026-10-11. Last 3m from 2026-07-11.
Cells: total % / Sharpe / max DD % / trades / win rate.

## Pre-registered outcome
| candidate (chosen point) | common-sel Sharpe | own-window selection | test 11m | last 3m | corr P1 (common / test) | test grid positive |
|---|---|---|---|---|---|---|
| **P1 crowd contrarian** (L24, k0.5) | 0.85 | +371 / 1.16 / -41 / 489 / .39 (from 2022-03) | **+46.2 / 1.17 / -26.5 / 122 / .40** | +0.5 | 1 | - |
| C1 top-trader ACCOUNT, contra (L24, k1.5) | 0.37 | +15 / 0.37 / -20 / 189 / .37 (2023-03) | +33.8 / 1.45 / -17.0 / 53 / .47 | +0.2 | 0.62 / 0.73 | 6/12 (contra 6/6, follow 0/6) |
| C2 top-trader POSITION, follow (L24, k1.5) | 0.39 | +19 / 0.39 / -24 / 172 / .47 (2023-03) | +24.2 / 0.96 / -26.1 / 31 / .55 | **+16.7** | **-0.12 / 0.24** | 6/12 (follow 6/6, contra 0/6) |
| C3 taker L/S volume, contra (L72, k0.5) | 0.71 | +63 / 0.56 / -42 / 552 / .51 (2022-09) | -32.5 / -0.89 / -47.7 / 177 / .47 | -6.6 | -0.11 / -0.19 | 2/12 |
| C4 crowd minus top-trader account (L24, k0.5) | 1.14 | +33 / 1.14 / -7 / 65 / .55 (2023-03) | -18.5 / -1.36 / -22.5 / 16 / .31 | -11.6 | 0.04 / -0.52 | 0/6 |
| C5 levered crowd, OI-confirmed (k0.5, t0) | 0.88 | +156 / 0.98 / -25 / 623 / .42 (2022-03) | +42.6 / 1.41 / -17.9 / 150 / .44 | -3.4 | 0.78 / 0.85 | 8/8 (OI 4/4) |
| C6 crowd z change (H72, k1.0) | 1.00 | +176 / 1.01 / -27 / 501 / .50 (2022-03) | -10.2 / -0.43 / -16.2 / 124 / .46 | -0.6 | 0.43 / 0.34 | 3/6 |
| **C7 composite** (crowd + crowd change + taker, k0.25) — **pre-registered best** | **1.48** | +619 / 1.62 / -31 / 859 / .47 (2022-09) | +8.9 / 0.42 / -23.6 / 285 / .43 | +1.1 | 0.69 / 0.68 | 1/4 |
| BLEND P1 + complement C3 (pre-registered, 50/50) | 1.24 | +161 / 1.01 / -32 (2022-03) | +4.8 / 0.32 / -22.7 | -2.4 | - | - |
| Buy & hold 1/3 each | 1.36 | +430 (common) | -32.7 / -0.47 / -58.6 | +37.1 | - | - |

- Pre-registered best source = C7 composite; it beat P1 in the common selection window (Sharpe 1.48 vs 0.85) but
  **failed the test (+8.9%, Sharpe 0.42 vs P1 +46.2%, 1.17)**; only k=0.25 of 4 grid points was positive in test.
- Pre-registered complement = C3 taker contrarian (lowest selection correlation among Sharpe >= 0.5) -> lost -32.5% in test;
  the P1+C3 blend made +4.8%. **Failed.**

## Side and coin splits (chosen points)
| | selection long / short | test long / short | test BTC / ETH / SOL |
|---|---|---|---|
| P1 | +295 / +13 | -5.7 / +54.2 | +10.7 / +8.4 / +26.2 |
| C1 | +43 / -19 | -10.7 / +49.9 | +2.8 / +21.7 / +8.1 |
| C2 | +41 / -16 | -3.9 / +29.2 | -4.7 / +0.3 / +31.9 |
| C3 | +176 / -42 | -21.3 / -14.7 | -14.3 / -7.3 / -12.5 |
| C4 | +36 / -2 | -8.2 / -11.2 | -2.1 / -14.4 / -2.7 |
| C5 | +77 / +42 | -9.7 / +57.7 | +3.3 / +7.6 / +30.3 |
| C6 | +28 / +115 | -9.4 / -0.9 | +2.9 / -7.2 / -5.2 |
| C7 | +454 / +25 | +5.9 / +2.4 | +2.8 / +10.0 / -0.8 |
Same pattern as P1 everywhere: selection gains come from longs (2023-25 bull), test gains from shorts; long side loses in test
for every candidate except C7. SOL carries most selection P&L for all candidates.

## What the grids say (all points reported in results.json)
- Taker aggression (C3), crowd-minus-top-account (C4), crowd change (C6, H=72) and the composite (C7) look good in
  selection and do not hold up: C4 0/6 positive in test, C3 contra 0/6. The selection-best signals were the worst out of sample.
- Top-trader ACCOUNT ratio behaves like the crowd (contra 6/6 test-positive, corr with P1 0.57-0.93): a noisier copy of P1,
  not a new source. Following it loses everywhere.
- OI confirmation (C5, conf=oi) is the one robust variant of P1: 4/4 OI points positive in test, chosen point +42.6% with
  lower DD (-17.9 vs -26.5) and better test Sharpe (1.41 vs 1.17), but corr 0.85 with P1 and selection Sharpe ~P1 — a filter,
  not a complement. Funding confirmation was weak (sel Sharpe <= 0.36).
- Top-trader POSITION, follow (C2) is the only low-correlation candidate with positive test: 6/6 follow points positive in test
  (+2 to +25%) and positive in the last 3 months (+11 to +28%) when P1 was flat — but 4 of 6 follow points had NEGATIVE
  selection Sharpe (the chosen one 0.39). Consistent with P2 in the earlier study (also good in test/last 3m, weak in selection).

## Post-hoc (after seeing the test; not a pick)
| 50/50 blend | common sel | test 11m | last 3m |
|---|---|---|---|
| P1 alone | +97 / 0.85 / -41 | +46.2 / 1.17 / -26.5 | +0.5 / 0.19 / -10.0 |
| P1 + C2 follow (L24, k1.5) | +68 / 1.03 / -17 | +38.3 / 1.38 / -18.3 | +8.5 / 1.60 / -5.7 |
| P1 + C5 OI (k0.5, t0) | +86 / 0.92 / -29 | +45.3 / 1.32 / -21.3 | -1.4 / -0.18 / -8.3 |
The P1 + C2 blend lowers drawdown and improves Sharpe in both windows at lower total return, but C2 was not selected by the
pre-registered rule; treat as a hypothesis for a new pre-registered study, not as a result.

## Caveats
- One 11-month test in a bear market that favours shorts; trade counts are small (C2 31 test trades, C4 16).
- Different sources have different coverage; the pick used the common window 2023-03 -> 2025-10, where P1's own Sharpe is
  only 0.85 (its 1.16 relies on 2022).
- 60 grid points tried; the selection-best signals failed out of sample, which is itself a warning about selection-period Sharpe
  as the criterion in this data.
- Binance account/position ratios only; hourly constant-weight mark-to-market; 10 bps/side, no extra slippage.
