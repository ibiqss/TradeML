# Crowd contrarian — timing / exit / sizing / risk overlay — results (exploration only, not evidence)

Plan: `PLAN.md` (written before outcomes, unchanged). Tool: `tools/agent_crowd_timing_study.py` -> `results.json`.
Post-hoc (written after seeing the test, no re-selection): `tools/agent_crowd_timing_posthoc.py` -> `posthoc.json`.
Execution identical to P1 (hourly constant-weight MTM, 10 bps/side, actual funding); the engine reproduces P1 exactly
(`baseline_engine_equal: true`, max return diff 0). Selection 2022-03-01 -> 2025-10-31; test 2025-11-01 -> 2026-10-11;
last 3 months 2026-07-11 -> 2026-10-11.

## Pre-registered selection path
- Stage A (54 timing points): pick **D=1h decisions, L=24h, enter |c|>1.0, exit when |c|<1.0** (b=a, no hysteresis),
  24h minimum hold. Plateau Sharpe 1.24 (sel Sharpe 1.23, sel MDD -33.4%, mean gross 0.43 vs P1 0.70).
- Stage B: S2 inverse-vol sizing (sel Sharpe 1.39 / MDD -25.8%) beat S0 1.23, S1 1.13, S3 1.32.
- Stage C: R0 no overlay (R2 3xATR stop identical, R1/R4 within the tie band, R3 brake 1.28).
- **PICK = hourly decision, L=24, a=b=1.0, inverse-vol sizing (gross-matched in selection), no overlay.**

## PICK vs P1 baseline
| | P1 baseline | PICK |
|---|---|---|
| selection total / Sharpe / MDD | +371% / 1.16 / -40.9% | +307% / 1.39 / -25.8% |
| selection trades / win / turnover per yr / mean gross | 489 / 39% / 88x / 0.70 | 518 / 37% / 95x / 0.43 |
| selection @20 bps | +240% / 0.96 / -44.8% | +187% / 1.08 / -28.0% |
| **test 11m total / Sharpe / MDD** | **+46.2% / 1.17 / -26.5%** | **+28.1% / 0.94 / -22.9%** |
| test trades / win / turnover / mean gross | 122 / 40% / 87x / 0.68 | 122 / 37% / 101x / 0.47 |
| test @20 bps | +34.7% / 0.96 / -28.0% | +16.4% / 0.64 / -26.5% |
| test long-only / short-only | -5.7% / +54.2% | -8.6% / +40.0% |
| test BTC / ETH / SOL | +10.7 / +8.4 / +26.2% | +15.3 / +3.8 / +9.5% |
| last 3m total / Sharpe / MDD | +0.5% / 0.19 / -10.0% | +5.4% / 0.79 / -12.6% |
| last 3m @20 bps | -1.6% | +2.4% |
| last 3m long-only / short-only | +8.3% / -7.5% | +16.5% / -9.6% |
| by year 2022/23/24/25/26 | 49 / 156 / 28 / 11 / 27% | 30 / 120 / 56 / 3 / 14% |

The PICK runs at ~0.6x P1's gross. Scaled to P1's selection gross (post-hoc, x1.63): selection +715% / MDD -39.4%,
test +42.4% / Sharpe 0.94 / MDD -35.3%. So the lower drawdown of the PICK is mostly lower exposure, not better timing.
Monthly block-bootstrap of the daily Sharpe difference PICK - P1 (post-hoc): selection +0.23 [5-95%: -0.26, +0.72],
test -0.23 [-1.32, +0.58] -> no detectable difference either way.

## What each dimension did (Stage-A grid medians, all 54 points; test medians are diagnostics, not selection)
| axis | selection Sharpe | selection MDD | test Sharpe | test MDD |
|---|---|---|---|---|
| D 24h / 4h / 1h | 1.12 / 1.06 / 1.15 | -41 / -48 / -44% | 1.05 / 1.07 / 0.98 | -26 / -26 / -26% |
| L 12 / 24 / 72 | 1.15 / 1.17 / 0.71 | -45 / -42 / -47% | 0.99 / 1.02 / 1.18 | -27 / -26 / -25% |
| entry a 0.5 / 1.0 | 1.09 / 1.17 | -49 / -36% | 0.96 / 1.24 | -28 / -25% |
| exit b a / a/2 / 0 | 1.13 / 1.14 / 1.09 | -39 / -40 / -49% | 0.85 / 1.05 / 1.28 | -27 / -26 / -25% |
All 54 grid points were positive in the test (median +37.9%, range +9.9..+61.1%, median Sharpe 1.04): the signal is
robust to how it is traded; the trading details mostly shuffle results within noise.
- Cadence (H1): no gain. Hourly/4h decisions with a 24h minimum hold give the same Sharpe as daily; turnover similar.
- Hysteresis (H2): in selection it did not help (b=0 raised MDD to ~-49%); in the test it was better (Sharpe 1.28 vs 0.85).
  Not selected; regime-dependent (long holds paid in the 2025-26 short-side trend).
- Smoothing (H3): 72h clearly worse in selection (0.71); 12h ~ 24h.
- Entry threshold: a=1.0 lowers drawdown at equal/better Sharpe but also lowers exposure (gross ~0.45-0.55 vs 0.70).
- Sizing (H4): inverse-vol (S2) was the most consistent improvement. One-factor diagnostic on P1 timing (gross-matched):
  selection +380% / 1.28 / -33.8% (vs +371% / 1.16 / -40.9%); test **+79.4% / 1.57 / -24.2%** (vs +46.2% / 1.17 / -26.5%);
  test @20 bps +63% / 1.35; last 3m +6.4% / 0.83; per coin in test BTC +25 / ETH +13 / SOL +33%. Bootstrap Sharpe diff
  vs P1: selection +0.12 [-0.19, +0.41] (not significant), test +0.40 [+0.06, +0.70]. Its mean gross in the test was 0.79
  (vs 0.68) because test vol was lower than the selection-fitted constant assumed. |z|-proportional sizing (S1) did
  nothing useful (sel 1.20, test 1.16, higher MDD).
- Risk overlay (H5): ATR stops almost never fire on a 3-5 day contrarian hold (P1: 20 events at 2xATR, 7 at 3xATR in
  3.7 years; 0-1 in test) and changed nothing. Drawdown brakes cut return more than drawdown (P1 + 15% brake:
  sel 1.04 / -29%, test +16% / 0.63).

## Bottom line
- The pre-registered pick did **not** beat P1 in the test (+28% vs +46%, Sharpe 0.94 vs 1.17); its lower drawdown is
  mostly lower gross exposure. Its last 3 months were slightly better (+5.4% vs +0.5%), within noise.
- The Stage-A timing choice (hourly, a=b=1.0) was the weak link: it is a selection-period plateau that did worse than most
  of the grid in the test (test +12% before sizing).
- Inverse-volatility sizing is the one change that improved Sharpe and drawdown in selection on both timings and also
  in the test. If anything from this study is carried forward, it is **P1 timing unchanged + inverse-vol sizing** — but
  that specific combination is a post-hoc diagnostic, not the pre-registered pick, and needs its own forward test.

## Caveats
- One 11-month test dominated by the short side in a falling market; the long side lost in test for every variant.
- Inverse-vol sizing raises exposure when vol falls (test gross 0.79 vs 0.68) and can reach 2/3 of equity per coin;
  part of its test gain is that extra exposure.
- Hourly constant-weight MTM, close fills, 10 bps; stops checked on hourly closes only (no intrabar fills).
- Sequential Stage A -> B -> C selection; stages were not jointly optimised. Bootstrap intervals are wide (11 months).
