# Crowd contrarian: side selection + blends — results (exploration only, not evidence)

Plan: `PLAN.md` (written before outcomes, unchanged). Tool: `tools/agent_crowd_blend_study.py` -> `results.json`,
`daily_books.parquet` (daily net returns of every book and blend). Runtime ~12 s.
Execution = P1 (imported `agent_positioning_study` functions): daily 00:00 UTC decision, held 24h, +-1/3 equity per coin,
10 bps/side + funding. Selection 2022-03-01 -> 2025-10-31; test 2025-11-01 -> 2026-10-10 (last full day); last 3m from 2026-07-11.
Numbers below are daily-grid (holding-day aligned) total / Sharpe / max DD / annual vol. P1 reproduces the official run
(hourly summary: sel +370.9% / 1.16, test +46.2% / 1.17, last 3m +0.5%).

## Q1 — side selection (regime filter on P1's side; q = weight of trades against the regime)
| rule | sel | test 11m | last 3m | sides sel L / S | sides test L / S | test trades |
|---|---|---|---|---|---|---|
| **P1** | +371% / 1.14 / -35% / 46% | +46.1% / 1.17 / -25.3% | +0.5% | +295 / +13 | -5.7 / +54.2 | 122 |
| F_RET7 q0 (= P3, reference) | +140% / 0.78 / -41% | +46.8% / 1.20 / -22.7% | -0.8% | +112 / +12 | -6.3 / +56.5 | 125 |
| F_RET7 q0.5 (reference) | +246% / 1.01 / -37% | +46.7% / 1.20 / -23.9% | -0.1% | +195 / +13 | -5.8 / +55.4 | 122 |
| F_RET28 q0 | +375% / 1.30 / -22% | +51.2% / 1.31 / -20.4% | -0.3% | +248 / +35 | -5.1 / +59.3 | 94 |
| F_RET28 q0.5 | +392% / 1.28 / -27% | +49.1% / 1.26 / -22.7% | +0.2% | +281 / +25 | -5.2 / +56.9 | 122 |
| F_RET56 q0 | +116% / 0.80 / -33% | +79.4% / 1.85 / -14.4% | +13.7% | +141 / -11 | +18.1 / +52.0 | 74 |
| F_RET56 q0.5 | +238% / 1.09 / -30% | +62.8% / 1.54 / -19.0% | +7.0% | +219 / +3 | +6.0 / +53.2 | 122 |
| F_TSMOM q0 | +281% / 1.10 / -31% | +54.4% / 1.32 / -24.2% | +2.2% | +197 / +26 | -3.5 / +59.9 | 108 |
| F_TSMOM q0.5 | +336% / 1.16 / -32% | +50.5% / 1.25 / -24.7% | +1.3% | +250 / +20 | -4.5 / +57.1 | 122 |
| F_MA200 q0 | +278% / 1.32 / -24% | +59.7% / 1.59 / -14.5% | +5.4% | +152 / +50 | +8.9 / +46.5 | 64 |
| **F_MA200 q0.5 = PICK** | **+350% / 1.35 / -26% / 35%** | **+53.8% / 1.43 / -19.2%** | **+3.0%** | +228 / +33 | **+2.0 / +50.4** | 122 |
| F_MA200_BTC q0 | +330% / 1.31 / -26% | +63.8% / 1.64 / -14.5% | +5.4% | +217 / +36 | +8.9 / +50.4 | 63 |
| F_MA200_BTC q0.5 | +380% / 1.34 / -29% | +55.8% / 1.45 / -19.2% | +3.0% | +266 / +28 | +2.0 / +52.4 | 122 |
| F_WEEKLY q0 | +180% / 0.92 / -33% | +27.8% / 0.86 / -22.8% | +7.6% | +215 / -12 | -10.3 / +42.2 | 103 |
| F_WEEKLY q0.5 | +277% / 1.10 / -31% | +37.1% / 1.04 / -24.0% | +4.0% | +260 / +1 | -7.9 / +48.4 | 122 |
| F_TSMOM_CONT | +195% / 1.01 / -27% | +56.0% / 1.43 / -19.6% | +3.9% | +178 / +5 | +0.2 / +55.6 | 121 |

Family selection score (mean sel Sharpe over q): MA200 1.335 > MA200_BTC 1.325 > RET28 1.29 > TSMOM 1.13 > WEEKLY 1.01 = CONT
> RET56 0.945 (RET7 0.895, reference only). **Pick: F_MA200 q0.5** — long only at full size when the coin is above its
200-day SMA, short at full size when below; trades against the MA200 regime at half size.
By year (pick vs P1): 2022 +62.5 vs +49.1; 2023 +118.4 vs +154.1; 2024 +30.4 vs +28.8; 2025 +9.5 vs +11.0; 2026 +36.6 vs +27.1.
Test per coin (pick): BTC +10.6, ETH +13.5, SOL +25.9. Position at data end: BTC 0, ETH -0.5, SOL -0.5 (crowd long, but
ETH/SOL now above MA200 -> shorts halved).
Pre-registered "regime problem solved" flag = True (both legs positive in selection and test), but only barely: the test
long leg goes from -5.7% to +2.0%; the short leg still carries the test. The filter *damps* the wrong-side leg, it does
not make both sides earn comparably.
Grid robustness (test): 15/15 points positive; 13/15 >= P1's +46% (only WEEKLY below). The best test points (RET56 q0
+79%, MA200_BTC q0 +64%) had weak or equal selection Sharpe and were not picked.

## Q2 — blends (daily rebalanced fixed weights; weights from selection only)
Books: CROWD (P1), COMBO, TSMOM (7/14/28/56 score x min(0.30/rv30, 1)), TREND_LONG (library ARCH_TREND_LONG, ~7% vol).
| book | sel | test 11m | last 3m |
|---|---|---|---|
| CROWD | +371% / 1.14 / -35% / v46 | +46.1% / 1.17 / -25.3% / v42 | +0.5% |
| COMBO | +125% / 1.15 / -19% / v21 | +27.6% / 1.20 / -13.0% / v24 | +1.4% |
| TSMOM | +45% / 0.59 / -23% / v21 | +32.5% / 1.39 / -12.4% / v23 | +6.8% |
| TREND_LONG | +36% / 1.21 / -7% / v7 | +2.8% / 0.49 / -4.7% / v6 | +4.0% |
| Buy & hold 1/3 | +137% / 0.69 / -78% | -32.6% / -0.49 / -57.6% | +37.0% |

| blend (weights) | sel | test 11m | last 3m | vol-matched to P1 (sel vol): test total / MDD |
|---|---|---|---|---|
| B1 CROWD+TSMOM EW (.5/.5) | +185% / 1.14 / -20% / v28 | +40.3% / 1.31 / -17.6% | +3.7% | +66% / -28% |
| B1 IV (.31/.69) | +124% / 1.06 / -18% / v23 | +37.5% / 1.36 / -14.6% | +4.9% | +76% / -28% |
| B2 CROWD+TREND_LONG EW | +177% / 1.25 / -18% / v25 | +24.7% / 1.16 / -13.7% | +2.3% | +46% / -25% |
| **B2 IV (.13/.87) = PICK and "smoothest"** | **+68% / 1.46 / -7.1% / v10** | **+8.6% / 1.00 / -4.5% / v9** | **+3.6%** | +38% / -20% |
| B3 CROWD+TSMOM+TL EW | +129% / 1.22 / -14% / v20 | +27.5% / 1.29 / -12.3% | +3.8% | +64% / -27% |
| B3 IV (.10/.23/.67) | +64% / 1.24 / -10% / v11 | +14.0% / 1.23 / -6.1% | +4.3% | +58% / -23% |
| B3 ERC (.12/.23/.66) | +67% / 1.26 / -9.8% / v12 | +14.4% / 1.23 / -6.3% | +4.3% | +58% / -23% |
| B4 COMBO+TSMOM EW / IV | +84% / 0.99 / -15% / v18 | +30.2% / 1.34 / -11.9% | +4.1% | +78% / -28% |
| B5 COMBO+TSMOM+TL EW | +68% / 1.08 / -12% / v14 | +20.9% / 1.31 / -8.7% | +4.1% | +71% / -27% |
| B5 IV / ERC | +55% / 1.17-1.18 / -10% / v11 | +13.7% / 1.23-1.24 / -6.1% | +4.0% | +60% / -24% |
| X Q1-pick+TSMOM IV (secondary, not eligible) | +130% / 1.12 / -19% / v22 | +40.6% / 1.46 / -13.5% | +5.4% | +88% / -27% |

Pick (highest sel Sharpe) = smoothest (highest sel Martin 5.05; B2 EW 5.04) = **B2 IV**: 87% TREND_LONG + 13% CROWD.
In the test it had the lowest Sharpe of the blends (1.00 < P1 1.17); its daily corr to CROWD in test is 0.84.

Daily correlations of the books:
| pair | selection | test 11m | last 3m |
|---|---|---|---|
| CROWD-COMBO | 0.86 | 0.94 | 0.94 |
| CROWD-TSMOM | 0.34 | 0.81 | 0.90 |
| CROWD-TREND_LONG | 0.29 | 0.39 | 0.90 |
| TSMOM-TREND_LONG | 0.67 | 0.55 | 0.95 |
| CROWD-Q1 pick | 0.94 | 0.96 | 0.94 |
Last-3m Pearson is driven by a few large up days (2026-08-19..21, 09-21); Spearman there CROWD-TSMOM 0.69, CROWD-TL 0.67.
The CROWD-TSMOM diversification seen in selection (0.34) mostly vanished in the bear test (0.81): both books were short.

## Reading
- Side selection: a trend-regime filter (MA200, RET28, TSMOM) improves P1 in selection *and* test; the pre-registered
  pick (MA200, half size against regime) improves test Sharpe 1.17 -> 1.43 and MDD -25 -> -19%. The gain is mostly from
  cutting counter-trend longs in bear phases (2022 in selection: +62.5% vs +49.1%; the 2025-26 decline in test; per-date attribution not computed) — the same regime effect in
  both windows, so it is plausible but it is one mechanism observed in ~2 bear episodes. Long leg in test is still ~flat.
- Blending: at equal volatility no blend beats P1 or the Q1 pick on test drawdown (vol-matched MDD -20..-28% vs P1 -25%,
  Q1 pick -19% unlevered at lower vol); blends lower absolute DD mainly by lowering exposure. TREND_LONG is the only
  low-correlation book but earned +2.8% in the test.
- Smoothest equity in practice: B2 IV / B3 IV-ERC (test MDD -4.5% / -6%, vol 9-12%) at the cost of returns (+9-14%);
  the Q1 pick is the best return-per-drawdown option among high-return books.

## Caveats
- One 11-month test dominated by a bear regime that rewards the short side; ~2 bear episodes total drive the filter's value.
- Blends assume costless daily rebalancing between books and do not net offsetting positions across books.
- TREND_LONG is taken as stored in the library (15% vol target, max 2x per coin, 10 bps cost) — a different sizing model.
- The MA200 filter uses min 60 days of history (2022 data only, nothing earlier), so its regime in Mar-Jul 2022 is based
  on a shorter mean.
