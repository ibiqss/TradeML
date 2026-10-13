# Crowd contrarian: side selection + book blending — plan (2026-10-13, written before any outcome of the new rules/blends was computed)

Status: exploration only, not evidence. Tool: `tools/agent_crowd_blend_study.py` (new file). Baseline P1 and the positioning
COMBO are re-run with the unchanged functions of `tools/agent_positioning_study.py` (imported) and the chosen parameters
stored in `agent_positioning_20261013/results.json` (P1 L=24, k=0.5; COMBO = equal-weight P1..P5 chosen points).
The P1/P3/COMBO outcomes are already known from that study; nothing new has been looked at.

## Fixed execution (identical to P1)
Hourly grid from `tools/combo_context_study.build()` (known time = bar close), BTC/ETH/SOL, no data before 2022-01-01.
Decision once per day at the 00:00 UTC known time on values known then, held 24h; each coin +-1/3 equity x side weight
(|side| <= 1, gross <= 1x); 10 bps per side on every weight change + actual Binance funding. `run_weights()` reused.
Windows: selection 2022-03-01 -> 2025-10-31; test 2025-11-01 -> 2026-10-11 (data end); last 3 months 2026-07-11 -> end.

## Q1 — side selection (regime filter on P1's contrarian side)
P1 side s in {-1,0,+1} (c = 24h mean of global_ls_z; short c > 0.5, long c < -0.5). Regime g in {-1,0,+1} per coin at
decision time. Final side weight = s if sign(g) == s or g == 0 (neutral/undefined = no information -> trade as P1);
= q*s if g opposes s. Grid q in {0, 0.5} (q = 1 is P1).
Regime filters (all causal, computed from the coin's hourly closes on the grid, which start 2022-01-01):
- F_RET7: sign of 7-day return (q=0 is exactly P3 L24 k0.5) — REFERENCE ONLY, not eligible for the pick.
- F_RET28: sign of 28-day return.  F_RET56: sign of 56-day return.
- F_TSMOM: sign of the 7/14/28/56-day TSMOM score (mean of signs; score 0 = neutral).
- F_MA200: sign(close - 200-day SMA of hourly closes), min 60 days of history (else neutral).
- F_MA200_BTC: same, but BTC's MA200 regime applied to all three coins.
- F_WEEKLY: weekly structure on Monday-00:00 UTC weeks (high/low of hourly closes within the week): last completed week
  higher high AND higher low than the week before = +1; lower high AND lower low = -1; else 0.
- F_TSMOM_CONT (single point, no q): side weight = s * (1 + s*score)/2 (full when trend agrees, 0 when fully against).
Selection: family score = mean selection Sharpe (daily, annualised 365) over its q points (single point for TSMOM_CONT);
pick the eligible family with the highest score, then within it the q with the higher selection Sharpe; >= 30 selection
trades required. If the pick's selection Sharpe does not beat P1's, it is still reported but labelled "no selection gain".
Pre-registered "regime problem solved": the pick's long-only AND short-only legs are both positive in selection AND test.

## Q2 — blends (daily return space, daily rebalanced to fixed weights)
Books (daily net returns; hourly books grouped by UTC day of the *holding* period, i.e. known times 01:00..24:00, which
matches the library's 00:00 -> 00:00 day):
- CROWD = P1.  COMBO = positioning COMBO.
- TSMOM: per coin side = score_7/14/28/56 x min(0.30 / rv30, 1), rv30 = 30-day hourly-return vol annualised; same execution.
- TREND_LONG = `ARCH_TREND_LONG` column of `strategy_rotation_20261013/library.parquet` (as stored, from 2022-03-01).
Candidates (weights fixed from selection-period data only):
B1 CROWD+TSMOM, B2 CROWD+TREND_LONG, B3 CROWD+TSMOM+TREND_LONG, B4 COMBO+TSMOM, B5 COMBO+TSMOM+TREND_LONG;
each EW (equal capital), IV (weights prop. to 1/selection vol), and for 3-book blends ERC (equal risk contribution from the
selection covariance). 12 candidates.
Blend pick = highest selection Sharpe. "Smoothest" pick = highest selection Martin ratio (CAGR / Ulcer index).
Also reported: every candidate vol-matched to P1's selection vol (scale fixed on selection), and the Q1 pick + TSMOM IV
blend as a secondary (not eligible, since it stacks two selections).

## Report
Per pick and P1 (and all candidates): selection / test / last-3m total, Sharpe, max DD, annual vol; by year; by side for
crowd-type books; pairwise daily correlations of the books in selection and test. No re-selection after the test.
Outputs: `results.json`, `RESULTS.md` in this folder.
