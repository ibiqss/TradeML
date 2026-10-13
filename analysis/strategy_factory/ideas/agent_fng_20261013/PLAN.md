# Fear & Greed (alternative.me) as crowd-sentiment signal — plan (2026-10-13, written before any outcome)

Exploration only, not evidence. Tool: `tools/agent_fng_study.py`. Data: `data/snapshots/fng_20261013/` (fetched 2026-10-13 20:52 UTC,
3173 daily rows 2018-02-01 → 2026-10-13, one missing day since 2022: 2024-10-26).

## Data / timing (fixed)
- Row stamped 00:00 UTC of day D. At fetch the API said the next update was ~00:00 UTC (time_until_update ≈ 3h07m at 20:52 UTC),
  i.e. the D value appears around D 00:00, seconds-to-minutes after the decision time. **Conservative rule: the value stamped D is used
  only from D+1 00:00 UTC.** Stale limit 2 days (missing day → previous value once, then flat).
- Only values stamped ≥ 2022-01-01 are used (no pre-2022 warm-up). Rolling stats: 90-day window, min 60 days → z defined from ~2022-03-02;
  NaN signal = flat.
- History may have been revised by the provider (no vintage available) — caveat, not testable.

## Execution (fixed, same as CROWD_MA200)
Daily 00:00 UTC decision, ±1/3 equity per coin (BTC/ETH/SOL), 10 bps per side + real funding via `crowd_basket.daily_book`
(hourly bars, `combo_context_study.build()`). F&G is market-wide → the same side for all three coins.
Hold h days: a nonzero daily signal is held h days (h=1 → re-decided daily); a new nonzero signal replaces/extends it.

## Periods
Selection 2022-03-01 → 2025-10-31; untouched test 2025-11-01 → 2026-10-11 ("last 11 months"); last 3 months 2026-07-11 → 2026-10-11.
Basket comparisons (correlation, EW Sharpe) use 2023-03-01 → 2025-10-31 because leg B (top-trader) starts 2023 (same as crowd_basket).

## Hypotheses and grids
**H1 — F&G contrarian alone.**
- H1L (level): short if v ≥ 100−t, long if v ≤ t; t ∈ {10, 15, 20, 25, 30}; h ∈ {1, 3, 7}. (15 configs)
- H1Z (90-day z of v): short if z ≥ k, long if z ≤ −k; k ∈ {1.0, 1.5, 2.0}; h ∈ {1, 3, 7}. (9 configs)

**H2 — sentiment + positioning agree (modification of CROWD_MA200 = A).**
Agreement on a coin-day: A short AND F&G greed, or A long AND F&G fear. Greed/fear definitions:
level t ∈ {25, 30, 35, 40, 45} (greed v ≥ 100−t, fear v ≤ t) or z k ∈ {0.0, 0.5, 1.0, 1.5} (greed z ≥ k, fear z ≤ −k). (9 definitions)
Modes: FILTER (A's weight kept only when agreeing, else 0 — no renormalisation); SIZE_m (A's weight × m when agreeing, × 1 otherwise,
m ∈ {1.5, 2, 3}, then scaled by one constant so the mean gross exposure on the selection period equals A's). (4 modes × 9 = 36 configs)
A's 200-day SMA half-size rule is kept unchanged inside every variant.

**H3 — F&G change (rapid sentiment swings).** Δ_n = v − v(n days earlier), n ∈ {3, 7}; signal on the 90-day z of Δ_n with threshold
k ∈ {1.0, 1.5, 2.0}; direction ∈ {contrarian (rise → short, fall → long), momentum (rise → long, fall → short)}; h ∈ {1, 3, 7}. (36 configs)

## Pick rule (pre-registered)
Within each family, plateau score = mean selection Sharpe of the config and its grid neighbours (±1 step on each ordered axis, one axis
at a time; categorical axes — H1 family L/Z, H2 mode, H3 direction and n — are not neighbours of each other... except H2 mode,
ordered FILTER-free: SIZE_1.5 < SIZE_2 < SIZE_3 < FILTER, and H2 definition axis ordered within level and within z).
The pick for each hypothesis is the max plateau score over its whole grid (H1: H1L ∪ H1Z; H3: all four (n, direction) sub-grids).

## Admission (fixed)
- New standalone leg (H1, H3): selection Sharpe ≥ 0.5 AND daily correlation with the EW A+B+C basket < 0.3 (2023-03 → 2025-10)
  AND EW(A+B+C+new) selection Sharpe > EW(A+B+C) selection Sharpe (2023-03 → 2025-10). C = ARCH_TREND_LONG from
  strategy_rotation_20261013/library.parquet, B = TOP_FOLLOW.
- Modification (H2): selection Sharpe > A's AND selection max DD shallower than A's (reference 1.42 / −25.3%, recomputed here).
Test / last-3-month numbers are reported for the pick only for information; they do not change the verdict and no re-pick after seeing them.

## Reported
For each pick: selection / test / last 3 months total, Sharpe, max DD, trade entries (per coin: flat/opposite → nonzero), plus
correlations with A and with the EW basket (selection and test). Full grids saved to `results.json`. Outcome summary in `RESULTS.md`.
