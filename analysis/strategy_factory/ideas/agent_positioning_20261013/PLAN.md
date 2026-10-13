# Derivatives-positioning strategies — plan (written 2026-10-13 before any outcome was computed)

Status: exploration only, not evidence. Tool: `tools/agent_positioning_study.py` (new file).
Only feature availability/coverage was inspected before this plan (no returns, no signal outcomes).

## Data and timing
- Features from `tools/combo_context_study.build()` (imported, not edited): hourly grid indexed by *known time*
  (bar open + 1h; 5m metrics at create_time+5m; as-of values older than 2h are NaN). BTC, ETH, SOL; nothing before 2022-01-01.
- Decisions once per day at the 00:00 UTC known time, using only values known at that time. Entry/exit at the close of
  the bar that just became known (= `close` at that grid index). Position held 24h until the next decision.
- Coverage: global account L/S (`global_ls_z`) from 2022-03; top-trader position L/S (`toptrader_z`) only from 2023-01-13.

## Wallet model (fixed notional)
- Each coin position is +-1/3 of current equity (gross <= 1x, no leverage), hourly mark-to-market with constant weight.
- Costs: 10 bps of traded notional per side (charged on every change of the target weight), plus the actual Binance
  funding paid/received at each settlement while held.
- Benchmark: equal-weight 1/3 buy-and-hold of the three perps (no funding), same windows.
- A "trade" = a contiguous run of same-sign non-zero position in one coin; trade return = sum of hourly pnl of that coin
  sleeve divided by its weight (gross of compounding).

## Windows
- Selection: 2022-03-01 -> 2025-10-31 (P2 effectively 2023-02 -> 2025-10-31, its data starts later).
- Test (untouched): 2025-11-01 -> 2026-10-11. Also reported: last 3 months 2026-07-11 -> 2026-10-11.

## Hypotheses (mechanisms) and exact rules
Notation: `X_L` = mean of hourly X over the last L hours (known values only).

- **P1 Crowd contrarian (global account L/S).** Retail account majority is the marginal liquidity provider that is
  forced out; when the crowd is unusually long, downside is fuelled by their stops, and vice versa.
  c = global_ls_z_L. Short if c > k, long if c < -k, else flat.
- **P2 Smart-minus-crowd divergence.** Top traders (position-weighted) vs crowd (account count).
  d = (toptrader_z - global_ls_z)_L. Long if d > k, short if d < -k, else flat.
- **P3 Trapped crowd.** Crowd positioned against the recent price move is trapped and must unwind *in the direction of
  the move*. Long if global_ls_z_L < -k and ret_7d > 0; short if global_ls_z_L > k and ret_7d < 0; else flat.
- **P4 Leverage-cost contrarian with OI build.** Leverage paid to be long (funding + perp premium) while OI is building
  marks crowded longs -> short; paid to be short -> long. lev = ((funding_z + premium_z)/2)_L.
  Short if lev > k and oi_72h > 0; long if lev < -k and oi_72h > 0; else flat.
- **P5 OI-confirmed trend, not overheated.** Trend with new money is durable unless leverage is already crowded.
  Long if tsmom >= m and oi_72h > 0 and funding_z < k; short if tsmom <= -m and oi_72h > 0 and funding_z > -k; else flat.

## Grids (small)
- P1, P2, P3, P4: L in {24, 72} x k in {0.5, 1.0, 1.5}  (6 points each)
- P5: m in {0.5, 1.0} x k in {0.5, 1.0, 1.5}  (6 points)

## Selection criterion (selection window only)
1. Within each hypothesis: choose the grid point with the highest *plateau* Sharpe = median of the daily-return Sharpe
   (annualised, 365) of the point and its immediate grid neighbours, on the selection window. Require >= 30 trades in
   the selection window; otherwise next best.
2. "Best strategy" = the hypothesis whose chosen point has the highest plateau selection Sharpe.
3. COMBO (pre-registered): equal-weight average of the chosen weight vectors of every hypothesis whose chosen point has
   selection Sharpe > 0 (weights averaged per coin, so gross stays <= 1x).
4. All 5 hypotheses (chosen points) and all 30 grid points are reported on the test window, regardless of outcome.
   Nothing is re-selected after seeing the test.

## Outputs
- `analysis/strategy_factory/ideas/agent_positioning_20261013/results.json`, `RESULTS.md`
- Current positioning read at the data end (2026-10-11) per coin: raw values/z of global L/S, top-trader position and
  account L/S, funding, OI changes, premium, basis, taker L/S, Bybit OI, plus each rule's live signal.
