# Sideways-market relative value (market-neutral pairs) — PLAN (written 2026-10-13 before any outcome)

Lane: market-neutral spreads among BTC/ETH/SOL Binance USD-M perps that profit from mean reversion of relative
prices while the market goes nowhere. Exploration only, not evidence. Tool: `tools/agent_side_pairs_study.py`.

## Data / windows / costs
- Features from `tools/combo_context_study.build()` (known-time hourly grid; `close` at known time 00:00 = price at 00:00 UTC;
  `fund_hourly` = actual Binance funding settlements; `global_ls_z`, `funding_z` as defined there). Nothing before 2022-01-01.
- SELECTION 2022-03-01 → 2025-10-31 (all choices made here). TEST 2025-11-01 → 2026-10-11 (untouched). LAST3 2026-07-11 → 2026-10-11.
- Costs: 10 bps per side per leg on every notional change (incl. hedge-ratio rebalancing), plus actual funding on each leg
  (long pays positive funding, short receives). Coin weights of the pairs are netted before costs.
- Execution: decisions at 00:00 UTC on data known then; position held from the next hourly bar for 24h (same mechanics
  as `crowd_basket.daily_book`). Daily PnL = sum of hourly PnL, grouped by UTC day.

## Sideways definition (shared, fixed)
- Daily close = known-time 00:00 UTC close. ER14_t = |c_t − c_{t−14}| / Σ_{k=1..14} |c_{t−k+1} − c_{t−k}|.
- Day d is labelled with ER14 computed from closes up to 00:00 of day d (known at the start of day d), and applies to PnL of day d.
- Coin-day sideways: ER14 < 0.25.
- **Pair sideways (fixed choice): average of the two coins' ER14 < 0.25** ("market goes nowhere" in both legs).
- **Book / basket sideways day (fixed): average of BTC, ETH, SOL ER14 < 0.25.** Used for all sideways vs non-sideways splits
  of the 3-pair book and the basket. Single-pair candidates are additionally reported with their own pair label.

## Spread construction (causal)
- Pairs (Y/X): ETH/BTC, SOL/BTC, SOL/ETH.
- Hedge ratio β_t = OLS beta of Y daily log returns on X daily log returns over the previous 60 days (min 30), clipped [0.5, 2.0],
  known at 00:00 of day t.
- Residual daily return e_t = rY_t − β_{t−1} rX_t (β of the previous decision); spread index S_t = cumulative sum of e.
- z_t = (S_t − mean_L(S)) / std_L(S) over the last L daily values (incl. t).
- Pair weights for "long spread": +1/(1+β) in Y, −β/(1+β) in X (gross 1 per pair, beta-neutral). Short spread = negative.
- Book over U pairs: each pair gets 1/|U| of equity; coin weights summed (gross ≤ 1).

## Family P (price mean reversion), grid
- Universe U ∈ {ALL3, ETH/BTC, SOL/BTC, SOL/ETH}
- L ∈ {10, 20, 40} days
- entry |z| ∈ {1.0, 1.5, 2.0}; short spread if z > entry, long if z < −entry; exit when z crosses 0 or after L days (time stop);
  no re-entry on the same side until |z| has fallen back below entry.
- gate ∈ {none, PAIR_SIDE (pair avg-coin ER14 < 0.25), RATIO_SIDE (ER14 of exp(S) itself < 0.25)}; gate false ⇒ flat that day.
- confirm ∈ {none, CROWD, FUND}: enter only if the positioning divergence agrees, i.e. for short-spread require
  d > 0, long-spread d < 0, where d = 24h-mean global_ls_z(Y) − same(X) (CROWD) or funding_z(Y) − funding_z(X) (FUND), at 00:00.
- 4 × 3 × 3 × 3 × 3 = 324 cells.

## Family F (flow divergence only, no price z), grid
- position = short spread if d > k, long spread if d < −k, else flat, re-decided daily.
- U as above; signal ∈ {CROWD, FUND}; k ∈ {0.5, 1.0, 1.5}; gate ∈ {none, PAIR_SIDE, RATIO_SIDE}. 4 × 2 × 3 × 3 = 72 cells.

## Selection criterion (fixed)
- Eligible: ≥ 30 trades (entries) in SELECTION.
- Plateau score = mean SELECTION Sharpe (daily, ×√365) of the cell and its grid neighbours (P: L and entry ±1 step, same U/gate/confirm;
  F: k ±1 step, same U/signal/gate). Ineligible neighbours count with their Sharpe anyway.
- One pick per family = highest plateau score among eligible cells. Plus the overall pick = the higher of the two family picks.
- Also report (diagnostic, not a pick): best sideways-gated cell of family P by the same criterion.

## Admission rule (fixed, from the brief)
Admitted if, on SELECTION 2022-03-01 → 2025-10-31:
1. total return > 0, AND
2. sum of daily returns on book-sideways days > 0, AND
3. correlation of its daily returns with the current EW basket (A = CROWD_MA200, B = TOP_FOLLOW from `tools/crowd_basket.py`,
   C = ARCH_TREND_LONG from strategy_rotation_20261013/library.parquet; EW = mean of A,B,C daily returns) < 0.3, AND
4. EW(A,B,C,new) SELECTION Sharpe > EW(A,B,C) SELECTION Sharpe.
Evaluated for each family pick (and the sideways-gated diagnostic, labelled as such). Basket metrics also reported on the
crowd_basket window 2023-03-01 → 2025-10-31 for reference (not used for admission).

## Reporting
For each pick and basket with/without: SELECTION / TEST / LAST3 total, Sharpe, max DD, trades; sideways vs non-sideways day
split (sum of daily returns and Sharpe on each subset). Anything added after the TEST run is labelled POST-HOC in RESULTS.md.
