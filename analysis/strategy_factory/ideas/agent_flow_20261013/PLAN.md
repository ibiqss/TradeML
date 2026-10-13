# Order-flow / money-flow agent — PLAN (written 2026-10-13, before any outcome was computed)

Exploration, not authoritative evidence (not registered with research_governance; no shadow bundle).
Lane: order flow and money flow only (perp/spot taker CVD, large-trade delta, Coinbase premium, spot-ETF flows,
stablecoin supply). Tools: `tools/agent_flow_cache.py` (features), `tools/agent_flow_bt.py` (backtest).

## Windows (fixed)

- Selection (all parameter choice): 2022-03-01 → 2025-10-31 (halves: 2022-03-01 → 2023-12-31, 2024-01-01 → 2025-10-31).
- Test, untouched: 2025-11-01 → 2026-10-11. Sub-window "last 3 months": 2026-07-11 → 2026-10-11.
- No data before 2022-01-01 (z-scores warm up on 2022-01/02).

## Data and causality

All features come from `combo_context_study.build()` + `cvd_oi_wf.extras()` and are indexed by the time each value
becomes known (hourly bar open + 1h). Added in `agent_flow_cache.py`:
- large-trade features from Binance perp aggTrades (daily partitions 2022+ plus combined file, ends 2026-09-20; gaps stay
  NaN): `lg50_N` = Σ large(≥$50k) delta quote / Σ quote volume over N h; `sm_N` = Σ (total delta − ≥$10k delta) / Σ quote;
  90-day z (`_z`).
- spot-ETF total daily net flow ($M, farside tables): day D usable from D+1 13:00 UTC (conservative; issuers report
  late), max age 4 days; `etf_5d`, `etf_20d` rolling sums of the last 5/20 reported days. SOL uses BTC ETF flow (market-wide
  proxy). ETF exists BTC 2024-01+, ETH 2024-07+; before that the ETF rule is flat.
- stablecoin supply growth (`stable_7d`, `stable_30d`): day D usable D+1 01:00 UTC (as in the existing pipeline).

## Execution / wallet (identical for every rule)

- Decision every 4 h at known times 00,04,…,20 UTC, using only features known at that time; position entered at the
  close of the decision bar (= price at the decision time) and held to the next decision.
- Per coin target position ∈ {−1, 0, +1}; wallet allocates a fixed 1/3 of equity notional per coin (1x gross max),
  re-marked every 4 h (fixed-fraction compounding).
- Costs: 10 bps per side on every unit of position change (flip = 20 bps); actual Binance funding settlements in
  (t, t+4h] charged to longs / paid to shorts.
- NaN feature ⇒ flat (no carry-forward beyond the pipeline's max-age rules).
- Trades = contiguous runs of the same non-zero position per coin; trade PnL net of costs and funding.
- Reported: total return, CAGR, daily Sharpe, max drawdown (wallet), trades, win rate, exposure; per window.
- Comparators (not selectable): equal-weight buy-and-hold of BTC/ETH/SOL (1/3 each, same wallet); price-only
  time-series momentum (sign(tsmom) when |tsmom| ≥ 0.5, long-short), to see if flow adds anything over price.

## Hypotheses (mechanism → rule). Sign of every rule is fixed here by the mechanism, never by the data.

mode LS = long and short allowed; LO = long or flat only.

- **F1 spot-led vs perp-led flow.** Spot taker buying while perp takers sell = real (unlevered) demand absorbing leveraged
  shorts → up; perp-led buying without spot = fragile → down.
  D = scvdN_z − pcvdN_z. Long if D ≥ k, short if D ≤ −k (LS) else flat.
  Grid: N ∈ {24, 72}, k ∈ {0.5, 1.0, 1.5}, mode ∈ {LS, LO} → 12.
- **F2 Coinbase premium (US spot demand).** Persistent premium of Coinbase USD over Binance USDT (USDT/USD adjusted) =
  US/institutional spot bid → up; discount → down. Long if cb_premium_z ≥ k, short if ≤ −k.
  Grid: k ∈ {0.5, 1.0, 1.5}, mode ∈ {LS, LO} → 6.
- **F3 spot-ETF flow momentum.** Sustained ETF creations are mechanical spot buying → up; redemptions → down.
  Long if etf_W > 0, short if etf_W < 0. Grid: W ∈ {5d, 20d}, mode ∈ {LS, LO} → 4. (Selection effectively 2024-01 → 2025-10.)
- **F4 large vs small traders.** Large (≥$50k) aggressive delta is informed; when it disagrees with small-trade delta,
  follow the large side. Long if lgN_z ≥ k and smN_z ≤ 0; short if lgN_z ≤ −k and smN_z ≥ 0.
  Grid: N ∈ {24, 72}, k ∈ {0.5, 1.0, 1.5}, mode ∈ {LS, LO} → 12.
- **F5 stablecoin liquidity.** Growing stablecoin supply = new dollars entering crypto → up; contracting → down.
  Long if stable_30d ≥ g, short if stable_30d < 0. Grid: g ∈ {0.005, 0.01, 0.02}, mode ∈ {LS, LO} → 6.
- **F6 composite money-flow score.** S = mean of available components among
  clip(scvd72_z − pcvd72_z, ±3)/2, clip(cb_premium_z, ±3), clip(lg50_72_z, ±3), sign(etf_5d), sign(stable_30d − 0.005).
  Requires ≥ 3 available components. Long if S ≥ k, short if S ≤ −k. Grid: k ∈ {0.25, 0.5, 0.75}, mode ∈ {LS, LO} → 6.
- **F7 trend confirmed by flow.** Hold in the direction d = sign(tsmom) when |tsmom| ≥ 0.5 only if flow agrees:
  d·S ≥ k (S from F6). Grid: k ∈ {0, 0.25, 0.5}, mode ∈ {LS, LO} → 6.

Total 52 configurations; all are run and reported (selection and test), including failures.

## Selection criterion (selection window only)

Eligible: ≥ 30 trades in the selection window and positive total return in both selection halves (F3: positive in its
available part, ≥ 15 trades). Within each family pick the eligible config with the highest daily Sharpe in the
selection window. Overall "best" = family winner with the highest selection Sharpe. Ties → fewer trades.
If no config is eligible the family is reported as failed. Test numbers of the winners are then read once.
Also reported: test median and share positive across all 52 configs (overfit check).

## Current read (data end 2026-10-11)

Per coin, the latest values of every component and each family's current target position; plus the live
large-trade flow from `analysis/input/server_market_20261012.sqlite3` (kind='flow_1h') as a description only.

Anything added after test results are seen is labelled POST-HOC in RESULTS.md.
