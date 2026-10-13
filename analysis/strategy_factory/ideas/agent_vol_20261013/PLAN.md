# Volatility / options-implied information — plan (2026-10-13, written before any outcome was computed)

Status: exploration, not evidence. Tool: `tools/agent_vol_study.py` (imports `tools/combo_context_study.build()`, unmodified).
Coins BTC, ETH, SOL; Binance USD-M perps; data 2022-01-01 → 2026-10-11. Options data (Deribit DVOL) is information only.
SOL has no DVOL: its implied-vol proxy is BTC DVOL × (SOL rv90 / BTC rv90); its DVOL percentile/change is BTC's. Stated in results.

## Periods
- Selection (all parameter choices): 2022-03-01 → 2025-10-31.
- Test, untouched: 2025-11-01 → 2026-10-11 (last 11 months). Also reported: last 3 months (2026-07-11 → 2026-10-11).

## Common book mechanics (fixed, not tuned)
- Decision once a day at known time 00:00 UTC (the 23:00 hourly bar has closed); only values known at that time.
- Entry/rebalance at that bar's close; position held until the next decision (24h).
- Each coin is a 1/3 equity sleeve. Sleeve weight w = s × TV / σ̂, s ∈ [−1, 1] the signal, TV = 30% annualised, |w| ≤ 2.
- σ̂ (vol forecast): "IV" = DVOL/100 (BTC, ETH) or the SOL proxy above; "RV" = 30-day realised (hourly log returns, annualised).
- Costs: 10 bps × |Δw| per rebalance; funding: position pays/receives the actual hourly-settled funding in (t, t+24h].
- Portfolio daily return = mean of the three sleeve net returns; equity compounds.
- Trade = contiguous run of same-sign nonzero weight in one coin; win = run net PnL > 0.
- VRP_i = IV_i − rv30_i (annualised, decimal).

## Hypotheses, rules and grid (43 eligible configs)
A. Trend book + vol information (signal tsmom = mean sign of 7/14/28/56-day returns).
   Mechanism: implied vol is a better forward risk estimate than lagged realised vol (sizing); trends persist in calm /
   positive-VRP regimes and break when realised overshoots implied (stress).
   - A0 reference (not eligible): s = tsmom, σ̂ = RV.
   - A1: s = tsmom, σ̂ = IV; sides ∈ {both, long_only} (2).
   - A2: VRP gate, s = tsmom if VRP > g else 0; g ∈ {−0.10, 0, +0.10}; σ̂ IV; sides ∈ {both, long_only} (6).
   - A3: DVOL-level gate, s = tsmom if dvol_pct90 ≤ q; q ∈ {0.5, 0.7, 0.9}; σ̂ IV; sides ∈ {both, long_only} (6).
B. Fear spike / crush reversal, long only. Mechanism: sharp implied-vol jumps during selling mark forced de-risking and a fat
   risk premium; buying after the spike (or once fear starts fading) harvests it.
   - spike: event if dvol_chg24 ≥ k and ret_72h ≤ 0; k ∈ {0.10, 0.15, 0.20}; hold H ∈ {3, 7, 14} days after the last event (9).
   - crush: event if max dvol_pct90 over the last 72h ≥ 0.9 and dvol_chg24 ≤ −d; d ∈ {0.05, 0.10}; H ∈ {3, 7, 14} (6).
   s = 1 while held, σ̂ IV.
C. Vol-regime switch. Mechanism: in high-vol / negative-VRP states moves overshoot and revert; otherwise trends persist.
   high state = dvol_pct90 ≥ q (q ∈ {0.7, 0.8}) or VRP < 0 ("vrp"); lookback L ∈ {72h, 7d}.
   s = −sign(ret_L) in the high state, tsmom otherwise; σ̂ IV (6).
D. Implied-compression breakout. Mechanism: cheap implied vol + compressed realised vol precede expansion; the 20-day range
   break gives the direction. State: dvol_pct90 ≤ p (p ∈ {0.2, 0.35}) and rv7_rv90_pct365 ≤ 0.3 at any decision in the
   last 5 days; trigger: close > prior 20-day high → long, close < prior 20-day low → short; hold H ∈ {5, 10} days (latest
   trigger wins) (4). σ̂ IV.
E. BTC–ETH implied-vol spread pair. x = log(DVOL_ETH / DVOL_BTC), z over W ∈ {30d, 90d} (hourly rolling, min half).
   s_ETH = −dir × clip(z/2, −1, 1), s_BTC = −s_ETH, SOL flat; dir ∈ {+1 "ETH fear rich → short ETH/long BTC",
   −1 "fade"} (4). σ̂ IV.

## Selection criterion
Per family: the config with the highest selection-period annualised Sharpe of daily net portfolio returns, among configs
with ≥ 20 trades in the selection period. Overall pick = the family winner with the highest selection Sharpe.
Reported for every family winner (not just the overall pick): selection, last-11-month and last-3-month total %, Sharpe,
max DD, trades, win rate; plus each family's distribution of test results across all its grid points (median, share > 0),
the A0 reference and equal-weight buy-and-hold in the same windows.

## Current read (pre-declared)
At data end, per coin: IV (DVOL or proxy), dvol_pct90, dvol_chg24, VRP, rv7_rv90_pct365, ETH−BTC IV spread z(90d).
Historical conditional (selection period, pooled coins, daily): bucket by dvol_pct90 tercile × VRP sign; report mean
forward-14-day realised vol / current rv30, mean |14d return| and mean 14d return, for the bucket the market is in now.
