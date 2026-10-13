# Cross-asset / market-structure study — PLAN (written 2026-10-13, before any outcome was computed)

Exploration only, not evidence; no shadow bundle follows from this. Tool: `tools/agent_structure_study.py`.

## Data and conventions
- BTC/ETH/SOL Binance perp 1h OHLCV (`data/snapshots/refresh_20261011/historical`), funding (`futures_context/*_funding.parquet`).
  Nothing before 2022-01-01. Hourly grid indexed by known time (bar open + 1h), same convention as `tools/combo_context_study.py`
  (its `read`/`funding_hourly` helpers are imported, the file is not edited).
- Daily decision = 00:00 UTC known time (close of the 23:00 bar); weekly decision = Monday 00:00 UTC (weekly close).
  Signals use only data known at the decision time; fills at the decision close price.
- Costs: 10 bps per side on traded notional + actual funding on held notional (long pays positive funding, short receives).
- Positions are held in units between decisions; a coin is traded only when its target weight changes (no daily rebalancing noise).
- Windows: SELECTION 2022-03-01 → 2025-10-31; TEST 2025-11-01 → 2026-10-11 (untouched); also LAST3 2026-07-11 → 2026-10-11.
- Benchmark: equal-weight buy-and-hold of the three perps (and each coin alone) in the same windows.

## Hypotheses, rules, grids
F1 Ratio trend (risk-on/off inside crypto). Mechanism: capital rotates BTC → alts in risk-on and back in risk-off; the ratio trends.
  Rule: pair book long ALT / short BTC when ALT/BTC close > SMA_N(ratio) of daily closes, else short ALT / long BTC; each leg 50% equity
  (combined variant: two pairs, 25% per leg). N ∈ {10, 20, 50, 100} days; pairs ∈ {ETH/BTC, SOL/BTC, both}. 12 cells.
F2 Cross-sectional rotation, market-neutral. Mechanism: relative strength persists (flows chase winners).
  Rule: long the coin with the highest L-day return, short the lowest; 50% each. L ∈ {7, 14, 28, 56}; rebalance daily or weekly. 8 cells.
F3 Cross-sectional strength + own trend (directional). Mechanism: the strongest coin in an uptrend leads; the weakest in a downtrend
  bleeds most. Rule (daily): LONG leg = strongest coin by L-day return if its own L-day return > 0; SHORT leg = weakest coin if its own
  L-day return < 0; 50% notional per active leg. L ∈ {7, 14, 28, 56}; variant ∈ {long-only, short-only, both}. 12 cells.
F4 Dispersion / correlation regime filter on F2 (daily rebalance). Mechanism: cross-sectional momentum only pays when coins decouple.
  Rule: F2 active only when (a) dispersion = cross-sectional std of L-day returns > its trailing 365-day median, or (b) mean pairwise
  30-day correlation of daily returns < its trailing 365-day median; otherwise flat. L ∈ {14, 28}; filter ∈ {a, b}. 4 cells.
F5 Weekly structure (per coin, directional, 1% equity risk). Mechanism: weekly close breaks of multi-week ranges start trends.
  Rule: at the weekly close, LONG if weekly close > highest weekly close of the prior N weeks; SHORT if < lowest of the prior N weeks.
  Structural stop = lowest weekly low (long) / highest weekly high (short) of the last M completed weeks, fixed at entry, checked on hourly
  high/low (fill at the stop, or at the bar open if gapped through). Exit also on the opposite signal. Size = 1% equity / stop distance,
  capped at 1.0x equity notional per coin. N ∈ {4, 8, 13}; M ∈ {2, 4}; cross-asset filter ∈ {off, on}
  (on: long only if the coin's 28-day return is not the lowest of the three; short only if not the highest). 12 cells.
F6 Lead–lag (BTC → ETH/SOL, hourly). Mechanism: BTC is price-discovery leader; alts catch up.
  Diagnostic: selection-period OLS of alt fwd h-hour return on BTC past k-hour return and alt past k-hour return.
  Rule: when the BTC k-hour return z-score (90-day) exceeds ±Z and the alt's k-hour residual (alt − beta·BTC, beta = 30-day rolling)
  lags in the opposite direction, enter the alt in BTC's direction for h hours, 50% notional per trade (one trade per alt at a time).
  k ∈ {1, 4}; h ∈ {4, 24}; Z ∈ {2, 3}. 8 cells (both alts in one book).

## Wallet metrics
Hourly equity curve; Sharpe on daily returns (×√365); total return, max drawdown, trade count (entries), win rate (per closed trade,
net of costs), exposure. Reported for SELECTION, TEST and LAST3 for every cell.

## Selection criterion (fixed)
Within each family: the cell with the highest SELECTION Sharpe among cells with ≥ 30 selection-period trades (F5: ≥ 20).
Overall pick: the family winner with the highest SELECTION Sharpe. Only the overall pick and the six family winners are claimed;
all other test numbers are shown for transparency (neighbourhood check), not used for selection.
Current read (2026-10-11): ratios vs SMAs, weekly HH/HL structure, return ranks 7–365d, dispersion/correlation, and each family winner's
live position.
