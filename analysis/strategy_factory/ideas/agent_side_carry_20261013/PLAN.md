# Sideways carry / funding / basis legs — PLAN (written 2026-10-13 before any outcome was computed)

Status: exploration, not evidence. Tool: `tools/agent_side_carry_study.py` (pre-registered part). Anything added after the first run
goes to `tools/agent_side_carry_posthoc.py` and is labelled POST-HOC.

## Windows, data, conventions
- BTC, ETH, SOL; no data before 2022-01-01. Selection 2022-03-01 → 2025-10-31; test 2025-11-01 → 2026-10-11 (untouched);
  last 3 months 2026-07-11 → 2026-10-11.
- Hourly known-time grid and features from `tools/combo_context_study.py` (`build()`): perp close, `fund_hourly` (settled
  Binance funding, known at ceil(settle,1h)), `funding_7d`, `funding_z`, `premium_z`, `basis_z`; spot close via `cc.known`.
- Decisions once a day at 00:00 UTC known time, using only rows with known time ≤ decision time. Position held from the next hour.
- Costs: 10 bps per side per leg on turnover; actual Binance funding paid/received hourly on the perp leg.
  Per-coin notional = 1/3 of book equity (gross ≤ 1x per leg).
- **SIDEWAYS (shared):** daily closes at 00:00 UTC known time; ER14 = |c_t − c_{t−14}| / Σ_{k=1..14}|c_{t−k+1} − c_{t−k}|;
  coin-day D is SIDEWAYS if ER14 at D 00:00 < 0.25 (ex-ante state, the same value the rule may use).
  Sideways split of a strategy = sum of per-coin daily PnL on that coin's sideways days vs the rest.
  Basket-level split (basket has no per-coin legs): a day is SIDEWAYS if ≥ 2 of 3 coins are sideways.

## Capital accounting
- Perp-only legs: return on capital = return on equity as simulated (notional ≤ equity).
- Spot-long/perp-short (and reverse): simulated return is on notional N. Capital = spot N (fully funded) + perp margin 0.5·N
  → return on capital = notional return / 1.5 (primary). Also reported: margin 1.0·N (÷2).
- Reverse carry (spot short) assumes spot borrow cost 10%/yr on spot notional (no local borrow data; assumption).
- Bybit-vs-Binance funding spread (two perps): capital = 2 × 0.5·N = N (÷1). Price PnL between the two perps is NOT modelled
  (no Bybit prices locally) — approximation, flagged.
- Basket admission tests use the capital-based (÷1.5 / ÷1) series.

## Families and grids (small, fixed)
F1 CARRY (delta-neutral, spot long / perp short; hysteresis on Binance funding_7d annualised = funding_7d·365/7):
  open long-carry when f7a ≥ θ (and gate), close when f7a < 0 or gate off. two-sided variant also opens reverse carry
  (spot short / perp long) when f7a ≤ −θ, closes when f7a > 0 or gate off.
  θ ∈ {5%, 10%, 20%} × gate ∈ {NONE, SIDEWAYS} × side ∈ {LONG_CARRY, TWO_SIDED} = 12 configs.
F2 FUND_MR (perp only, against the side paying extreme funding, only entered on sideways coin-days):
  funding_z ≥ k → short; ≤ −k → long; position = side of the latest trigger in the last H days (trigger requires SIDEWAYS).
  k ∈ {1.0, 1.5, 2.0} × H ∈ {1, 3} days = 6 configs.
F3 PREM_MR (perp only): same as F2 with premium_z instead of funding_z. k ∈ {1.0, 1.5, 2.0} × H ∈ {1, 3} = 6 configs.
F4 BASIS_DN (delta-neutral basis convergence): basis_z ≥ k on a SIDEWAYS coin-day → spot long / perp short;
  basis_z ≤ −k → spot short / perp long (borrow 10%/yr); exit when basis_z crosses 0 or after 7 days. k ∈ {1.5, 2.0, 2.5} = 3.
F5 XEX_FUND (Bybit vs Binance funding): d7 = 7-day mean of (Bybit − Binance) funding per day, annualised; open short perp on
  the higher-funding venue / long on the lower when |d7a| ≥ θ, close when sign flips. Gate ∈ {NONE, SIDEWAYS} ×
  θ ∈ {5%, 10%} = 4 configs. Funding of both venues counted; 2 legs × 10 bps per side.
Total 31 configs.

## Selection (selection period only)
Per family, plateau score = mean selection Sharpe of the config and its immediate neighbours along the threshold axis
(θ or k; other axes fixed). Family winner = max plateau score. Ties → lower turnover.

## Admission rule (fixed, applied to each family winner)
Admitted iff on the SELECTION period: (1) total return > 0; (2) sum of PnL on sideways coin-days > 0; (3) daily-return
correlation with EW(A+B+C) < 0.3 (A = CROWD_MA200, B = TOP_FOLLOW from `tools/crowd_basket.py`, C = ARCH_TREND_LONG from
`strategy_rotation_20261013/library.parquet`); (4) EW(A+B+C+leg) selection Sharpe > EW(A+B+C) selection Sharpe.
Equal-risk check (inverse-vol weights estimated on selection, 4 legs vs 3) is reported; if it disagrees with (4) this is flagged
but does not change admission. At most one delta-neutral funding-carry leg (F1 or F5) may be admitted into the combined basket:
if both pass, the one with the larger EW gain is kept. Combined basket = EW of A, B, C and all admitted legs.

## Report
For every config: selection / test / last-3m total, Sharpe, max DD (capital basis), trades (entries), exposure share,
sideways vs non-sideways PnL. For winners and baskets with/without: same, plus correlation with the basket (selection and test).
Outputs: `side_carry.json`, `leg_series.parquet`, `RESULTS.md` in this folder.
