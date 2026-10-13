# New data types (options positioning + on-chain exchange flows) — plan (2026-10-13, written BEFORE any outcome)

Exploration only, not evidence. Tool: `tools/agent_newtypes_test.py`. Data: `data/snapshots/newtypes_20261013/` (manifest.json).
Only data coverage (rows / first / last) was inspected before this plan; no returns, ICs or correlations.

## Data and causal timing
- **Coin Metrics community (no key), BTC & ETH, daily**: FlowInExNtv, FlowOutExNtv, SplyExNtv. Row stamped day D covers D 00:00–24:00 UTC.
  Measured publication (AssetEODCompletionTime, Jul–Oct 2026): median ~27 h after D 00:00, max 33.5 h → **value of day D used at the
  00:00 UTC decision of D+2** (one extra day of lag). Values are the current vintage (retrospective exchange address labels) — not point-in-time.
- **Deribit option trades (history API, no key), BTC & ETH, sampled**: per day the first ≤1000 option trades after 00:00, 08:00 and 16:00 UTC.
  Only trades with timestamp < D 23:00 UTC are used → **value of day D used at the 00:00 UTC decision of D+1**.
- **SOL has neither** (Coin Metrics community has no SOL flows; Deribit SOL options are thin) → **SOL uses BTC's series**. ETH uses ETH's.

## Rules (per coin, daily 00:00 UTC decision, ±1/3 equity per coin, 10 bps/side + real Binance funding via `tools/crowd_basket.daily_book`)
All signals are 90-day trailing z-scores (min 60 daily obs) of a daily feature; NaN → flat.
1. **FLOW (accumulation)** — `net7 = Σ_7d (FlowInExNtv − FlowOutExNtv) / SplyExNtv(t−1)`; z = z90(net7).
   Bullish trigger z ≤ −k (strong net outflows = coins leaving exchanges); bearish trigger z ≥ +k (inflows = sell supply).
2. **SKEW (contrarian fear)** — per trade: T = expiry(08:00 UTC) − trade time, Black-Scholes delta from trade iv and index price (F≈index).
   Daily skew = median iv of puts with delta ∈ [−0.40, −0.10] minus median iv of calls with delta ∈ [0.10, 0.40], DTE 14–60 d,
   ≥5 trades each side; 3-day mean; z = z90. Bullish trigger z ≥ +k (puts unusually rich = fear); bearish trigger z ≤ −k (calls rich = greed).
3. **PCR (contrarian)** — daily put/call ratio of traded amount (all expiries, sampled windows); 3-day sums; z = z90(log ratio).
   Bullish trigger z ≥ +k; bearish trigger z ≤ −k.

Trigger → position: bullish trigger → long; bearish trigger → short (two-sided variant only; long-only ignores it). Position held H days
from the last trigger (a new trigger extends; conflicting triggers net to flat).
**Grid per rule (12)**: k ∈ {1.0, 1.5, 2.0} × H ∈ {1, 5} days × {long-only, two-sided}. 36 points in total.
**Selection per rule**: plateau Sharpe on the selection window (median of the point and its one-step grid neighbours), eligible only with
≥30 trades in selection. One chosen point per rule; all three are reported (3 tries → any pass is weaker than it looks).

## Windows
- Selection **2022-03-01 → 2025-10-31**; untouched test **2025-11-01 → 2026-10-10** (end 2026-10-11 exclusive); last 3 months 2026-07-11 → 2026-10-11 (info).

## Basket admission (fixed in advance, per rule's chosen point = leg D)
Basket = EW(A CROWD_MA200, B TOP_FOLLOW, C ARCH_TREND_LONG) as in `tools/crowd_basket.py`. Because B/basket are defined from 2023-03,
correlation and basket Sharpe use **2023-03-01 → 2025-10-31**. Admitted only if all hold:
(1) D's selection Sharpe (2022-03 → 2025-10) > 0; (2) daily correlation of D with EW(A,B,C) < 0.3; (3) EW(A,B,C,D) Sharpe > EW(A,B,C) Sharpe.
Reported for each rule: selection / test / last 3 months (total %, Sharpe, max DD, trades), correlation, basket with/without D,
and the test distribution of all 12 grid points.
