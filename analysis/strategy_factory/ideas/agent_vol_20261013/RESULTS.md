# Volatility / options-implied information — results (2026-10-13, exploration, not evidence)

Plan: PLAN.md (written before outcomes). Tools: `tools/agent_vol_study.py` (pre-registered grid, raw `agent_vol_results.json`),
`tools/agent_vol_posthoc.py` (POST-HOC diagnostics, raw `agent_vol_posthoc.json`).
Book: daily decision 00:00 UTC, entry at that close, 3 coin sleeves, w = s × 30% / σ̂, |w| ≤ 2, 10 bps × |Δw| + actual funding.
SOL implied vol = BTC DVOL × (SOL rv90 / BTC rv90) proxy; SOL DVOL percentile/change = BTC's.
Equal-weight buy-and-hold (no costs): selection +88.8%, last 11 months −33.5%, last 3 months +36.6%.

## Pre-registered pick (highest selection Sharpe among family winners)
A2: trend (tsmom) long-only, implied-vol sized, flat when VRP ≤ −0.10.

| window | total % | Sharpe | max DD % | trades | win | avg gross |
|---|---:|---:|---:|---:|---:|---:|
| selection 2022-03 → 2025-10 | +62.7 | 1.20 | −10.7 | 207 | 33% | 0.15 |
| **test 2025-11 → 2026-10-11** | **+3.2** | 0.35 | −7.9 | 58 | 36% | 0.16 |
| last 3 months | +5.9 | 1.34 | −5.2 | 26 | 31% | 0.33 |

It is essentially plain long-only trend (A1 long-only: selection Sharpe 1.14, test +5.5%); the VRP gate adds nothing measurable.
Now: flat in all three coins.

## Family winners (selection rule) and family test spread
| family | winner | sel Sharpe / % | test % (Sharpe, DD) | last 3m % | family test median, share > 0 |
|---|---|---|---|---|---|
| A trend + vol info | VRP gate −0.10, long-only | 1.20 / +62.7 | +3.2 (0.35, −7.9) | +5.9 | +6.9%, 14/14 |
| B fear spike / crush, long | crush d=0.05, H=14 | 0.38 / +13.6 | −13.6 (−1.40, −15.2) | −1.6 | −3.0%, 6/15 |
| C vol-regime switch | dvol_pct90 ≥ 0.7 → fade 72h | 0.50 / +29.2 | +21.0 (1.07, −11.6) | +5.0 | +24.3%, 6/6 |
| D implied-compression breakout | none eligible (13–17 selection trades < 20) | ≤0.96 / ≤+8.9 | +2.3…+2.6 | 0 | — |
| E ETH–BTC IV spread pair | 90d, fade | 0.31 / +3.7 | −6.1 (−2.26, −6.9) | −3.5 | −4.0%, 1/4 |
| reference A0 (tsmom both sides, realised-vol sized) | — | 0.62 / +47.8 | +32.4 (1.39, −12.4) | +7.1 | — |

Implied-vol sizing did not beat realised-vol sizing (A1 both sides vs A0: selection Sharpe 0.53 vs 0.62, test +26.5% vs +32.4%).
In this bear the two-sided books (A both, C) made money; the long-only selection winner did not, because the selection
window was bull-heavy.

## POST-HOC (seen after test; not selectable)
- Best test config by hindsight: C with state "VRP < 0 → fade 72h return, else tsmom": test +59.6% (Sharpe 2.39, DD −8.8),
  last 3m +20.8%, but selection Sharpe only 0.35 (+18.0%). The 7d-lookback twin: test +43.9%, selection 0.19.
- Decomposition: its mean-reversion leg (VRP < 0) alone = selection −0.8% (Sharpe 0.02), test +20.2% (Sharpe 1.49,
  win 66%), last 3m +15.0% (Sharpe 3.56). The leg only works in the current regime. VRP < 0 days rose from 10–20% of days
  (2023) to 30–38% (2025–26), i.e. the market has been realising more than options priced and then mean-reverting.
- Test monthly for C/vrp/72h: 10 of 12 months between −2.6% and +17%; Feb and Aug 2026 carry ~28pp. Top-5 days ≈ half of the summed return.

## Current read (data end 2026-10-11 00:00 UTC)
| coin | IV | rv30 | VRP | DVOL pct90 | DVOL 24h / 7d | rv7/rv90 (pct365) | tsmom |
|---|---:|---:|---:|---:|---|---|---:|
| BTC | 37.0% | 33.8% | +3.2 | 0.58 | +1.6% / +4.5% | 0.89 (0.44) | 0 |
| ETH | 50.4% | 44.7% | +5.7 | 0.48 | +2.3% / +3.8% | 0.90 (0.49) | −0.5 |
| SOL (proxy) | 56.5% | 54.8% | +1.7 | 0.58 | (BTC) | 0.91 (0.50) | 0 |
ETH–BTC IV spread z(90d) −0.37 (neutral). All VRPs positive and small; DVOL mid-range and drifting up slightly.
Historical bucket for "DVOL pct mid, VRP > 0" (selection, pooled, n=744): next-14-day realised vol ≈ 1.05 × rv30
(no strong expansion signal; low-pct/VRP>0 bucket was 1.12), mean |14d move| 10.4%, mean 14d return +3.1% vs ≈ +1.8% all buckets
(the selection window had an upward drift, so treat as weak).
Implication: options do not price a shock; no fear-spike or VRP<0 state is active, so the post-hoc MR leg is flat now and
the regime switch sits in trend mode (small ETH short, BTC/SOL flat).
