# Order-flow / money-flow agent — RESULTS (2026-10-13, exploration, not evidence)

Plan: [PLAN.md](PLAN.md) (written before any outcome). Tools: `tools/agent_flow_cache.py`, `tools/agent_flow_bt.py`,
`tools/agent_flow_posthoc.py` (post-hoc only). Raw: [agent_flow_results.json](agent_flow_results.json),
[agent_flow_posthoc.json](agent_flow_posthoc.json).

Wallet: 1/3 equity notional per coin (max 1x gross), 4h decisions, 10 bps/side, actual funding.
Selection 2022-03-01 → 2025-10-31; test 2025-11-01 → 2026-10-11; last 3m 2026-07-11 → 2026-10-11.

## Comparators

| | selection | test 11m | test Sharpe / maxDD | last 3m |
|---|---:|---:|---:|---:|
| Buy & hold 1/3 each | +131.5% | **−32.7%** | −0.49 / −58% | +37.0% |
| Price-only TSMOM L/S (not flow) | +38.1% | **+31.8%** | 0.83 / −37% | +13.4% |

## Pre-registered family winners (selection Sharpe → untouched test)

| family | params | sel total / Sharpe | test 11m total / Sharpe / maxDD / trades / win | last 3m |
|---|---|---:|---:|---:|
| **F4 large vs small traders (overall pick)** | N72 k1.5 LS | +87.0% / 1.39 | **−21.4%** / −2.65 / −25.6% / 145 / 32% | −3.9% |
| F6 composite money-flow score | k0.5 LS | +206.3% / 1.36 | **+20.1%** / 0.85 / −16.1% / 218 / 40% | +4.2% |
| F7 trend confirmed by flow | k0.25 LO | +117.1% / 1.09 | −8.8% / −0.31 / −20.8% / 127 / 36% | +6.5% |
| F5 stablecoin liquidity | g0.005 LO | +150.3% / 0.77 | −13.3% / −0.31 / −21.4% / 24 / 33% | +1.0% |
| F1 spot-led vs perp-led CVD | N72 k1.5 LO | +25.9% / 0.55 | −6.9% / −0.62 / −12.7% / 88 / 44% | +4.7% |
| F3 ETF flow (2024+) | 20d LO | +55.5% / 0.53 | +8.0% / 0.41 / −23.5% / 19 / 37% | +33.7% |
| F2 Coinbase premium | none eligible (fails a selection half) | | | |

All 52 configs: test median −12.8%, 23% positive. The pre-registered overall winner (F4) failed hard; every F4
config was negative in test (Sharpe −0.9 … −3.3), i.e. the large-trade signal flipped sign in the new regime.

## F6 composite (runner-up by 0.03 selection Sharpe) — POST-HOC diagnostics

- Test P&L is BTC-only (BTC leg +76%, ETH −4%, SOL −2%) and short-side (short trades Σ +0.87 vs long −0.19).
- Daily correlation with price-only TSMOM in test 0.60; TSMOM alone made more (+31.8%). Flow adds no proven edge over price.
- 20 bps/side cost: selection +67%, test +3.8% (Sharpe 0.28) → turnover-sensitive (218 trades in 11 months).
- Ablation: dropping the large-trade component lifts test to +27% but collapses selection to −5% (that component carried
  the selection result); dropping Coinbase premium or ETF turns the last 3m negative.
- Circular-shift timing null on test (1000 draws): p = 0.012 — positioning timing beats random shifts in this bear year,
  but one window, one coin.
- Monthly test: +12.8% (Nov), −8.6% (Apr), +14.0% (Jun), +7.0% (Aug); lumpy.

## Current flow read (data end 2026-10-11 00:00 UTC)

| | perp CVD 72h z | spot CVD 72h z (24h) | CB premium z | large≥$50k 72h (live, z vs 90d) | ETF 5d / 20d | stable 30d | F6 score S | F6 pos |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| BTC | −0.56 | +0.90 (+1.0) | +0.35 | −2.0% of vol (≈ −0.9) | −$679M / +$1.95B | +0.8% | +0.27 | flat |
| ETH | −0.76 | +0.76 (+3.8) | −1.38 | −2.0% (≈ −1.2) | −$542M / −$131M | +0.8% | −0.16 | flat |
| SOL | −0.62 | −0.33 (+1.0) | −0.87 | −3.2% (≈ −1.4) | (BTC proxy) | +0.8% | −0.18 | flat |

Live large-trade numbers come from the server flow_1h table (matches the historical file on 272 overlapping hours).
No family is in a strong signal now; F6 at k 0.5 is flat on all three.
