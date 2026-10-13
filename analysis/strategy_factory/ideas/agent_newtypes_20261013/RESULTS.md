# New data types — results (2026-10-13, exploration, not evidence)

Plan: PLAN.md (written before outcomes). Tool `tools/agent_newtypes_test.py`; raw `agent_newtypes.json`.
Data `data/snapshots/newtypes_20261013/` (manifest.json with sha256). Total % / Sharpe / max DD. SOL uses BTC's series.

## Free data found
| source (no key) | series | history |
|---|---|---|
| Coin Metrics community v4 | BTC, ETH: FlowInExNtv/USD, FlowOutExNtv/USD, SplyExNtv/USD, CapMVRVCur, AdrActCnt (+ fees, tx counts) | BTC 2011-, ETH 2015- → 2026-10-12, daily; published ~27 h (max 33.5 h) after day start; current vintage, exchange labels retrospective |
| Coin Metrics community | SOL: price/market cap/volume only — **no SOL flows** | — |
| Deribit history API | every option trade with iv, index_price, mark_price, direction, amount | 2022-01 → now; ~15–40k trades/day/currency → full download ≈ 50k+ requests; **sampled**: first ≤1000 trades after 00/08/16 UTC (3 req/day; 87–94 % of windows truncated at 1000, i.e. each window covers ~0.5–3 h) |
| Deribit public | option **open interest** / mark_iv per instrument (`get_book_summary_by_currency`) | **current only — not backfillable** |
| Deribit public | `get_historical_volatility` = realised vol, ~2 weeks; DVOL already used | — |
| Deribit SOL_USDC options | exist but thin (~$0.5M/day volume) | — |

## Chosen points (plateau on selection 2022-03 → 2025-10; test 2025-11 → 2026-10-10; last 3 m 2026-07-11 →)
| rule | params | selection | test (11 m) | last 3 m | grid test >0 | corr w/ basket | admitted |
|---|---|---|---|---|---|---|---|
| FLOW (net exchange outflow z → long) | k 1.0, H 1, long-only | +53.4 / 0.75 / −20.8, 149 tr | **−6.1 / −0.34 / −13.2** | −2.6 | 7/12, median +7.3 | 0.21 (C 0.37) | **no** (basket Sharpe 1.26 → 1.17) |
| SKEW (25Δ put−call iv z high → long) | k 1.0, H 5, long-only | +99.2 / 0.69 / −39.4, 90 tr | **−18.0 / −0.42 / −32.4** | −2.4 | 9/12, median +8.3 | 0.03 | yes (1.26 → 1.74) |
| PCR (put/call volume z high → long) | k 1.0, H 1, long-only | +2.0 / 0.20 / −57.9, 294 tr | **−10.5 / −0.31 / −33.1** | +0.9 | 1/12, median −11.1 | −0.02 | yes (1.26 → 1.52) |

Basket EW(A,B,C) without: selection (2023-03 →) +56.0 / 1.26, test +26.5 / 1.46 / −9.5, last 3 m +7.7.
With SKEW: test +15.7 / 1.40 / −4.9, last 3 m +5.2. With PCR: test +17.6 / 1.60 / −5.5, last 3 m +6.0. With FLOW: test +17.9 / 1.28.

## Reading
- All three chosen legs lost money in the untouched test. SKEW and PCR passed the pre-set admission rule only because a near-zero-correlation
  leg with positive selection mean mechanically lifts an EW basket's Sharpe; in test they diluted return (+26.5 → +16–18 %).
  The admission rule is too permissive (PCR: selection +2 %, DD −58 % was admitted). **Recommendation: do not add any of them.**
- SKEW is the most interesting: "put skew rich → long" is 9/12 positive in test, low correlation with everything (0.03), but the chosen
  5-day hold had a −32 % test DD; shorting when calls are rich (two-sided) is negative in selection (greed persists).
- FLOW two-sided variants were +28…+43 % in test, but selection chose long-only — not a basis to switch (post-hoc).
- 36 grid points, 3 rules: treat everything as one more family of tries.

## Caveats
Options features come from a sample (~3×1000 trades/day), F≈index (no forward), iv from trades not marks. Coin Metrics flows are revised
history with retrospective exchange labels (look-ahead possible); a live system would see flash values with different labels. SOL mapped to BTC.

## Forward recording spec (not backfillable)
- Deribit `public/get_book_summary_by_currency?currency={BTC,ETH}&kind=option` (+ `currency=USDC` filtered `SOL_USDC-*`), **hourly at :00 UTC**,
  store raw per instrument: instrument_name, open_interest, volume, volume_usd, mark_iv, mark_price, underlying_price, underlying_index,
  bid/ask, creation_timestamp (+ fetch time). Derive put/call OI ratio, 25Δ skew from mark_iv (constant 30-day interpolation), term structure.
- Coin Metrics community daily FlowInExNtv/FlowOutExNtv/SplyExNtv for BTC/ETH: fetch **daily at 12:00 UTC** and store each vintage with
  fetch time and `-status` fields, to get point-in-time (flash) values instead of revised history.
- Optional: Deribit option trades continuous (websocket `trades.option.{BTC,ETH}.raw`) to replace the sample with full-day volume/skew.
