# Order-book depth imbalance — results (2026-10-13/14, exploration only, not evidence)

Plan: `PLAN.md` (written before the run). Tools: `tools/agent_book_study.py` (pre-registered run → `agent_book_study.json`),
`tools/agent_book_diag.py` (post-hoc diagnostics, not used for any pick → `agent_book_diag.json`).

## Data and timing
- Binance bookDepth hourly aggregates, BTC/ETH/SOL, 2023-01-01 → 2026-10-10 23:00 (≈32.8k hours each, a few 1–3 day holes in 2023,
  2024-04, 2024-06, 2026-10-09). ±0.2% band only ~20% coverage (unused); ±1%/±2% full.
- Known time = hour start + 1h; `known()` with 2h staleness. Quality filter (count ≥ 60, max gap ≤ 120 s) drops ~2.9k hours per coin,
  almost all in 2025Q2–2026Q2 when Binance's snapshot gaps widened (median max-gap 89 s, up to 38% of hours > 120 s in 2026Q1–Q2).
  Results are unchanged without the filter (H1 pick sel 0.93 / test −2.43; H3 pick sel 1.18 / test 1.10).
- Earlier history: not checked successfully (data.binance.vision unreachable from this sandbox); nothing downloaded.

## Pre-registered picks (total % / Sharpe / max DD % / trades)
| | selection 2023-03 → 2025-10 | test 2025-11 → 2026-10-10 | last 3m | corr basket sel/test | corr CROWD sel/test |
|---|---|---|---|---|---|
| CROWD_MA200 (reference) | +113.9 / 1.15 / −25.3 / 350 | +51.4 / 1.41 / −17.8 / 122 | +2.7 / 0.58 / −7.0 / 32 | — | — |
| EW A+B+C basket | +56.0 / 1.26 / −10.1 | +26.5 / 1.46 / −9.5 | +7.7 / 1.85 / −4.0 | — | — |
| H1 pick: ±1%, k=1.5, **fade**, 3d hold | +25.2 / 0.85 / −13.5 / 310 | **−17.0 / −2.30 / −19.3** / 59 | +0.5 / 0.29 / −2.7 / 23 | −0.05 / −0.25 | 0.17 / −0.29 |
| H2 pick: ±1%, k=1.0, m=0.5, 1d | −0.5 / 0.07 / −21.6 / 340 | −0.9 / −0.06 / −9.2 / 73 | +4.1 / 3.65 / −1.2 / 25 | −0.08 / −0.20 | −0.14 / −0.23 |
| H3 pick: ±1%, t=0.5, disagree ×0.5 | +71.6 / 1.20 / −17.0 / 350 | +25.5 / 1.16 / −11.4 / 122 | −1.7 / −0.50 / −5.9 / 32 | 0.73 / 0.85 | 0.96 / 0.98 |

## Verdicts
- **H1** formally passes the selection-only admission (Sharpe 0.85 ≥ 0.5, corr −0.05, basket sel Sharpe 1.26 → 1.45), but the
  untouched test refutes it: −17%, Sharpe −2.3, and basket+leg test Sharpe 1.14 vs 1.46 without it. The sign flips completely:
  all 12 fade cells are negative in test, all 12 follow cells positive; fade half-year Sharpe 0.38, 4.46, 1.51, 0.69, then
  −0.65, −2.36, −1.53 from 2025-03. The flip coincides with the bookDepth snapshot-quality change. **Do not add.**
- **H2** absorption: no edge (whole grid |selection Sharpe| ≤ 0.5, plateau max 0.18). **Fail.**
- **H3** formally passes (sel Sharpe 1.20 > 1.15, DD −17.0 > −25.3), but this is mostly de-sizing: 74% of active coin-days
  "disagree" and are halved, gross exposure 0.32 vs 0.51. CROWD_MA200 scaled by a constant 0.63 gives sel 1.15 / −16.3% DD
  (better DD than the pick) and test 1.41 / −11.4%. Random gating at the same rate: pick at the 86th percentile of 50 placebos on selection
  (not significant); test Sharpe 1.16 < placebo mean 1.28 < CROWD 1.41. **Not a real improvement; do not adopt.**

## Caveats
Only ~2.7 years of selection data; depth data come from one venue and their quality changed mid-sample; 52 grid cells in total;
daily decisions only (4-hourly not tested).
