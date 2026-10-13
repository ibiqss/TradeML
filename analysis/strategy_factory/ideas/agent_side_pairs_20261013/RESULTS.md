# Sideways relative value (market-neutral pairs) — RESULTS (2026-10-13, exploration, not evidence)

Plan: `PLAN.md` (written before any outcome, unchanged). Tool: `tools/agent_side_pairs_study.py`. Raw: `out/results.json`,
`out/grid.csv` (all 396 cells), daily curves `out/curve_*.parquet`. Costs 10 bps/side/leg + actual funding, beta-hedged legs,
gross ≤ 1. SELECTION 2022-03-01 → 2025-10-31, TEST 2025-11-01 → 2026-10-11, LAST3 2026-07-11 → 2026-10-11.
Sideways day (book/basket split) = average ER14 of BTC/ETH/SOL < 0.25 (≈52% of days). Basket = plain mean of A, B, C daily
returns (not the risk-scaled ~2x basket in the crowd summary, so its numbers are lower).

## Pre-registered picks (plateau of selection Sharpe, ≥30 trades)

| | SEL total / Sh / DD / trades | SEL sideways / non-sw (sum of daily ret) | TEST total / Sh / DD / trades | TEST sw / non-sw | LAST3 |
|---|---|---|---|---|---|
| **F pick (overall)**: SOL/ETH relative-crowd fade, k 0.5 | +217% / 1.27 / −29% / 142 | +74% / +55% | **−0.6% / 0.02 / −17% / 36** | **−3.3%** / +3.6% | +9.5% (Sh 2.2) |
| **P pick**: SOL/BTC spread z40, entry 1.0, crowd-confirmed | +43% / 0.61 / −17% / 32 | +11% / +31% | +7.0% / 0.90 / −7.7% / 8 | +1.6% / +5.5% | −4.4% |
| diag. P gated (RATIO_SIDE) | +3% / 0.15 / −13% / 35 | +12% / −8% | −2.2% / −0.55 / −5.6% / 10 | −2.2% / 0.0% | −5.5% |

Rules:
- F pick: each day 00:00 UTC, d = 24h-mean global L/S account-ratio z (90d) of SOL minus that of ETH. d > 0.5 → short spread
  (short SOL 1/(1+β), long ETH β/(1+β)); d < −0.5 → long spread; else flat. β = 60d OLS beta of SOL on ETH daily log returns, clip [0.5, 2].
- P pick: residual index S = Σ(r_SOL − β_{t−1} r_BTC); z = (S − mean40)/std40. Short spread if z > 1 and SOL crowd z > BTC crowd z;
  long spread if z < −1 and SOL crowd z < BTC crowd z. Exit when z crosses 0 or after 40 days (no same-side re-entry until |z| < 1).

Admission (fixed rule, selection only): **both picks formally pass** (positive, positive on sideways days, corr with basket
−0.10 (P) / +0.08 (F), basket selection Sharpe 1.44 → 1.62 (P) / 1.82 (F)). The gated diagnostic also passes formally.

Basket with/without (total / Sharpe / DD; sideways vs non-sideways sum):
| | SELECTION | TEST | LAST3 |
|---|---|---|---|
| EW(A,B,C) | +110% / 1.44 / −10.1% (sw +29%, non +49%) | +26.5% / 1.46 / −9.5% (sw +9.4%, non +15.6%) | +7.7% / 1.85 / −4.0% |
| + P pick | +95% / 1.62 / −7.1% (sw +25%, non +44%) | +21.8% / 1.61 / −6.4% (sw +7.5%, non +13.1%) | +4.7% / 1.63 / −2.9% |
| + F pick | +140% / 1.82 / −11.2% (sw +40%, non +50%) | +19.5% / 1.37 / −9.0% (sw +6.2%, non +12.6%) | +8.2% / 2.10 / −4.1% |
Test correlation with basket: P −0.13, F +0.16.

## What failed (descriptive, from the same grid; not used for selection)
- **Plain spread mean reversion (no confirmation) loses**: 108 cells, mean selection Sharpe −0.89; only 17% of all P cells were
  positive in selection. Gating to sideways days (PAIR_SIDE or RATIO_SIDE) made it *worse* (mean −0.85 / −0.51 vs −0.39 ungated).
  BTC/ETH/SOL relative prices trend more than they revert at 10–40 day horizons, also when the market is flat.
- **Funding-divergence fade** (short the leg with higher funding z): negative in 35/36 selection cells and all 36 test cells.
- **Relative crowd fade** is the only consistently positive selection family (ALL3 0.65–0.85, SOL/ETH 0.6–1.27), but in TEST it is
  ~flat to negative in most cells (ALL3 k0.5 −4.3%, SOL/ETH k0.5 −0.6%), and the F pick lost on TEST sideways days (−3.3%).

## Caveats
- The only lane result with a positive TEST (P pick, +7%) rests on 8 trades in 11 months and 32 in 3.7 years; LAST3 −4.4%.
- F pick's selection is carried by 2022 (+45%) and 2025 (+54%); TEST ≈ 0. Selection Sharpe ≠ out-of-sample edge here.
- Both "admitted" legs use the same Binance account-ratio data as basket leg A (crowd), so source diversification is limited
  even though daily-return correlation is low.
- Adding either leg at 1/4 weight lowered TEST total (26.5% → 21.8% / 19.5%); P improved TEST Sharpe and DD, F did not.
- 396 cells tried; no multiple-testing correction. Single 11-month test window.
