# Fear & Greed (alternative.me) as crowd-sentiment signal — results (2026-10-13)

Exploration only, not evidence. Plan: `PLAN.md` (written before any outcome, followed unchanged). Tool: `tools/agent_fng_study.py`.
Full grids and pick details: `results.json`. Data: `data/snapshots/fng_20261013/` (sha256 of both files verified against `manifest.json`
inside the tool before use).

## Data / timing
- 3173 daily rows 2018-02-01 → 2026-10-13; only stamps ≥ 2022-01-01 used; one missing day since 2022 (2024-10-26, filled once).
- Rows stamped 00:00 UTC of day D; the D value appears around D 00:00. Conservative rule applied: value stamped D used only from the
  D+1 00:00 decision (≈ 24 h stale). First decision 2022-01-02; 90-day z defined from 2022-03-02.
- No vintage history: provider revisions are possible and untestable.

## Reference (recomputed)
CROWD_MA200 (A): selection +363.9% / Sharpe 1.42 / DD −25.3% / 489 entries; test +51.4% / 1.41 / −17.8% / 125; last 3m +2.7% / 0.58 / −7.0% / 33.
EW(A+B+C) 2023-03 → 2025-10: +56.0% / Sharpe 1.26 / DD −10.1%.

## Picks (pre-registered plateau rule)
Periods: selection 2022-03-01 → 2025-10-31; test 2025-11-01 → 2026-10-11; last 3m 2026-07-11 → 2026-10-11. Entries summed over 3 coins.

| Hypothesis / pick | selection | test (11 m) | last 3 m | corr basket sel / test | corr A sel / test | verdict |
|---|---|---|---|---|---|---|
| H1 contrarian, z90 k=2.0, hold 3d (plateau 0.01) | −0.9% / 0.13 / −44.2% / 90 | −24.4% / −1.10 / −29.6% / 18 | −23.2% / −2.93 / −25.7% / 3 | −0.21 / −0.40 | −0.12 / −0.34 | REJECT (Sharpe < 0.5) |
| H2 level t=25, SIZE_1.5 (plateau 1.35) | +350.0% / 1.38 / −23.9% / 489 | +50.9% / 1.40 / −18.9% / 125 | +2.2% / 0.50 / −6.7% / 33 | 0.72 / 0.83 | 0.99 / 0.99 | REJECT (Sharpe 1.38 ≤ 1.42; DD better) |
| H3 Δ7 contrarian, k=2.0, hold 3d (plateau 0.34) | −6.2% / 0.06 / −43.0% / 114 | −8.6% / −0.47 / −20.6% / 27 | −13.2% / −2.39 / −16.2% / 6 | −0.24 / −0.32 | −0.26 / −0.27 | REJECT (Sharpe < 0.5) |

EW(A+B+C+new) Sharpe on 2023-03 → 2025-10: H1 1.29, H3 1.27 vs 1.26 — passes only because the leg is negatively correlated; irrelevant since
the Sharpe gate fails.

## Grid picture (selection only)
- H1 (24 configs): none with selection Sharpe ≥ 0.5; best single 0.25 (z k=2.0, h=1). Level-threshold contrarian is negative on most of the grid
  (fading extreme fear/greed lost money in 2022-2025).
- H3 (36 configs): 3 with Sharpe ≥ 0.5 (best 0.60, Δ7 contrarian k=2.0 h=1), isolated — plateau max 0.34.
- H2 (36 configs): 0 beat A on both Sharpe and DD. SIZE variants are ~0.99 correlated with A (Sharpe 1.27–1.39); FILTER variants
  (keep A only when F&G agrees) collapse to Sharpe −0.31…0.54 — much of A's edge sits on days where F&G does *not* agree, so F&G does not sharpen A.

## Caveats
- F&G is market-wide and partly built from price momentum/volatility; it is not an independent crowd-positioning measure.
- One-day staleness rule is conservative; a fresher timing was not tested (by plan).
- Test numbers are informational; no re-pick was done after seeing them.
