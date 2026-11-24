# G / H at 300 USD: gross cap, leverage and lot rounding — plan (2026-11-24, before results)

## Question
Live is moving from the 20 USD SOL-only trial to about 300 USD on BTC/ETH/SOL with `CROWD_LIVE_SCALE=1.5`. G (F1 x DVT) and
H (DXG = F1 x BTC fee multiplier x DVT) size themselves; on some days the three coins together need more than the margin covers
(`RESULTS_f1_fees.md`: G gross > 1 on 6.3 % of days, DXG on 10.1 %, at scale 1.0). `tools/crowd_live.py` now caps
sum |w| at the leverage (commit after this plan's tests). The fee study said: "a cap is needed and the result must be re-measured with
it". This study does that. It is a sizing measurement of existing legs, not a new alpha search.

## Data and rules (unchanged)
- Per-coin daily targets `rc.crowd_targets(s, 0.75)` (CROWD-F1), DVT exactly as `tools/f1_fees.py` (A std ratio, clip 0.25..2, shifted),
  fee multiplier `f1_fees.fee_mult` (H only). Book: `f1_fund_oi.book` (maker model, funding, costs on weight changes, 1/3 per coin).
- Per-coin live weight w = target x DVT (x fee) x 1.5 / 3, as `crowd_live.py`. Gross = sum |w|.
- Window `rc.SEL0 .. rc.END` (2022-03-01 .. 2026-10-14), periods half1 / half2 / test as research_core.

## Variants (for G and H each)
| Name | Cap | Lots |
|---|---|---|
| IDEAL | none | none |
| CAP1 | sum \|w\| <= 1 (1x), all coins scaled by one factor | none |
| CAP2 | sum \|w\| <= 2 x 0.97 (2x) | none |
| L300_CAP1 | CAP1 | 300 USD fixed equity, 0.97 buffer, floor toward zero (executor 1x path) |
| L300_CAP2 | CAP2 | 300 USD, round half-up (executor >1x path) |
| SOL_L300 | SOL only, cap 1 | 300 USD, 1x lots (reference: today's live shape at 300 USD) |

Lots: current Binance filters (BTC 0.001 / min 50 USD, ETH 0.001 / 20 USD, SOL 0.01 / 5 USD) at the decision-day close;
below min notional -> 0; rounded size > 2 x target -> 0 (executor rule). Fixed 300 USD equity (no compounding) for rounding only.
Not modelled: 4-sigma disaster stop, limit-miss market fallback, intraday liquidation (2x isolated: ~50 % adverse move).

## Reported
Sharpe, total, MaxDD, worst day, periods; share of capped days, mean cap factor; F1 net on capped vs uncapped days (do caps cut the
best days?); Sharpe cost IDEAL -> CAP1; paired gains with `research_eval.overlay_paired_gain`.

## Decision rules (fixed now)
1. Leverage: 2x (L300_CAP2) is chosen over 1x (L300_CAP1) only if all hold: paired Sharpe gain p <= 0.10; MaxDD at most 5 points
   deeper; worst day not below -15 %. Otherwise 1x + cap.
2. H vs G for live: H replaces G only if, in the chosen realistic variant, H's paired Sharpe gain over G has p <= 0.10 and is >= 0 in
   each of half1 / half2 / test. Otherwise G stays and H remains paper-watch.
3. If L300_CAP1 Sharpe of the chosen leg is more than 0.30 below its IDEAL, the report says so and no scale above 1.5 is considered.

Ledger: one row per leg (G_300, H_300), family `g300_sizing_v1`, flags SIZING_OF_G, DATA_SEEN.
Code: `tools/g300_sizing.py`. Output: `analysis/reports/g300_sizing_20261124/` (RESULTS_g300_sizing.md + raw/).
