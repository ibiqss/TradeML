# Crowd signal sources — plan (written 2026-10-13 before any outcome was computed)

Status: exploration only, not evidence. Tool: `tools/agent_crowd_sources_study.py` (new file).
Question: is there a better or complementary crowd/positioning signal than the baseline P1 crowd contrarian
(`tools/agent_positioning_study.py`, L=24, k=0.5)? Only data coverage (non-null shares per quarter) was inspected
before this plan; no returns or signal outcomes.

## Execution (identical to P1, functions imported from `tools/agent_positioning_study.py`)
- Features: `tools/combo_context_study.build()` (known-time hourly grid, as-of max age 2h, 90-day z with 30-day min).
  Extra columns are built in the new tool with the same `cc.read/cc.known/cc.z` helpers and the same 5m->+5m known-time shift.
- Daily decision at the 00:00 UTC known time, held 24h, each coin +-1/3 equity, 10 bps/side, actual funding
  (`to_weights`, `run_weights`, `summary`, `side_split` reused unchanged). BTC, ETH, SOL; nothing before 2022-01-01.
- NaN signal -> flat.

## Coverage / windows
- Global account L/S (crowd): valid from 2022-03 -> own selection window 2022-03-01 -> 2025-10-31.
- Taker L/S volume ratio: sparse before 2022-07 -> own selection window 2022-09-01 -> 2025-10-31.
- Top-trader account and position L/S: sparse in 2022, complete from 2023-01-01 -> own selection window 2023-03-01 -> 2025-10-31.
- **Common selection window (used for the pick): 2023-03-01 -> 2025-10-31.** P1 is reported on it too.
- Test (untouched): 2025-11-01 -> 2026-10-11. Last 3 months: 2026-07-11 -> 2026-10-11.

## Definitions
`mean_L(x)` = rolling mean of the last L hourly known values (min L/2). `c` = mean_24(global_ls_z) (= P1's c).
- `ta_z` = 90d z of top-trader ACCOUNT L/S (count_toptrader_long_short_ratio).
- `tp_z` = 90d z of top-trader POSITION L/S (= `toptrader_z` in build()).
- `tk_z` = 90d z of the 24h mean of log(taker long/short volume ratio) (hourly means of the 5m values).

## Candidates (mechanisms) and exact rules (side = +1 long, -1 short, 0 flat)
- **C1 top-trader account level.** Top 20%-by-margin accounts counted: either still a crowd (contrarian) or informed (follow).
  x = mean_L(ta_z). dir=contra: short if x > k, long if x < -k. dir=follow: the opposite.
- **C2 top-trader position level.** Position-weighted top traders = closest to "smart money" in this data.
  x = mean_L(tp_z); same two directions.
- **C3 taker aggression.** Persistent aggressive market buying (selling) = crowd chasing; at the daily horizon the
  aggressor exhausts (contra) or flow persists (follow). x = tk_z with L in {24, 72} meaning tk_z built on 24h or 72h means.
- **C4 crowd minus top-trader-account divergence.** Retail accounts longer than large accounts = retail is the marginal
  long that gets flushed. d = mean_L(global_ls_z - ta_z). Short if d > k, long if d < -k. (P2 already covered the
  position-weighted version with the opposite sign convention; not repeated.)
- **C5 levered crowd.** Crowd extreme only counts when leverage confirms it. Base = P1 side with c and threshold k.
  conf=funding: keep a short only if funding_z > t, a long only if funding_z < -t.
  conf=oi: keep the side only if oi_72h_z > t (new positions are being opened). Otherwise flat.
- **C6 crowd piling in (change, not level).** dc = c - c.shift(H) (change of the 24h-mean crowd z over H hours).
  Short if dc > k, long if dc < -k.
- **C7 composite (contrarian).** s = mean of the available among {c, z(dc_72), tk_z_24} (z(.) = 90d z; at least 2
  of 3 present). Short if s > k, long if s < -k.

## Grids (small)
- C1, C2, C3: dir in {contra, follow} (categorical) x L in {24, 72} x k in {0.5, 1.0, 1.5}  -> 12 pts each
- C4: L in {24, 72} x k in {0.5, 1.0, 1.5} -> 6
- C5: conf in {funding, oi} (categorical) x k in {0.5, 1.0} x t in {0.0, 0.5} -> 8
- C6: H in {72, 168} x k in {0.25, 0.5, 1.0} -> 6
- C7: k in {0.25, 0.5, 0.75, 1.0} -> 4
Total 60 points. All grid points are reported on the test window.

## Selection criterion (common selection window 2023-03-01 -> 2025-10-31 only)
1. Within each candidate: grid point with the highest plateau Sharpe = median daily Sharpe (365) of the point and its
   immediate neighbours along the ordered (non-categorical) dimensions, on the common window. Require >= 30 trades in
   the common window, otherwise next best.
2. **Pre-registered best source** = the candidate whose chosen point has the highest plateau common-window Sharpe.
   It is called "better than P1 in selection" only if its common-window Sharpe exceeds P1's (L=24, k=0.5) on the same window.
3. **Pre-registered complement for blending** = among candidates whose chosen point has common-window Sharpe >= 0.5,
   the one with the lowest daily-return correlation with P1 on the common window.
   BLEND = 50/50 average of the P1 and complement weight vectors per coin (gross stays <= 1x).
4. Nothing is re-selected after seeing the test; anything added later is labelled post-hoc.

## Reported per candidate (chosen point) and for P1
Own-window and common-window selection, test (last 11 months), last 3 months: total / Sharpe / max DD / trades /
win rate; side split (long-only vs short-only) for selection and test; per-coin return for selection and test;
daily-return correlation with P1 (common window and test). Plus buy-and-hold.

## Outputs
`analysis/strategy_factory/ideas/agent_crowd_sources_20261013/results.json`, `RESULTS.md`.
