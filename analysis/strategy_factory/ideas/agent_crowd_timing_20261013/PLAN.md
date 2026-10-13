# Crowd contrarian — timing / exit / sizing / risk overlay — plan (written 2026-10-13 before any outcome was computed)

Status: exploration only, not evidence. Tool: `tools/agent_crowd_timing_study.py` (new file).
Baseline: P1 crowd contrarian from `tools/agent_positioning_study.py` (L=24, k=0.5, daily 00:00 UTC, held 24h, +-1/3 per coin).
The signal is kept fixed (Binance global ACCOUNT L/S 90-day z, `global_ls_z` from `tools/combo_context_study.build()`);
only how it is traded is changed. No new outcome other than the already-published P1 numbers was seen before this plan.

## Data, timing, execution (identical to P1)
- Hourly known-time grid from `combo_context_study.build()`; BTC, ETH, SOL; nothing before 2022-01-01 (z needs 30d warm-up).
- A decision at known time t uses only values indexed <= t; the position executes at `close[t]` and earns close[t]->close[t+1]
  minus actual funding settled in (t, t+1]. Hourly constant-weight mark-to-market, 10 bps per side on every weight change.
- Coin sleeve weight = mult x 1/3 of equity (mult = 1 for equal sizing).
- Windows: selection 2022-03-01 -> 2025-10-31; test 2025-11-01 -> 2026-10-11; last 3 months 2026-07-11 -> 2026-10-11.

## Position engine (state machine per coin, evaluated at decision times)
c(t) = mean of global_ls_z over the last L hours (min periods L/2).
- Flat: enter short if c > a, long if c < -a.
- In a short: flip to long if c < -a; else exit to flat if c < b. (Long mirrored: flip if c > a; exit if c > -b.)
- Minimum hold 24h: no exit/flip before the position is >= 24h old (for daily cadence this is automatic).
- c missing -> flat. Before 2022-03-01 -> flat.
- b = a reproduces the baseline's "re-evaluate every decision" rule (with D=24, L=24, a=0.5 it equals P1 exactly; verified in code).

## Hypotheses
- H1 cadence: the crowd z moves intraday; deciding every 4h/1h enters earlier and exits closer to normalisation. Cost: churn
  (controlled by the 24h minimum hold and hysteresis).
- H2 hysteresis: contrarian pressure lasts until the crowd normalises; holding until c crosses b < a captures more of the
  unwind and trades less.
- H3 smoothing: 12h reacts faster, 72h is less noisy.
- H4 sizing: a more extreme crowd (|c|) carries a larger expected unwind; inverse-volatility sizing equalises risk across
  coins/regimes and should cut drawdowns.
- H5 risk overlay: a protective stop limits the tail when the crowd is right (trend continuation); a drawdown brake limits
  regime losses.

## Stage A — timing grid (54 points), equal sizing, no overlay
D (decision cadence, h) in {24, 4, 1} x L in {12, 24, 72} x a in {0.5, 1.0} x b in {a, a/2, 0}.
Cadence 24 = hour 00 UTC; 4 = hours 0,4,..,20; 1 = every hour.

## Stage B — sizing (applied to the Stage-A pick), 4 points
- S0 equal: mult = 1.
- S1 proportional: raw = |c| at sizing time.
- S2 inverse volatility: raw = 1 / sigma30 (std of hourly log returns over the last 720h, known at t).
- S3 = S1 x S2.
For S1..S3, mult = raw x kappa, kappa a constant per scheme fitted so that the mean gross |mult| over the selection window
equals that of S0 for the same timing (gross-matched, selection data only), then capped at 2 (= 2/3 of equity per coin).
Sizes are set at entry and re-set at every 00:00 UTC (no intraday resizing).

## Stage C — risk overlay (applied to the Stage-A+B pick), 5 points
- R0 none.
- R1/R2 protective stop at k x ATR from the entry close, k in {2, 3}; ATR = 14-day mean of the 24h true range (rolling,
  from hourly bars known at entry). Checked on every hourly close; exit at that close. After a stop, re-entry in the same
  direction is blocked until the engine would itself have exited (c crosses b); the opposite side is allowed.
- R3/R4 drawdown brake: shadow equity = the un-braked Stage-A+B strategy; if its drawdown from peak (known at t) is worse
  than X, all weights x 0.5 until it is back above -X; X in {15%, 25%}; evaluated at the pick's decision times.

## Selection criterion (selection window only; nothing is re-selected after the test)
- Stage A: highest plateau Sharpe = median of daily Sharpe (annualised, 365) of the point and its immediate neighbours along
  each axis (D ordered 24,4,1; L ordered 12,24,72; a; b ordered a, a/2, 0). Require >= 30 trades in selection.
  Tie rule: if another eligible point's plateau is within 0.05, prefer the lower selection max drawdown among those.
- Stage B and C: highest selection Sharpe (no plateau, ordinal/categorical choices); within 0.05 Sharpe of the best, prefer
  the lower selection max drawdown. S0 / R0 are the defaults when they are within that tie band.
- The final pick = A+B+C. It is reported on the test window and the last 3 months regardless of outcome, next to P1.

## Reported (pick and P1 baseline)
Selection, test (last 11 months), last 3 months: total / Sharpe / max DD / trades / win rate / annual turnover / mean gross;
cost sensitivity at 20 bps per side; long-only and short-only split; per-coin return; by year.
Diagnostics (not used for selection, labelled as such): every Stage-A grid point on the test window (distribution), each
Stage-B scheme and Stage-C overlay applied directly to the P1 baseline timing (one factor at a time).

## Outputs
`analysis/strategy_factory/ideas/agent_crowd_timing_20261013/results.json`, `RESULTS.md`.
