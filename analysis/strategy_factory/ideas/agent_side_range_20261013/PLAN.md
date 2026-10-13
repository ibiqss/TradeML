# Sideways range-edge reversal with confirmation — PLAN (written 2026-10-13, before any test outcome)

Status: EXPLORATION_ONLY_NOT_EVIDENCE. Tool: `tools/agent_side_range_study.py`. No runtime, no config, no commits.

## Data / windows / costs
- BTC, ETH, SOL Binance USD-M perps; hourly features from `tools/combo_context_study.build()` (known-time index; nothing before 2022-01-01).
- Selection: 2022-03-01 -> 2025-10-31. Test (untouched): 2025-11-01 -> 2026-10-11. Also reported: last 3 months 2026-07-11 -> 2026-10-11.
- 10 bps per side on every position change + actual hourly funding. Sizing: +-1/3 equity per coin (gross <= 1x), same accounting as `crowd_basket.daily_book`
  (position decided on the close known at t, earns from t to t+1h).

## Shared SIDEWAYS definition (exact)
Daily closes = close known at 00:00 UTC. ER14_t = |C_t - C_{t-14}| / sum_{k=1..14} |C_{t-k+1} - C_{t-k}|. Coin-day D is SIDEWAYS if ER14 at 00:00 of D < 0.25.
Intraday decisions use the ER14 of the latest known 00:00 close.

## Rules (hourly decisions at known times)
Side s = -1 at the upper edge (fade up-move), +1 at the lower edge. New entries only while the coin is SIDEWAYS; exits are evaluated every hour regardless of regime.
ATR = 30-day std of hourly log returns * sqrt(24) * close (daily-vol proxy), frozen at entry.

Entry families (N = lookback days):
- E1 ZONE: hi/lo = max high / min low over the last N*24 hourly bars (inclusive). pos = (c-lo)/(hi-lo). Short if pos >= 0.85, long if pos <= 0.15.
  Target = range mid (hi+lo)/2 at entry. Stop = close beyond the entry edge by 0.5 ATR.
- E2 RECLAIM (limit-like): prior range = high/low over bars [t-N*24-24, t-24). Short if max high of last 24 bars > prior hi and close back < prior hi
  (long mirror). Target = prior-range mid. Stop = close beyond the last-24h extreme by 0.5 ATR.
- E3 ATR BAND: m = mean hourly close over N days. Short if (c-m)/ATR >= 1.5, long if <= -1.5. Target = m at entry. Stop = close beyond m +- 2.0 ATR (entry values).

Confirmation (one of, s = trade side):
- C0 none
- CC crowd leaning into the move: s * mean24(global_ls_z) < 0
- CP derivatives stretched: s * funding_z < 0 and s * premium_z < 0
- CF taker flow fading: s * (taker_buy_4h - taker_buy_4h_med30) > 0 (buyers fading at the top / sellers fading at the bottom)
- CO OI building into the edge: oi_24h_z > 0
Missing confirmation inputs => no entry.

Exit: first of target touched (close crosses target), stop (close beyond stop), or time stop T hours. After a stop-out, no new entry on that coin in the same direction for 24h.

Grid: E in {E1,E2,E3} x N in {10,20} x C in {C0,CC,CP,CF,CO} x T in {48,96} = 60 configs. No other parameters.

## Selection criterion
Selection-period (2022-03-01 -> 2025-10-31) daily Sharpe of the standalone book, requiring >= 40 trades.
One candidate per entry family (E1, E2, E3) = the config with the highest selection Sharpe; additionally reported: plateau = median selection Sharpe of the
config's neighbours (same E, C; other N / T), which must also be > 0 for me to call the candidate robust (reported, not an admission criterion).

## Admission rule (fixed, from the task)
A candidate is admitted if, on the SELECTION period:
1. total return > 0 over 2022-03-01 -> 2025-10-31, AND its PnL summed over SIDEWAYS coin-days > 0;
2. daily-return correlation with the current EW basket (A=CROWD_MA200, B=TOP_FOLLOW, C=ARCH_TREND_LONG; EW = (A+B+C)/3) is < 0.3;
3. EW basket with it added ((A+B+C+D)/4) has a higher selection Sharpe than (A+B+C)/3.
Because B (top-trader) and the basket exist only from 2023-03-01, rules 2-3 are evaluated on 2023-03-01 -> 2025-10-31.

## Reporting
For each candidate and the basket with/without it: selection / test / last 3 months total, Sharpe, max DD, trades; PnL split SIDEWAYS vs non-SIDEWAYS
coin-days (sum and bps per coin-day); correlation with the basket. Anything added after seeing test results is labelled POST-HOC.
