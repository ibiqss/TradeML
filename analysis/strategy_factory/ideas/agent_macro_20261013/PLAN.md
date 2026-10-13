# Macro event days (FOMC, CPI) — pre-registered plan (2026-10-13)

Written after building the calendar and before computing any return around events. Exploration only, not evidence.
Universe Binance USD-M perp BTC/ETH/SOL, data 2022-01-01 → 2026-10-11 (nothing earlier). Features from
`tools/combo_context_study.build()` (known-time hourly grid: value at t = known at t; `close[t]` = close of bar [t-1h, t)).

## Calendar
`data/snapshots/macro_events_20261013/events.csv` (builder `tools/agent_macro_calendar.py`): FOMC statement 14:00 ET on the
last meeting day (federalreserve.gov fomccalendars.htm, direct fetch); CPI 08:30 ET (BLS archived CPI release list via
web.archive.org; bls.gov blocks scripts). DST via America/New_York. Notation vote 2025-08-22 excluded. All dates fetched.

## Timing (fixed)
- R = release time UTC. E0 = floor(R − 1 min, 1h): FOMC 18:00/19:00 UTC → E0 = 17:00/18:00; CPI 12:30/13:30 → E0 = 12:00/13:00.
  E0 is strictly before the release; everything used at E0 is known at E0.
- Post-release first move over k hours: m_k = close[E0+k]/close[E0] − 1, known at E0+k; entry at close[E0+k].
- Trade with entry known time t and hold H: per coin-event net = side·(close[t+H]/close[t] − 1) − 0.002 − side·Σfunding(t, t+H].
- Book: per coin weight ±1/3 (gross ≤ 1x), position active on bars known t+1 … t+H, 10 bps per side on |Δpos|, funding charged
  hourly; if a new event trade starts while one is open on the same coin, the new one replaces it. Daily sum across coins.

## Periods
Selection 2022-03-01 → 2025-10-31; untouched test 2025-11-01 → 2026-10-11 ("last 11 months"); last 3 months 2026-07-11 → 2026-10-11.

## Hypotheses and the pre-registered pick (one pick each; grids are sensitivity only)
- **H1 pre-event crowd fade.** Mechanism: retail positioning that is extreme going into a scheduled volatility event is more
  likely to be flushed. At E0, z24 = 24h mean of `global_ls_z` (same signal as CROWD_MA200). z24 > +1.0 → short, z24 < −1.0 → long;
  enter close[E0], hold **48h**. Sensitivity: |z24| ∈ {0.5, 1.0, 1.5} × H ∈ {24, 48, 72}; alt signal `funding_z` ±1.5.
  Mechanism control: identical rule at the same UTC hour on non-event days (≥ 3 days from any event); report event − control.
- **H2 post-event drift.** Mechanism: macro surprises are absorbed over days (slow cross-asset repricing). side = sign(m_2) per coin,
  enter close[E0+2], hold **48h**. Sensitivity: k ∈ {1, 2, 4} × H ∈ {24, 48, 72}.
- **H3 post-event reversal.** Mechanism: the first reaction overshoots in thin/levered crypto books. Only if |m_2| ≥ 1.5·σ_h·√2
  (σ_h = 30-day hourly log-return std at E0): side = −sign(m_2), enter close[E0+2], hold **24h**. Sensitivity: thresholds {0, 1, 1.5, 2}, H ∈ {12, 24, 48}.
- **H4 CROWD_MA200 de-risk on event days.** Mechanism: events add noise unrelated to the crowd signal. CROWD_MA200 exactly as
  `tools/crowd_basket.crowd_ma200`, but the 00:00-UTC daily position is set to **0** on any UTC day containing a release
  (calendar is scheduled in advance → no look-ahead). Sensitivity: 0.5x on event days.

## Statistics
Event counts per kind/period; per-coin-event net mean, t clustered by event date (`combo_context_study.clustered_t`), split
FOMC/CPI; daily-book total / Sharpe (√365) / max DD per period.

## Admission (fixed, from the brief)
New standalone leg (H1–H3): [selection Sharpe ≥ 0.5 OR (mean net per event > 0 AND clustered t ≥ 2 AND ≥ 30 coin-events) in
selection] AND selection daily correlation with the EW A+B+C basket < 0.3 (A = CROWD_MA200, B = TOP_FOLLOW, C = ARCH_TREND_LONG
from `strategy_rotation_20261013/library.parquet`) AND adding it at equal weight (EW A+B+C+X) raises the basket's selection Sharpe.
H4 counts only if its selection Sharpe > 1.42 AND max DD better than −25.3% (and better than our reproduction of A).
Test / last-3-month numbers are reported but not used for any choice. Four picks tested; no multiple-testing correction beyond
reporting this count.
