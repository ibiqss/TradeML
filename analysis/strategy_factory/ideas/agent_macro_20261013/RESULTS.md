# Macro event days (FOMC, CPI) — results (2026-10-13)

Exploration only, not evidence. Plan: `PLAN.md` (written before outcomes; sha256 in the JSON). Evidence:
`agent_macro_report.json` (tools/agent_macro_study.py), `agent_macro_posthoc_h4.json` (tools/agent_macro_posthoc.py, post-hoc).

## Calendar
`data/snapshots/macro_events_20261013/events.csv` + `manifest.json` (tools/agent_macro_calendar.py). Every date parsed from fetched
pages: FOMC from federalreserve.gov fomccalendars.htm (direct fetch), CPI from the BLS archived-release list (bls.gov returns 403
to scripts → web.archive.org `id_` copy; release date taken from the archive file names), 08:30 ET confirmed on the BLS
schedule page. Nothing from memory. 2022-01 → 2026-10-11: 38 FOMC + 56 CPI = 94 events (Oct-2025 CPI never published; Sep-2025 CPI on
2025-10-24). Notation vote 2025-08-22 excluded. In the study window (from 2022-03-01): selection 30 FOMC + 44 CPI,
test 7 + 10, last 3 months 2 + 3 (73 distinct event days in selection: CPI and FOMC both on 2024-06-12).

Descriptive: |move| from the last pre-release close to +2h is ~2.6–2.8x a same-hour non-event day (BTC 134 vs 49 bps,
ETH 186 vs 65, SOL 240 vs 93). Events do move prices; the question is whether the direction is predictable.

## Pre-registered picks (net of 10 bps/side + funding; t clustered by event date)
| pick | selection: coin-events, mean net, t | book Sharpe sel / 11m / 3m | corr w. A+B+C (sel) | EW A+B+C+X sel Sharpe (base 1.44) | verdict |
|---|---|---|---|---|---|
| H1 pre-event crowd fade (z24 ±1.0, 48h) | 87, +61 bps, t 0.50 | 0.27 / −1.37 / −2.74 | 0.22 | 1.36 | rejected |
| H2 post-event drift (2h sign, 48h) | 222, −55 bps, t −0.84 | −0.40 / 0.50 / −0.18 | −0.01 | 1.07 | rejected |
| H3 reversal of large first move (≥1.5σ, 24h) | 111, −54 bps, t −0.75 | −0.44 / −0.54 / −0.04 | 0.02 | 1.21 | rejected |
| H4 CROWD_MA200 flat on event days | — | 1.49 / 1.34 / 0.74 (DD −23.4 / −18.1 / −6.4) | — | — | passes the fixed rule mechanically; not supported (below) |

Test (11m) event stats: H1 15 coin-events −154 bps (t −1.16); H2 51, +45 bps (t 0.54); H3 18, −58 bps (t −0.79).
H1 non-event control (same rule, 12/17 UTC, days ≥ 3 days from events): selection +6 bps (t 0.34, n 2177) — the event
version (+61 bps, t 0.5) is not distinguishable from it, and flips negative in the test.

Sensitivity (event-level, selection): no H1/H2/H3 grid cell reaches t ≥ 2 (best: H1 z24 1.5/48h +119 bps t 0.80 on 37 → test
−255 bps t −2.2; H2 k1/72h +74 bps t 0.83 → test −80). H1 on funding_z: −120…−143 bps in selection.

## H4 in detail
CROWD_MA200 repro matches the reference exactly (1.42 / −25.3%). Flat on the 73 event days: selection Sharpe 1.49, DD −23.4%
(beats 1.42 / −25.3%); half size 1.46 / −23.9%. But: A's mean PnL on event days in selection −8.7 bps vs +14.2 bps other days
(t −0.43; FOMC days +6, CPI days −21). Post-hoc placebo (1000 draws, zeroing A on weekday-matched random non-event days within
±60 days): mean Sharpe gain +0.074 vs real +0.094, p = 0.42 for the Sharpe gain, p = 0.40 for the DD gain, p = 0.21 for both.
Test: worse (1.34 vs 1.41, DD −18.1 vs −17.8); last 3 months slightly better (0.74 vs 0.59, 5 event days).
→ The rule technically clears the pre-set bar, but the improvement is what removing any ~73 random weekdays gives; we do not
recommend adopting it.

## Caveats
Few events (74 in selection, 17 in test); 3 coins per event are highly correlated, so the effective sample is the event count.
Pre-release entry is one hour before the release (E0 = floor(R − 1 min)), so H1 carries an hour of pre-event drift. Book Sharpe for
sparse legs is computed over all calendar days. Basket here is EW A+B+C over 2022-03 → 2025-10 (crowd_basket.py used 2023-03+),
base selection Sharpe 1.44.
