# AS10 — native pre-shock volatility repair

Sixteen raw trials are preregistered: eight mechanism recipes and eight exact
warmed-up price-repair comparators. The registered roster is
`analysis/research_protocol/plans/alpha_sources_round10_20261006/registered_roster.json`
(SHA256 `70ed962e3044de7e5092414928c42ec80dfd896e9e884d64dde9b19d5489ce04`).
Prepared roster SHA256:
`54022dd42d308aae65daa08d3e811720f0cd2358b20965e91fae7dc1578edf5e`.
All 109 unique pinned inputs were verified unchanged before raw execution.

The question is whether a price repair following an unusually large adverse
native return retains after-cost information beyond ordinary price repair.
The grid is LONG/SHORT, one/three-hour shocks and three/six-hour fixed exits.
Every alternative is a counted trial, not an independent alpha discovery.
Previous generic reversal, pressure and price-shock hypotheses are disclosed;
the AS8 relative-rank rejection does not establish this mechanism's success.

For current decision bar t, shock return ends at t-1 and starts at t-n-1.
Its historical mean and standard deviation use 72 observations ending at
t-n-1, before the shock interval. The score is centered by that mean and
divided by that standard deviation. The mechanism needs an opposing return
and signed score <= -2. This is a fixed anomaly condition, not a Gaussian tail
probability; overlapping three-hour returns are not iid observations.
Current directional candle body and one-hour close return confirm the repair.

The comparator removes only the anomaly cutoff. Its features, finite volatility
warmup, shock direction, trigger, confirmation, clock and economic settings are
identical. History requirements are 74/78 bars respectively; missing/nonfinite
history, nonpositive std or invalid raw data blocks both roles. Neither score
nor eligibility uses future prices or a post-shock volatility estimate.

This pure OHLCV definition uses maintained `tradebotu_rule_program_v1` grammar
and `rule_program_economic_v6` inside the current central research-v2 registry.
It is not the obsolete mechanism-v1 runner, a new engine, an implicit upgrade
to registered context-v7, or an assertion of historical receipt provenance.
The unchanged registered financial profile is v2 and explicitly pins the common
wallet and concurrency; no legacy financial-v1 profile is silently upgraded.

All sixteen terminal cases precede TRAIN-only selection: at least 80 closed
TRAIN trades, finite net PF >= 1.10, positive net bps, complete/reconciled
lifecycle and net bps above the exact comparator. Select at most one family
by descending TRAIN net bps, then candidate ID. Seen historical evaluation
and holdout periods remain seen, with no OOS candidate fallback.

Risk remains 10,000 USDT diagnostic cash, 10 USDT margin x5 = 50 USDT notional,
2% mark stop, fee/slippage 5bps each per side, actual cash funding, max3 common
wallet positions and the original reserve/exposure/DD/aggregate-stop-risk limits.
This is not 200-USDT acceptance, a 20,000-USD forecast or shadow/live permission.
The locked 1000 random/1000 MC paths are unexecuted until TRAIN selection;
all scientific, PIT, economic and portfolio gates remain separate.

Only proposal JSON/docs were authored. No Python, engine, feature, gate,
provider, data, risk-limit, server or live changes. Native bounded CLI workers
are not subagents or new chats. Prior receipts, errors and reports are preserved.

## Terminal checkpoint — 2026-10-06 15:43 UTC

All16 raw cases terminated with valid native report contracts and no coordinator
errors. All8 mechanism TRAIN results were negative, netPF0.465–0.633; zero TRAIN
finalists, no confirmation/OOS rescue and no actual random/MC/control claims.
Summary: analysis/research_protocol/rounds/as10_20261006/raw_screen_summary_v1.json.
Human report: analysis/reports/alpha_sources_round10_20261006_v1.md.
Session19642 exited. Do not replay/reset this registered batch.
