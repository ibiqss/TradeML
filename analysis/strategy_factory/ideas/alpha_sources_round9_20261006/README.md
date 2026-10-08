# AS9 — complementary raw portfolios

Four raw cases are preregistered: two new mechanism baskets and two exact
source-eligibility-matched price-ablation baskets. They are not four independent
alpha discoveries. The registered roster is
`analysis/research_protocol/plans/alpha_sources_round9_20261006/registered_roster.json`
(SHA256 `de2c17dc427a8c62b5769fd53a4a06d67d06359c22a4bd1eeb3833de30ed380a`).

The B2 basket combines the original six-hour OI-repair and regime-counterflow
LONG recipes. B3 adds the original narrow six-hour BTC SHORT-transfer recipe.
Their small positive TRAIN cohorts failed the prior minimum observation count;
none is approved. Their returns are not added together to predict this basket.
The maintained portfolio interpreter executes every component and arbitration
through the actual common wallet, stops, funding and position lifecycle.

All children use identical union context, clock and six-hour exit contracts.
That can change data eligibility compared with the parent programs, so each
child has a new candidate identity/version/hash. Priority is locked before any
new raw execution: OI_REPAIR, REGIME_COUNTERFLOW, then BTC_SHORT_TRANSFER.
There is one net position per symbol, no same-symbol hedge and no missing-data
fallback. Suppressed and conflicting decisions remain in the all-bar trace.

The two paired ablation baskets retain identical features, inputs, source
eligibility, priority, timing and economic settings. OI ablation removes its
source setup and current-flow confirmation; the other two remove only the
declared source setup. The paired baskets are separately executed raw, not
constructed by subtracting or combining existing trade ledgers.

Only the locked TRAIN cohort selects at most one family: 80 closed trades,
finite net PF >= 1.10, positive net bps, complete/reconciled lifecycle and net
bps above the exact paired basket. Ranking is TRAIN net bps, then candidate ID.
All four cases must be terminal first; there is no confirmation/OOS fallback.
All historical evaluation and holdout periods have already been seen.

Risk is unchanged: 10,000 USDT diagnostic cash, 10 USDT margin x5 = 50 USDT
notional per trade, 2% mark stop, fee/slippage 5 bps each per side, actual cash
funding, three shared-wallet positions and the original reserve/exposure/DD
limits. This is not 200-USDT economic acceptance or a 20,000-USD forecast.
The preregistered 1000 random and 1000 calendar MC paths are not computed evidence.
Source receipts, funding completeness, intrabar execution and exchange facts
remain unresolved. Contract PASS never implies alpha, shadow or live permission.

This work changes proposal JSON/docs only. No Python, data, feature, gate,
provider, engine, policy, risk-limit, server or live changes are authorized here.
Native processes are ordinary CLI workers, not subagents or new chats.

## Terminal checkpoint — 2026-10-06 15:52 UTC

All four durable attempts ended ERROR, despite valid error-report contracts.
Missing-selection float NaN cannot enter the strict all-bar decision hash.
These are not strategy losses or comparable PnL. Receipts/errors are preserved;
no automatic retry, reseal or parent-profit transfer. Existing synthetic tests
passed3/3 but miss this negative case. Read-only diagnosis:
work/verification/as9_portfolio_no_selection_nan_diagnosis_20261006_v1.json.
Error summary: analysis/research_protocol/rounds/as9_20261006/raw_screen_error_summary_v1.json.
Separate maintainer approval is pending; sources have not been edited.
