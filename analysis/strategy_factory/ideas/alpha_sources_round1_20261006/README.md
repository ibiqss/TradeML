# Source-first raw research round — as1_20261006

Registered batch design, not a profitability or shadow acceptance claim.
The central authority remains `docs/RESEARCH_PROTOCOL.md` / research_governance.

32 complete v2 programs/blueprints and immutable registrations were prepared:
four source questions, two explicit direction alternatives, two preregistered
timed horizons and a paired price-direction/participation comparator per recipe.
There are 16 mechanism trials and 16 comparator trials, belonging to three
source families. These are not 32 independent alpha sources.

- Q01 aggressive-flow persistence: 6h / 12h exits.
- Q02 low price response to aggressive flow, then reversal: 3h / 6h.
- Q03 price repair following OI unwind: 6h / 12h.
- Q04 OI build-up plus premium/realized-funding crowding rejection: 12h / 24h.

Comparators retain identical context bindings, warmup, newest-source blocking,
participation filters where declared, and financial contracts. They remove or
replace the directional flow/OI/premium criteria; they are price-direction
comparators, not necessarily OHLCV-only inputs. Their full raw executions are
registered research trials, not synthetic return subtraction.

Scope remains BTC/ETH/SOL 1h, 2024-09-21T16Z–2026-09-21T16Z. Training ends
2025-09-21T16Z; evaluation starts 2025-09-23T16Z; previously seen holdout starts
2026-06-04T16Z. Signal cutoff is 2026-09-19T14Z with full original-lifecycle
runoff. There are no fitted models or newly untouched historical periods.

The authorized diagnostic wallet remains 10,000 USDT, fixed 10-USDT margin x5
(50-USDT notional), 2% mark stop, 5bps fee and 5bps adverse slippage per side,
actual cash funding and the existing shared-wallet risk limits. No risk limit
was loosened. This is not the 200-USDT economic result or a 20,000-USD forecast.

Only mechanism cases can enter the train-only shortlist: at least 80 closed
train trades, finite net PF >=1.10, positive net bps, finished lifecycle and
greater train net bps than the exact paired comparator. Pick at most two
distinct source families by descending train net bps then candidate ID.
Evaluation/holdout is not used to replace a failed selected recipe.

1000 random and 1000 calendar-block MC cases, forward, timing and stress are
locked per registration; they run only after the train shortlist. Registration
of these cases is not their execution or gate PASS. All 16 checks, real
availability/execution facts and economic/portfolio acceptance remain separate.

The old 76 claims/attempts remain intact. This batch authorizes 32 additional
raw claims; errors and interruptions count. The static draft's experiment IDs
were lowercased after preflight, before any registration/market trial. No PnL
was inspected to make that administrative correction.

Immutable links:

- `round_manifest.json` — design and complete parameter/comparator roster.
- `analysis/research_protocol/plans/alpha_sources_round1_20261006/registered_roster.json`
  SHA-256 `f6776b961548fd9b3e02578a8020e581eff979b128b39ec573f97f1687b9065f`.
- `analysis/research_protocol/rounds/as1_20261006/requests/` — exact execute requests.
- Per-case report references publish under
  `analysis/research_protocol/rounds/as1_20261006/case_publications/`.

Raw historical context availability remains diagnostic / NOT_VALIDATED. No
server activation, live order client, campaign reset, engine/feature/gate code
change, or historical artifact rewrite is part of this round.
