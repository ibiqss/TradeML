# Strategy Ideas Inbox

This folder is for raw strategy ideas only.

Rules:
- Files here are not loaded by the 1h workbench.
- An idea is not a strategy until it is promoted into `../blueprints/` and fills the full blueprint contract.
- Incomplete ideas must not be backtested.

## Mechanism-only research lane

The lower-capacity research agent is restricted to the mechanism lane described
in `docs/MECHANISM_AGENT_HANDOFF.md` and `docs/RESEARCH_PROTOCOL.md`. Its only
write surface is a declarative proposal under
`mechanism_proposals/`; it must not write Python, backtest/data/feature/cost
logic, validation gates, campaign state, reports, shadow bundles, live
configuration, or CSV exports.

Every proposal must be processed by the sealed central pipeline (`check`, then
`run`, then `verify`). A proposal without a central receipt is UNRUN and has no
metric, candidate status, shadow permission, or promotion meaning. Failures and
errors remain in the immutable campaign record. When the registered budget is
exhausted, stop; do not rename a proposal, reset a campaign, or create a new
campaign to obtain another trial. Capability gaps are recorded for the
maintainer instead.
