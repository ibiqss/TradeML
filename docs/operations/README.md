# Operations

Operational commands live in `deploy/`; small read-only checks live in
`scripts/`. Runtime state is under `logs/runtime/<runtime_id>/` and must be
preserved across a process restart or computer shutdown.

Before any runtime start, inspect the freeze and bundle preflight output. A
failed preflight is a safety state, not a reason to bypass the check.

Current generic operation is described in
[RULE_PIPELINE_RUNBOOK](../RULE_PIPELINE_RUNBOOK.md). Only an admitted bundle
with the exact registered profile, source closure, all scientific gates and
computed runtime safety can feed `live_trading.rule_worker`. Collector/worker
startup and remote activation require their own authority; documentation
updates do not start either service or lift the freeze.

The worker runs conditional paper execution against observed market records,
not real exchange orders. Keep its unique runtime ownership, persisted
decisions/quantities, dedup state and preregistered forward-window boundaries
across restart. Use the SQLite snapshot API rather than copying only a live
database while omitting its WAL. A changed consumed-data snapshot, program,
profile or pinned helper invalidates continuity; do not mutate a bundle or
reuse an old acceptance receipt to hide the change.

V2 concurrent legs share wallet limits and pending-order reservations; they
are not separately funded accounts. Feedback is a new immutable governance
artifact, not automatic parameter adaptation, portfolio reallocation or live
promotion. No active candidate or deployment is implied by passing code tests.
