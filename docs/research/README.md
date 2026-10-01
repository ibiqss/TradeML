# Research workspace

Research code is kept in `analysis/strategy_factory/`. The authority is
[`RESEARCH_PROTOCOL.md`](../RESEARCH_PROTOCOL.md), not a legacy script's name
or a report labelled PASS. A complete executable blueprint and v2 plan are
required before an authoritative historical trial.

## One registered execution path

1. Register the immutable plan with `research_governance register`.
2. Create an execute request containing exactly `registration: {path, sha256}`
   and a preregistered `trial_id`.
3. Call `research_governance execute <request.json>`. This claims the trial
   durably **before** raw-input loading, model fitting or engine execution.
   Do not manually call `claim` and then `execute` for the same trial.
4. When the complete preregistered roster is terminal, call
   `python -m analysis.strategy_factory.registered_trial_reporting <request.json>`.
   This seals all outcomes and publishes the canonical JSON/Markdown report.
5. Validate the explicit report path with `research_governance validate`.
   Finish method-specific gates on that exact selected receipt/identity.

`claim` remains a low-level accounting API, not an extra prerequisite for the
registered runner. Repeating `execute` for a terminal trial retrieves its
outcome; it does not start another trial. A pending interrupted claim is
accounted for as an error, never reexecuted. An unclaimed remaining roster
member prevents terminal reporting/sealing. Errors consume budget and remain
evidence. Changed source/rules/scope need explicit new preregistration; do not
reseal a campaign or silently overwrite a historical report.

Authoritative v2 artifacts live under `analysis/research_protocol/`:
`plans/`, `registrations/`, `trial_receipts_v2/`, `trial_results_v2/`,
`train_observations_v2/`, `reports_v2/` and selected-trial replay stores.
The downstream orchestrator binds that report in `analysis/runs/<run_id>/`.
`analysis/reports/` contains human indexes/legacy exports, not a second ledger
or a filename-selected winner. `work/verification/` is local verification
scratch; ignoring it in Git does not delete it or relocate canonical evidence.

Only statically supported candidate/version adapters can execute. The older
mechanism v1 lane and legacy acceptance/search tools are not alternative v2
runners. No new engine, strategy search, risk-profile change, shadow bundle
or server activation is authorized by a filesystem cleanup.

`REPORT_CONTRACT_PASS` means identity/accounting/report structure checked,
not profitable, causally proven, risk-approved or shadow-ready. All required
historical gates must explicitly pass before shadow observation; live is
separately authorized. See the
[2026-10-01 raw-trio evidence index](../../analysis/reports/three_reference_raw_migration_20261001_diag13.md)
for actual executed results versus unresolved gates. It is not an approval.

Before a new run, validate every required source over the registered consumed
warmup and scope, and pin the coverage evidence in the plan. A last-180-day
tail diagnostic from `data/market_data_coverage.py` is not proof of two-year
coverage. Failed/missing required inputs stay blocked or non-comparable;
do not silently forward-fill a gap or reinterpret it as zero.

Liquidation evidence has two intentionally separate roles:

- historical COIN-M `liquidationSnapshot` is a stale mechanism-teacher label;
- prospectively collected USD-M `forceOrder` is an event-sparse 1000 ms
  snapshot stream.

Neither is interchangeable with a complete historical USD-M liquidation tape.
