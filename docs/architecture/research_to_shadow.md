# Research-to-shadow architecture

Status: target architecture and migration boundary, 2026-09-25. This document
defines one auditable path from a registered experiment to a paused or
explicitly permitted shadow bundle. It does not claim that every migration
adapter or scientific gate is implemented. The authoritative research process
and exact report schemas remain in `docs/RESEARCH_PROTOCOL.md`.

## Trust boundaries and ownership

| Component | Owns | Must not claim or do |
| --- | --- | --- |
| Research plan / registration | Immutable candidate, executable source hashes, data and time scope, execution profile, trial budget, selection rule | Prove a strategy works or retroactively register an explored result |
| Registered trial runner | Verify the registered inputs, claim before work, invoke the registered strategy adapter and execution engine, persist every outcome | Change identity/scope, discard failed trials, synthesize gate PASS values |
| Strategy adapter | Generate the candidate's complete per-bar decisions and declare lifecycle/risk semantics | Read future data, mutate the registered plan, bypass the shared execution engine |
| Historical data boundary | Read exact registered snapshots; validate schema, ordering, continuity, and decision-time availability | Sort away defects, infer missing source availability, silently repair data |
| Execution engine | Consume decisions and own position/order/fill/exit/cost lifecycle | Accept a preselected trade ledger as a substitute for executing a strategy |
| Evidence producers / governance | Compute method-specific evidence and validate its content, identity, and source links | Treat filenames, hashes, metadata, or same-code replay as proof of method correctness |
| ResearchRun / validation snapshot | Freeze the validated report, receipt store, source graph, ledger, and every gate state | Upgrade a report gate from caller-supplied booleans or metadata |
| Shadow bundle / runtime | Observe only the exact frozen candidate version; persist decision→order→fill→position→exit events | Rewrite strategy rules, promote live, or repair provenance silently |
| Live authorization | Separate user-approved live safety and deployment decision | Be inferred from historical research or shadow observation |

## Authoritative state flow

```text
blueprint + research_plan_v2
  → REGISTERED (immutable identity, hashes, scope, budget, selection rule)
  → TRIAL_CLAIMED (durable TrialReceipt, before data evaluation/model fit)
  → EXECUTED (strict data snapshot → registered signal producer → full execution)
  → RESULT_PERSISTED (trace + lifecycle ledger + train-only observations + hashes)
  → all claims terminal → SEALED
  → research_report_v2 assembled from sealed receipts and persisted results
  → REPORT_CONTRACT_VALIDATED (contract validity only)
  → ResearchRun freezes report, registration, receipt manifest/seal, sources,
    trace, ledger, and gate evidence
  → ValidationSnapshot copies the report's complete gate matrix and adds
    independently verified contract/runtime-safety gates
  → SHADOW_PAUSED unless every required research and safety gate explicitly PASS
  → exact-hash shadow observation; forward evidence returns to governance
  → separate live authorization (never automatic)
```

The durable receipt states are never erased. A failed, interrupted, or
unsupported trial consumes its registered budget and receives an explicit
`FAIL`, `ERROR`, `RESEARCH_MORE`, or `CAPABILITY_REQUIRED` outcome. Sealing is
allowed only after every claimed trial has a persisted terminal report outcome.
Selection is deterministic and train-only; evaluation and holdout cannot choose
the winner.

The current `research_governance execute` v2 command is a fail-closed dispatch
harness: it authenticates the canonical registration, serializes each trial's
state-check/claim/recovery/publication transaction, and persists a terminal
`CAPABILITY_REQUIRED` result when no exact candidate/version adapter is
registered. `_STATIC_ADAPTERS` is not empty: it contains one LONG and two SHORT
research-version adapters, each with raw-input execution coverage. Those
versions are not automatically interchangeable with the three deployed
reference identities. Adapter presence proves that a specific registered
version can execute under its covered contract; it does not prove deployed
identity parity, scientific validity, shadow admission, or live readiness.

## Execution and evidence contract

1. Resolve the canonical registration from disk and recheck every referenced
   input/source hash. The runner accepts no free-form override of candidate,
   version, symbols, time range, data, parameters, engine, or selection rule.
2. Persist the trial claim before loading/evaluating the candidate. Then read
   root-contained immutable historical snapshots through the strict loader.
   Missing/duplicate/out-of-order/gapped/unclosed candles block signal output.
   UTC-naive historical data require the documented compatibility adapter.
3. Run a registered, hash-matched strategy adapter from raw inputs. It must
   specify signal, entry timing, suppression, protective/time exits, sizing,
   and risk semantics supported by the shared engine. Unsupported policy stops
   with `CAPABILITY_REQUIRED`; it does not open an ad-hoc backtest engine.
4. Persist one decision (`SIGNAL`, `NO_SIGNAL`, or `BLOCKED`, with reason) per
   eligible candidate/symbol/candle. Bind decisions to input snapshot hash,
   strategy identity, and decision clock. Source `available_at` is distinct
   from bar close and `decision_at`; unknown context availability is diagnostic
   only and cannot support point-in-time PASS.
5. The execution engine owns the full order/position lifecycle and emits an
   immutable ledger with signal, order, fill, exit, costs, funding, size, and
   outcome-availability clocks. A precomputed trade list is never execution
   proof. A separate signal implementation compares the complete decision mask
   and suppression reasons; replaying the same implementation is not
   independent evidence.
6. Every result/trace/ledger/train-observation artifact binds to the exact
   receipt hash, strategy identity hash, execution profile, data snapshot, and
   engine/source hashes. Train selection metrics are recomputed from bounded
   train observations. When a plan declares `trial_specs`, that per-trial
   configuration, train-only score, and observation contract is enforced both
   before a terminal outcome is published and on every subsequent outcome
   read; a rejected result leaves the claimed budget spent but no terminal
   outcome committed. Failure output is persisted too.
7. Gate evidence is content-validated against the registered run and its
   actual decision/ledger artifacts. Missing or incomparable evidence remains
   `NOT_VALIDATED`/`NON_COMPARABLE`; metadata cannot turn it green.
8. `ResearchRun` freezes the entire evidence graph, including durable receipt
   manifest and seal. The validation snapshot copies all report checks without
   allowing caller-supplied gates to overwrite them. At runtime, the snapshot's
   gate map must exactly match the immutable run; observation also requires the
   v2 protocol and canonical decision-trace gates to pass. Skipping artifact
   verification is diagnostic-only and cannot admit observation. Runtime safety
   remains a separate evidence path.
9. A `SHADOW_PAUSED` bundle is a useful audit artifact, not permission to
   observe. Observation requires explicit PASS for every mandatory historical
   research check and runtime-safety check. Forward shadow evidence does not
   retroactively validate the historical gates and does not authorize live.

## Existing implementation versus migration target

| Area | Current boundary | Required before the path is complete |
| --- | --- | --- |
| v2 registration / identity / claim / seal / report contract | Structural contracts and tamper checks exist; `execute` provides serialized, fail-closed claim/recovery/result dispatch with immutable root-relative artifacts; one LONG and two SHORT research-version adapters are registered | Establish exact parity with the deployed three-reference identities, then bind their raw-data→decision→engine→trace/ledger→train-observation results to authoritative v2 registrations; other/unmatched versions still yield `CAPABILITY_REQUIRED` |
| Historical input | Strict OHLCV loader and candle clock exist; generic registered context tables are parsed from captured hash-verified bytes and expose explicit point-in-time status | Current reference candidate runner must use these loaders; unknown availability is diagnostic-only, and a scalar final cutoff cannot validate a multi-row history |
| Signal / execution | Registered LONG and SHORT research adapters execute raw inputs through Backtrader and bind decisions, engine output, and ledger; SHORT warm-up is an explicit all-False prefix and rolling folds are fixed-lookback, contiguous, synchronized, and checked again at prepared-input and serialized-trace boundaries | Prove the deployed reference versions match these adapters and validate the production decision→engine→trace/ledger chain for those exact identities |
| Report / run / bundle | v2 report validator; receipt manifest/seal are frozen in the run graph; the full report gate matrix is copied without caller upgrades; output retries are immutable and custom-root verified | Populate the run graph from the central runner's same-identity decision trace, lifecycle ledger, and content-validated gate evidence |
| Scientific gates | Fixed check names, evidence schemas, and some content validators exist | Real rolling refit, calendar-block portfolio Monte Carlo, timing/random controls, independent mask verification, and synchronous portfolio risk must be produced and validated on the same run |
| Shadow feedback | Content-validated SQLite capture projects exact-window decisions and lifecycle events into a hash-bound ledger; fixed-candidate finalization persists and seals the sole observation outcome; v2 report validation consumes that capture | Add a production report assembler from finalized evidence and prove restart-safe decision→order→fill→position→exit reconciliation into `ResearchRun`; this remains observation accounting, not economic PASS |
| Deployment package | Registry bundles, artifact manifest, immutable artifacts, and validation snapshot are declared and verified from a staged nonempty release | Server installation/activation remains a separate explicit operation and is not part of this migration slice |

Passing local unit tests proves only the covered component contract. A slice is
complete only when its integration test traverses the production entry point
and proves both success and fail-closed behavior under altered identity/hash,
missing decisions, missing outcomes, failed execution, restart, and stale
artifacts. No strategy, candidate, shadow release, or server is ready solely
because this architecture document or a report contract passes.

## Existing boundary and paths

- Research does not write live/runtime state.
- Immutable run outputs: `analysis/runs/<run_id>/artifacts/`.
- Reports: `analysis/reports/`; runtime state: `logs/runtime/<runtime_id>/`.
- Registration/report governance: `analysis/strategy_factory/research_governance.py`.
- Forward observation capture/finalization: `analysis/strategy_factory/three_reference_forward_evidence.py` (`freeze`, `register`, and post-window `finalize` commands).
- ResearchRun and bundle orchestration: `analysis/strategy_factory/research_orchestrator.py`.
- Shadow runtime owns observation only; promotion/live authorization is separate.
- Legacy artifacts remain readable during migration but cannot silently become
  new shadow authority.
