# Structural research repairs — 2026-10-01

This repair changes code/contracts, not strategy rules, historical reports,
registrations, risk-profile limits or server/live state. Existing proofs must
not be rehashed/resealed to pass the changed implementation.

## Report successors

Every current gate publisher uses `gate_evidence_update` with an immutable,
hash-bound parent report. The existing governance validator attests the parent,
enforces the exact declared delta and recomputes the child's gate evidence.
All central `CHECKS` names are supported, not just WF/independent signal.

Raw-control publication uses the same parent/delta boundary with
`single_artifact_evidence_successor_v1`; its reference is report content under
`artifacts.selected_raw_control_successor`, not a competing root lineage
marker. Later gate updates preserve it. Raw replay/provenance is independently
validated. Legacy root-marker reports remain readable and their raw evidence
is preserved when a new child references them. A raw artifact cannot alter
checks, metrics, selection or other artifacts; gate updates cannot alter
unrelated evidence. Neither publisher changes scientific statuses to PASS
merely because publication succeeds.

The fixed-candidate prospective-observation branch explicitly rejects raw-control
successor content in either envelope. It cannot skip raw-evidence validation by
taking the observation validator's early return; this experiment mode has no
supported selected-training-trial raw-control replay contract.

## Executable definitions

`tradebotu_strategy_identity_v2` adds immutable `definition_inputs`, a mapping
from consumed rule-artifact kind to SHA-256: LONG source/exclusion rules and
SHORT quantile source. Registration and execution verify it against the exact
registered inputs. Changing a rule artifact requires a different identity and
new immutable registration; changing market data does not change this rule
identity. The plan preparation script and template emit v2.

Historical identity v1 payloads retain their exact serialization/hash and can
be parsed when inspecting old registrations. They cannot start a new canonical
trial with unbound rule inputs. No historical payload is silently upgraded.

## LONG pure rules

LONG production calculations no longer read/write feature caches in mutable
DataFrame attrs. A copied/sliced/corrected snapshot is calculated from its own
data and index. Existing stale attrs are ignored; equations and thresholds are
unchanged.

The rule vocabulary, numeric/boolean types, non-negative temporal shifts,
exclusion scopes/modes/operators/features and finite thresholds are checked
before calculation. Unsupported semantics produce `CAPABILITY_REQUIRED`, not
an implicit no-filter, OR or <= fallback. Registration checks current LONG
rule artifacts, and the captured-byte adapter validates them before building
market features. Independent verification remains separately implemented.

## Regression coverage

`tests/test_research_architecture_regressions.py` retains the adversarial cases
from the structural audit, including mixed publisher orders and unrelated
evidence tampering. Existing raw-control recomputation tests still reject
forged replay values after the report-envelope migration. The research and
governance test matrices include these cases.

Tests use synthetic temporary data. Passing these tests does not declare any
of the three actual strategies scientifically validated or shadow-ready.

## Final verification

| Run | Passed | Skipped | Failed/errors |
|---|---:|---:|---:|
| Research matrix | 607 | 5 | 0 |
| Governance matrix | 606 | 2 | 0 |
| Post-guard governance v2, architecture, identity and layout tests | 181 | 1 | 0 |
| Runtime matrix after the final guard | 183 | 0 | 0 |
| Smoke matrix after the final guard | 61 | 0 | 0 |

These suites overlap; their counts are not a unique total. The two broad
matrices were run against frozen sources before the final fixed-observation
raw-control guard. The 181-test run rechecked its affected contracts and all
33 architecture regression cases after that guard. In particular, the new
early-return counterexample failed before the patch and passed afterwards.
Windows skips concern POSIX link/unlink crash states and case-sensitive
filesystem behavior; these cases were not claimed as executed on Linux.

JUnit outputs under `.test_artifacts/` are
`architecture_repair_research_final_20261001.xml`,
`architecture_repair_governance_final_20261001.xml`,
`architecture_repair_post_guard_20261001.xml`,
`architecture_repair_runtime_final_20261001.xml` and
`architecture_repair_smoke_final_20261001.xml`.

Scoped `git diff --check` passed for repair files. The pre-existing worktree,
including unrelated historical-report whitespace and archival changes, was
preserved; this repair does not claim that the entire Git tree is clean.
No commit, push, server activation, risk-profile selection or historical
strategy evaluation was performed.
