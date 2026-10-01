# Operator utilities

Scripts here are small, explicit checks or snapshot collectors. They should be
read-only by default and must not become a second research orchestrator or
runtime state store.

- `run_test_matrix.ps1` — smoke/research/runtime/dashboard/strategy/governance/
  mechanism/all test suites;
  disables pytest cache and Python bytecode for the run.
- `install_validation_dependencies.ps1` — installs the research-only
  VectorBT/Backtrader validation overlay and runs its read-only preflight.
- `run_test_matrix.ps1 -Suite strategy` — checks the five-candidate arithmetic,
  evidence, source-gate and fail-closed validation contracts.
- `clean_workspace.ps1` — dry-run by default; with `-Apply`, removes only
  generated cache directories and never touches runtime state, reports or data.

The independent engine overlay is intentionally separate from the live/shadow
runtime.  After installing it, run `tools/run_independent_signal_replays.py`
to produce hash-checked raw-signal manifests; a package import by itself is
never treated as replay evidence.
