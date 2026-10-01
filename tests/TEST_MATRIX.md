# Test matrix

| Suite | Boundary | Command |
|---|---|---|
| `smoke` | layout/Git inventory, operator workflow contracts, dashboard API, entrypoint import | `./scripts/run_test_matrix.ps1 -Suite smoke` |
| `research` | raw adapters/engine/traces, terminal reporting, WF/MC/control/portfolio helpers, data/features/contracts | `./scripts/run_test_matrix.ps1 -Suite research` |
| `runtime` | durable store, shadow persistence/parity, live safety and bridge | `./scripts/run_test_matrix.ps1 -Suite runtime` |
| `dashboard` | layout plus dashboard API/read model | `./scripts/run_test_matrix.ps1 -Suite dashboard` |
| `strategy` | strategy gates, independent replay/source checks, backtest audit and realism | `./scripts/run_test_matrix.ps1 -Suite strategy` |
| `governance` | research governance, pipeline contracts/debugging, causality and validation foundation | `./scripts/run_test_matrix.ps1 -Suite governance` |
| `mechanism` | mechanism pipeline, reference strategy, governance/pipeline contracts and validation foundation | `./scripts/run_test_matrix.ps1 -Suite mechanism` |
| `all` | every test under `tests/` | `./scripts/run_test_matrix.ps1 -Suite all` |

Tests remain flat so pytest discovery and imports stay predictable. The matrix
is an operator map, not a second test source tree.

Passing helper/fixture tests is not evidence that an actual candidate passed
WF/MC/random/portfolio gates. Use `all` for complete repository regression;
curated suites must include every registered execution/reporting test module
in at least one relevant suite. The operator contract test checks that map.

`pytest.ini` enforces strict marker names. `unit` is currently used by tests;
`integration` and `e2e` are declared for future classification and currently
collect zero tests. They should not be populated with placeholder markers.
