# Research implementation boundary

The central admission/registration boundary remains
`analysis.strategy_factory.research_governance`. This package is implementation,
not a new experiment store, backtest engine, report authority or acceptance lane.

Generic supported fixed-rule execution uses `rule_program` and the SAME funded
Backtrader engine. `event_broker` adds observed-book partial fills/dated
cross-margin liquidation; `rule_worker` connects admitted bundles to collector
SQLite. `rule_forward` returns immutable, content-recomputed forward feedback
through central governance, preserving historical checks. See
`docs/RULE_PIPELINE_RUNBOOK.md` for operating order and factual/model limits.

Program/portfolio v2 adds registered market-context inputs with the v7 adapter.
`features/market_context.py` joins supplied observations by actual availability;
`execution/context_inputs.py` authenticates captured provider tables/SQLite;
`validation/rule_reference.py` independently selects context rows.
Joint context-block controls and worker/observer/forward feedback use the same
contract. Unknown historical receipts remain diagnostic, never shadow PASS.
See `docs/MARKET_CONTEXT_V7.md`; old v1 definitions/registrations are unchanged.

`features/price_regime.py` adds fixed native-clock hourly price context;
`validation/regime_reference.py` separately recomputes its numeric mask.
`tools/prepare_regime_labels.py` prepares diagnostic annotations, not strategies
or gate evidence. See `docs/REGIME_LABELS_V1.md` for the fixed rule and receipt
window. Execution consumes raw source closes, never the annotation file.

- `features`: deterministic transformations of supplied frames; no file reads,
  searches or report publication.
- `strategies`: frozen executable rules and rolling ranker input/model code.
- `execution`: captured registered inputs, market adapters and decision traces.
- `validation`: independently applied rules/raw fields and gate evidence checks.

Gate calculations are separated by responsibility: `correctness`,
`walk_forward`, `monte_carlo`, `controls`, `costs`, `portfolio`, `economics` and
`independent_signal`. The governance facade retains identity/registration,
receipt/selection checks and admission policy; its private compatibility
helpers delegate to these same implementations. A checked-in AST snapshot
guards the mechanically extracted bodies against accidental semantic edits.
Deliberate correctness repairs are exempted explicitly and covered by targeted
content/E2E regressions; see `docs/PIPELINE_CLOSURE_REVIEW_20261002.md`.

The existing registered workers and shared Backtrader engine remain in
`analysis/strategy_factory`. Compatibility import files alias moved modules;
private functions and monkeypatches resolve to one implementation object.
New source paths participate in the workers' mandatory captured-code rosters.
The LONG signal identity now pins `research/strategies/long_core.py`; SHORT pins
`research/strategies/short_ranker.py`. Old identity/artifact hashes are not rewritten.
StrategyIdentity v2 also binds consumed LONG source/exclusion recipes and SHORT
quantile rules through `definition_inputs`. A changed rule SHA requires a new
identity/registration. Legacy v1 identities remain readable, not executable
with unbound rule inputs. LONG pure rules reject unsupported semantics and
never trust cached features carried in mutable or sliced DataFrame attrs.

Durable plans/registrations/receipts/results/reports stay in
`analysis/research_protocol/`. Source moves do not justify moving those artifacts
or hiding them from Git. No historical trial or scientific gate was rerun here.

LONG independent signal reporting:

```text
python -m analysis.strategy_factory.registered_trial_reporting --independent <request.json>
```

The request contains `source_report={path,sha256}` for a validated selected-trial
report. The oracle reconstructs market fields without production builders,
compiles captured reference/engine bytes in isolated temporary module namespaces,
and compares every setup/block decision, order/event/lifecycle, input hash and
closed trade. Comparison event views are re-derived from the selected ledger.
Unknown OHLCV/context publication clocks remain NOT_VALIDATED, not invented.

Gate successors, including Monte Carlo, use an immutable parent link. A
single-gate update changes exactly its named gate; a generic batch changes only
its declared sorted, unique gate roster and human summary.
Every parent is validated and all unchanged gates are retained and revalidated.
Raw-control attaches content under `artifacts.selected_raw_control_successor`
using the same delta boundary, and later gates preserve it. Legacy root-only
formats remain readable. Other gate statuses cannot be silently changed;
publication alone never grants shadow/live permission.

Exhaustive native causality reporting:

```text
python -m analysis.strategy_factory.registered_trial_reporting --causality <request.json>
```

The same `source_report={path,sha256}` request selects an immutable parent.
Every raw prefix runs the trusted adapter and real engine with future input
rows withheld; all decisions/suppression and the selected ledger are bound.
Unknown availability remains NOT_VALIDATED. Supplied full/prefix masks alone
are legacy consistency diagnostics and cannot create causality PASS. This is
a causal replay of production code, not an independent signal implementation.

Native diagnostic profiles use a separate hash-bound encoding and the native
entry+horizon clock. They lack an operational risk policy: their paused audit
artifacts cannot be loaded by runtime or advance the latest activation pointer.
Forward evidence may accumulate during shadow only under an explicitly
preregistered policy; all historical research gates still must pass.

Structural checks are in `tests/test_research_layout_boundaries.py`. They guard
module identity, source classification, preserved equations, no I/O/search in
pure builders and absence of legacy lab imports/runtime source pins.

Native economic prerequisite reporting:

```text
python -m analysis.strategy_factory.registered_trial_reporting --portfolio <request.json>
python -m analysis.strategy_factory.registered_trial_reporting --monte-carlo <request.json>
```

Requests bind `source_report={path,sha256}` and optionally a hash-bound local
`requested_profile`. These commands recompute the selected trial's portfolio
prerequisites. They do not apply a draft risk profile or create a sized/funded
execution from a diagnostic ledger. Missing evidence is published as
NOT_VALIDATED; Monte Carlo explicitly records zero completed simulations when
the registered funding-aware MTM source is absent. Fully comparable evidence
must use the existing content-validating portfolio/Monte Carlo producers.
Regression coverage is in `tests/test_native_economic_reporting.py`, included
in both the research and governance test matrices.

Candidate-independent declarative execution is in `strategies/rule_program.py`
and `execution/rule_execution.py`; the separate scalar oracle is
`validation/rule_reference.py`. Generic financial control cases and joint raw
price MC are in `validation/rule_controls.py`, not a new approval authority.
`validation/rule_gates.py` binds recomputed generic measurements to the existing
immutable report/central validator. `execution/rule_release.py` binds a new
hash-exact financial profile and one complete operational parameter object.
`live_trading/core/rule_observer.py` is funded, restart-safe conditional
conformance replay, not observed exchange fills or automatic shadow admission.
Current capabilities, CLI, clock/profile distinctions and remaining admission
limitations: [DECLARATIVE_PIPELINE](../docs/DECLARATIVE_PIPELINE.md).
Static execution readiness is not generic scientific/shadow/runtime readiness.

Current portfolio capability (2026-10-04): v6 adapters use explicit v2 financial
profiles for concurrent synchronized-symbol positions in ONE shared wallet.
Pending entries reserve cash/margin/exposure/stop-risk and deterministic slots;
dated maintenance is summed before cross-wallet liquidation. Stop/funding/fill
ownership remains per symbol. Historical v1 profiles remain single-position.
Mixed raw-program portfolios declare component identities/hashes/priority and
share one preregistered entry/exit and risk contract. Each component mask and
accepted order/fill/trade retains actual direction and ownership; prior
component PASS does not admit the joint candidate. Same-symbol hedging,
different component clocks/exits, trained models and dynamic exits remain
unsupported. The runtime/source/identity boundary and all
16 historical gates are unchanged. No new candidate or server was activated.
