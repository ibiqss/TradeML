# Quarantined discovery lane

This namespace is for declarative feature/mechanism proposals and immutable
research manifests. It is not an active registry, blueprint promotion path,
shadow pointer, or live configuration area.

The boundary is enforced by
`analysis/strategy_factory/discovery_contracts.py`:

```text
proposal -> diagnostics -> blueprint draft -> canonical validation
         -> sealed holdout -> 1h/5m parity -> LIVE_INELIGIBLE shadow
```

The first discovery pilot is 1h-only and uses the common BTC/ETH/SOL snapshot.
The 5m layer is downstream execution/parity validation. Discovery must not
use 5m information to change the 1h signal.

`discovery_controller.py` currently supports proposal-only intake. It enforces
the frozen campaign fingerprint and lineage, persists cumulative accepted
counts/signatures from immutable manifests, serializes one campaign at a time,
detects semantic duplicates, and writes only hash-pinned quarantine manifests.
It does not call the canonical evaluator, unlock holdout results, create
blueprints, or create shadow/live artifacts.

`proposal_builder.py` is the controlled input adapter for the agent: it turns
a new mechanism idea and feature graph into a contract-shaped proposal, pins
it to the campaign split/lineage, and writes it with create-only semantics.
The builder does not run a backtest and does not infer that the idea has an
edge.

Agents may write declarative proposal artifacts here. They may not change the
canonical evaluator, costs, validation gates, holdout policy, active registries,
or live configuration. The autoresearch-style loop is therefore a proposal
generator plus fixed-budget intake/memory, not an autonomous code patcher.
New primitives and external data sources require a separately reviewed and
versioned admission.

## LLM experiments

LLM-assisted proposal and memory experiments are kept outside the active
research/runtime flow. They do not implement the project's self-improvement
protocol. The active protocol is the Codex session's `SKILL.md`: independent
analysis, contrarian review, evidence check, chairman synthesis, and user
approval before a directional change.
