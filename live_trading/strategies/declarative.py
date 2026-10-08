"""Shared raw-rule inference; accepted bundle required, never live promotion.

This adapter does not invent missing funding/depth data or emulate fills.
The bundle's separately admitted execution policy remains authoritative.
"""
import json
import hashlib
import copy
from pathlib import Path

import pandas as pd

from analysis.pipeline_contracts import StrategyIdentity, canonical_hash
from live_trading.core.frozen_model import read_declared
from live_trading.core.shadow_bundle import load_shadow_bundle
from research.strategies.rule_program import evaluate_program, validate_program, history_requirement, PORTFOLIO_SCHEMAS, component_records, signal_policy, portfolio_components
from research.execution.rule_release import verify_runtime_sources


def _read_program(bundle_root, bundle, reference):
    root = Path(bundle_root).resolve()
    if not bundle.get("_source_path"):
        return read_declared(root, reference)  # Explicit diagnostic/test root.
    # Packaging flattens/collision-renames copied files without changing the
    # registered parameter paths. Resolve through the immutable manifest;
    # never fall back to a mutable project source by basename.
    manifest = json.loads((root / "artifact_manifest.json").read_text(encoding="utf-8"))
    run = manifest["run"]
    if (run["candidate_id"] != bundle["candidate_id"] or run["candidate_version"] != bundle["candidate_version"]
            or run["parameter_hash"] != canonical_hash(bundle["strategy_parameters"])):
        raise ValueError("runtime artifact manifest identity/parameters mismatch")
    origins = [row for row in run["artifacts"] if row["path"].replace("\\", "/") == reference["path"].replace("\\", "/") and row["sha256"] == reference["sha256"]]
    if not origins: raise ValueError("registered rule program is not in the bundle manifest")
    copies = [row for row in manifest["immutable_artifacts"] if row["sha256"] == reference["sha256"]
        and any(row["kind"] == source["kind"] and row["byte_size"] == source["byte_size"] for source in origins)]
    if not copies: raise ValueError("immutable rule program copy missing")
    values = [read_declared(root, dict(path="artifacts/" + Path(row["path"]).name, sha256=reference["sha256"])) for row in copies]
    if any(value != values[0] for value in values): raise ValueError("ambiguous immutable rule program bytes")
    return values[0]


class RuleProgramAdapter:
    def __init__(self, bundle_root, bundle):
        self.bundle = copy.deepcopy(bundle)
        bundle = self.bundle
        params = bundle["strategy_parameters"]
        self.program = json.loads(_read_program(bundle_root, bundle, params["program_artifact"]))
        validate_program(self.program)
        from research.strategies.rule_program import LIFECYCLE_SCHEMAS
        if self.program["schema_version"] in LIFECYCLE_SCHEMAS:
            raise ValueError("CAPABILITY_REQUIRED: v8 lifecycle runtime integration is not complete")
        if self.program["schema_version"] in PORTFOLIO_SCHEMAS:
            expected = dict(schema_version="registered_rule_portfolio_binding_v1", side="MIXED", program_hash=canonical_hash(self.program),
                conflict_policy=self.program["conflict_policy"], components=[dict(signal_policy(c),symbols=c["symbols"]) for c in portfolio_components(self.program)])
            if params.get("rule_portfolio") != expected:
                raise ValueError("runtime portfolio definitions differ from registered component binding")
        if "strategy_identity" in params:
            identity = StrategyIdentity.from_dict(params["strategy_identity"])
        else:
            # No self-referential parameter hash: the identity is derived
            # from the very same frozen operational parameter object.
            identity = StrategyIdentity(candidate_id=bundle["candidate_id"], candidate_version=bundle["candidate_version"],
                blueprint_hash=bundle["blueprint_hash"], execution_profile_hash=canonical_hash(bundle["execution_profile"]),
                parameter_hash=canonical_hash(params), executable_sources=params["executable_source_hashes"],
                definition_inputs={"strategy_program": params["program_artifact"]["sha256"]})
            if params["economic_profile"] != bundle["execution_profile"]:
                raise ValueError("runtime financial profile differs from the registered parameters")
        if (identity.candidate_id != bundle["candidate_id"] or identity.candidate_version != bundle["candidate_version"]
                or dict(identity.definition_inputs).get("strategy_program") != params["program_artifact"]["sha256"]
                or self.program["side"] != bundle["side"] or self.program["timeframe"] != bundle["timeframe"]):
            raise ValueError("runtime rule program identity/side/scope mismatch")
        self.identity = identity
        self.runtime_sources = copy.deepcopy(params.get("runtime_source_hashes"))
        if bundle.get("execution_profile", {}).get("schema_version") in {"registered_rule_execution_profile_v1", "registered_rule_execution_profile_v2"}:
            verify_runtime_sources(self.runtime_sources)
        self.history_bars = history_requirement(self.program)
        repository = Path(__file__).resolve().parents[2]
        for role, digest in identity.executable_sources.items():
            relative = "research/strategies/rule_program.py" if role == "signal" else "research/execution/economic_backtrader.py"
            if hashlib.sha256((repository/relative).read_bytes()).hexdigest() != digest:
                raise ValueError("runtime executable source differs from the registered strategy: " + role)
        self._bundle_hash = canonical_hash(self.bundle)
        self._program_hash = canonical_hash(self.program)

    def analyze_closed(self, frame, symbol, *, decision_at, context_capture=None):
        if (canonical_hash(self.bundle) != self._bundle_hash or canonical_hash(self.program) != self._program_hash
                or self.runtime_sources != self.bundle["strategy_parameters"].get("runtime_source_hashes")):
            raise ValueError("runtime contract changed without a new registered release")
        if self.runtime_sources is not None: verify_runtime_sources(self.runtime_sources)
        from . import StrategyDecision, normalize_binance_symbol
        symbol = normalize_binance_symbol(symbol).removesuffix("USDT")
        metadata = dict(shadow_only=True, execution_allowed=False, candidate_id=self.identity.candidate_id,
            candidate_version=self.identity.candidate_version, component=self.bundle["component"],
            strategy_identity=self.identity.to_dict(), timeframe="1h")
        if symbol not in {normalize_binance_symbol(s).removesuffix("USDT") for s in self.bundle["symbols"]}:
            raise ValueError("runtime symbol outside declared rule scope")
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            return StrategyDecision(reason="closed_candle_history_missing", metadata=metadata)
        records = frame.attrs.get("rule_receipt_records")
        if not isinstance(records, (list, tuple)) or len(records) != len(frame) or any(row is None for row in records):
            return StrategyDecision(reason="observed_closed_candle_receipts_missing", metadata=metadata)
        now = pd.Timestamp(decision_at)
        if now.tzinfo is None:
            raise ValueError("runtime decision time must be timezone-aware")
        value = frame.copy()
        value.index = value.index.tz_localize("UTC") if value.index.tz is None else value.index.tz_convert("UTC")
        if self.history_bars is None:
            origin = self.bundle["strategy_parameters"].get("feature_history_origin")
            if origin is None or pd.Timestamp(origin).tzinfo is None or value.index[0] != pd.Timestamp(origin):
                return StrategyDecision(reason="anchored_recursive_feature_history_missing", metadata=metadata)
        elif len(value) <= self.history_bars:
            return StrategyDecision(reason="complete_feature_warmup_missing", metadata=metadata)
        clocks = pd.Series(pd.to_datetime([row["available_at"] for row in records], utc=True), index=value.index)
        for (stamp, row), record in zip(value.iterrows(), records, strict=True):
            raw = [float(row[key]) for key in ("open", "high", "low", "close", "volume")]
            digest = hashlib.sha256(json.dumps(raw, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
            if record.get("source_hash") != digest or pd.Timestamp(record.get("bar_open")) != stamp:
                raise ValueError("runtime candle/receipt snapshot hash mismatch")
        if (clocks > now).any() or value.index[-1] + pd.Timedelta(hours=1) > now:
            return StrategyDecision(reason="data_not_available_at_runtime_decision", metadata=metadata)
        if self.program.get("context"):
            from research.execution.context_inputs import capture_records, required_sources, normalized_records
            from research.features.market_context import join_context
            if context_capture is None:
                return StrategyDecision(reason="observed_market_context_capture_missing", metadata=metadata)
            if any(b["availability"] != "observed" for b in self.program["context"].values()):
                raise ValueError("diagnostic context cannot enter the runtime adapter")
            captured = capture_records(context_capture)
            sources = {key: normalized_records(captured, *key) for key in required_sources(self.program, [symbol])}
            sources = {key: table.loc[table.available_at.map(pd.Timestamp) <= now] for key,table in sources.items()}
            value = join_context(self.program["context"], symbol, value, clocks, sources)
        evaluated = evaluate_program(self.program, value, observed_available_at=clocks, symbol=symbol)
        latest = value.index[-1]
        metadata.update(signal_time=latest.isoformat(), decision_available_at=evaluated.decision_at.loc[latest].isoformat(),
            scheduled_entry_at=evaluated.entry_at.loc[latest].isoformat(), entry_schedule_version="observed_receipt_next_open_v1",
            entry_latency_bars=self.program["entry"]["latency_bars"], exit_bars=self.program["exit"]["horizon_bars"],
            context_fresh=bool(evaluated.eligible.loc[latest]), data_ready=bool(evaluated.eligible.loc[latest]),
            source_snapshot_hash=canonical_hash([dict(row) for row in records]))
        if self.program.get("context"):
            metadata["market_context"] = value.attrs["market_context"][latest.isoformat()]
        # A missed scheduled open is not permission to invent a historical fill.
        if now > evaluated.entry_at.loc[latest]:
            return StrategyDecision(reason="scheduled_entry_open_missed", metadata=metadata)
        side = self.program["side"]
        if evaluated.components is not None:
            metadata["component_decisions"] = component_records(evaluated, latest)
            chosen = evaluated.selected_component.loc[latest]
            if chosen is not None:
                metadata["rule_component"] = signal_policy(evaluated.components[chosen]["definition"])
                side = metadata["rule_component"]["side"]
        return StrategyDecision(signal=side if evaluated.setup.loc[latest] else None,
            reason=str(evaluated.reason.loc[latest]), metadata=metadata)


class DeclarativeShadowStrategy:
    name = "declarative_shadow"

    def __init__(self, config):
        self.config = config
        if str(getattr(config, "strategy_mode", "no_trade")).lower() != "no_trade":
            raise RuntimeError("declarative shadow requires no_trade primary; live promotion is separate")
        path = getattr(config, "declarative_shadow_bundle_path", None)
        if not path:
            raise ValueError("accepted declarative bundle path required")
        bundle = load_shadow_bundle(path, require_unfrozen=True, verify_manifest=True)
        self.adapter = RuleProgramAdapter(Path(bundle["_source_path"]).parent, bundle)

    def analyze(self, frame):
        return self.adapter.analyze_closed(frame, self.config.symbol, decision_at=pd.Timestamp.now(tz="UTC"))
