"""Exact financial profile/operational policies, without hash conversion.

An explicit new profile is registered before execution. Existing v1 economic
profiles remain diagnostic; no old receipt/report is upgraded in place.
"""
import copy
import hashlib
from pathlib import Path

from analysis.pipeline_contracts import canonical_hash, strategy_policy_completeness
from research.execution.economic_backtrader import validate_profile, RELEASE_PROFILE_SCHEMA, RELEASE_PROFILE_SCHEMAS, position_limit

RUNTIME_SOURCES = frozenset({
    "research/strategies/rule_program.py", "research/execution/rule_execution.py",
    "research/execution/economic_backtrader.py", "research/execution/registered_inputs.py",
    # The engine runs on the lean drop-in and may use the evidence cache and 5m stop model.
    "research/execution/lean_backtrader.py", "research/execution/evidence_cache.py", "research/execution/subbar_stops.py",
    "research/execution/rule_release.py", "analysis/strategy_factory/backtrader_reference_strategy.py",
    "research/execution/event_contract.py", "research/execution/event_broker.py",
    "analysis/strategy_factory/registered_control_frames.py", "analysis/pipeline_contracts.py",
    "data/decision_schedule.py", "data/candle_clock.py", "data/historical_loader.py", "data/historical_schema.py",
    "data/candle_observation_store.py", "live_trading/core/rule_observer.py", "live_trading/core/data_fetcher.py",
    "live_trading/core/entry_schedule.py", "live_trading/core/frozen_model.py", "live_trading/core/shadow_bundle.py",
    "live_trading/strategies/declarative.py", "live_trading/strategies/__init__.py",
    "live_trading/rule_worker.py", "live_trading/core/runtime_store.py", "live_trading/core/sqlite_connection.py", "live_trading/core/durable_storage.py",
    "live_trading/core/reference_market_store.py", "live_trading/core/reference_collector.py",
    "research/validation/rule_forward.py",
    "research/features/market_context.py", "research/execution/context_inputs.py", "research/features/price_regime.py",
})


def validate_runtime_sources(sources):
    if (not isinstance(sources, dict) or set(sources) != RUNTIME_SOURCES
            or any(not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in sources.values())):
        raise ValueError("complete registered runtime source closure required")


def verify_runtime_sources(sources):
    validate_runtime_sources(sources)
    root = Path(__file__).resolve().parents[2]
    for relative, expected in sources.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError("runtime source dependency differs from registration: " + relative)


def runtime_safety(parameters, profile):
    """Computed software-boundary safety, separate from scientific gates.

    No external assertion/metadata can supply this PASS. Historical/quote
    quality is still measured by the 16 registered scientific validators.
    """
    validate_profile(profile)
    if parameters.get("execution_contract", {}).get("side") == "MIXED":
        validate_portfolio_binding(parameters.get("rule_portfolio"), profile["symbol_priority"])
    verify_runtime_sources(parameters.get("runtime_source_hashes"))
    loss = profile["margin_per_trade_usdt"]*profile["leverage"]*profile["stop_fraction"]/profile["initial_equity_usdt"]
    checks = dict(exact_profile=parameters.get("economic_profile") == profile,
        protective_event_execution=profile["stop_fill_model"] == "observed_depth_mark_events_v1",
        no_live_orders=parameters.get("execution_policy",{}).get("live_execution_enabled") is False,
        stop_uses_mark=parameters.get("exit_policy",{}).get("trigger_source") == "MARK_PRICE",
        bounded_risk=0 < loss <= .05 and 1 <= profile["leverage"] <= 20,
        bounded_shared_positions=parameters.get("portfolio_policy",{}).get("max_positions") == position_limit(profile)
            and parameters.get("portfolio_policy",{}).get("max_positions_per_symbol") == 1,
        aggregate_stop_risk=0 < profile.get("max_open_stop_risk_pct", loss*100) <= 5
            and parameters.get("risk_policy",{}).get("max_open_stop_risk_pct") == profile.get("max_open_stop_risk_pct", loss*100),
        blocks_missing_data=parameters.get("data_policy",{}).get("gap_policy") == "block" and parameters.get("data_policy",{}).get("stale_policy") == "block",
        exact_dated_rules=profile["exchange_rules_mode"] == "dated_rules_required",
        complete_policy=strategy_policy_completeness(parameters)["complete"])
    return dict(status="PASS" if all(checks.values()) else "FAIL",checks=checks,
        source_closure_hash=canonical_hash(parameters["runtime_source_hashes"]), profile_hash=canonical_hash(profile),
        actual_exchange_fill_claim=False,live_allowed=False)


def validate_portfolio_binding(binding, symbols):
    if (not isinstance(binding, dict) or set(binding) != {"schema_version", "side", "program_hash", "conflict_policy", "components"}
            or binding["schema_version"] != "registered_rule_portfolio_binding_v1" or binding["side"] != "MIXED"
            or binding["conflict_policy"] != "registered_component_priority_one_net_position"
            or not isinstance(binding["components"], list) or not 1 <= len(binding["components"]) <= 24):
        raise ValueError("complete registered mixed-portfolio binding required")
    def digest(value):
        return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    if not digest(binding["program_hash"]): raise ValueError("portfolio program hash required")
    ids, candidates, covered = set(), set(), set()
    for c in binding["components"]:
        if (not isinstance(c, dict) or set(c) != {"side", "component_id", "component_candidate_id", "component_candidate_version", "component_program_hash", "symbols"}
                or c["side"] not in {"LONG", "SHORT"} or not digest(c["component_program_hash"])
                or any(not isinstance(c[k], str) or not c[k].strip() for k in ("component_id", "component_candidate_id", "component_candidate_version"))
                or not isinstance(c["symbols"], list) or not c["symbols"] or any(s not in symbols for s in c["symbols"])
                or len(c["symbols"]) != len(set(c["symbols"]))):
            raise ValueError("invalid portfolio component binding")
        key = (c["component_candidate_id"],c["component_candidate_version"])
        if c["component_id"] in ids or key in candidates: raise ValueError("duplicate portfolio component binding")
        ids.add(c["component_id"])
        candidates.add(key)
        covered.update(c["symbols"])
    if covered != set(symbols): raise ValueError("portfolio symbol binding differs from registered universe")


class RuleExecutionProfile:
    def __init__(self, payload):
        self._payload = copy.deepcopy(payload)
        if payload.get("schema_version") not in RELEASE_PROFILE_SCHEMAS:
            raise ValueError("an explicitly registered rule release profile is required")
        validate_profile(payload)

    def to_dict(self): return copy.deepcopy(self._payload)
    @property
    def profile_id(self): return self._payload["profile_id"]
    @property
    def timeframe(self): return self._payload["timeframe"]
    @property
    def horizon_bars(self): return self._payload["horizon_bars"]
    @property
    def leverage(self): return self._payload["leverage"]
    def validate(self):
        try: validate_profile(self._payload)
        except (ValueError, TypeError, KeyError) as exc: return False, [str(exc)]
        return True, []


def create_profile(economic_profile, program, profile_id, *, max_positions=None, max_open_stop_risk_pct=None):
    from research.strategies.rule_program import validate_program
    validate_profile(economic_profile)
    validate_program(program)
    if economic_profile["schema_version"] in RELEASE_PROFILE_SCHEMAS:
        raise ValueError("release profiles are immutable; author a new version rather than rewrap one")
    value = dict(copy.deepcopy(economic_profile), schema_version=RELEASE_PROFILE_SCHEMA, profile_id=profile_id,
        timeframe=program["timeframe"], horizon_bars=program["exit"]["horizon_bars"],
        entry_latency_bars=program["entry"]["latency_bars"], entry_rule="observed_receipt_next_open",
        exit_index_rule="timed_next_open" if program["exit"]["mode"] == "open" else "timed_close",
        pnl_units="entry_notional_bps_and_wallet_usdt")
    value.update(max_positions=economic_profile.get("max_positions", 1) if max_positions is None else max_positions,
        max_positions_per_symbol=1,
        max_open_stop_risk_pct=economic_profile.get("max_open_stop_risk_pct", 5.) if max_open_stop_risk_pct is None else max_open_stop_risk_pct)
    value["profile_hash"] = canonical_hash(value)
    validate_profile(value)
    return value


def validate_forward_policy(policy):
    if (not isinstance(policy,dict) or set(policy) != {"schema_version","duration_hours","minimum_closed_trades"}
            or policy["schema_version"] != "registered_rule_forward_window_v1"
            or type(policy["duration_hours"]) is not int or not 1 <= policy["duration_hours"] <= 8784
            or type(policy["minimum_closed_trades"]) is not int or policy["minimum_closed_trades"] < 80):
        raise ValueError("an explicit preregistered forward duration and >=80 closed-trade threshold are required")


def parameters(program, profile, contract, program_ref, sources, history_origin, *, runtime_sources=None, forward_policy=None, lifecycle_sources=None):
    """Single registered parameter object used unchanged by ResearchRun/bundle."""
    base = dict(economic_profile=copy.deepcopy(profile), execution_contract=contract)
    if program.get("schema_version") in {"tradebotu_rule_program_v3","tradebotu_rule_portfolio_v3"}:
        if profile["schema_version"] in RELEASE_PROFILE_SCHEMAS:
            raise ValueError("CAPABILITY_REQUIRED: v8 lifecycle release/runtime integration is not complete")
        from research.execution.rule_execution import LIFECYCLE_SOURCES
        if (not isinstance(lifecycle_sources,dict) or set(lifecycle_sources) != LIFECYCLE_SOURCES
                or any(not isinstance(value,str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in lifecycle_sources.values())):
            raise ValueError("complete registered v8 lifecycle source closure required")
        base["lifecycle_source_hashes"] = copy.deepcopy(lifecycle_sources)
    if program.get("context"):
        base["market_context_contract"] = dict(schema_version="registered_market_context_v1",
            bindings=copy.deepcopy(program["context"]), join_policy="latest_observation_received_before_original_decision",
            missing_policy="block", gap_policy="block", corrections_policy="new_snapshot_invalidate_old_evidence")
        from research.features.price_regime import KIND, contract, contract_hash
        if any(b["input_kind"] == KIND for b in program["context"].values()):
            base["market_context_contract"]["price_regime"] = dict(specification=contract(), sha256=contract_hash())
    if program.get("side") == "MIXED":
        from research.strategies.rule_program import validate_program, signal_policy, portfolio_components
        validate_program(program)
        base["rule_portfolio"] = dict(schema_version="registered_rule_portfolio_binding_v1",
            side="MIXED", program_hash=canonical_hash(program), conflict_policy=program["conflict_policy"],
            components=[dict(signal_policy(c), symbols=c["symbols"]) for c in portfolio_components(program)])
        validate_portfolio_binding(base["rule_portfolio"],profile["symbol_priority"])
        if profile["schema_version"] == "fixed_margin_mark_stop_cash_funding_v1":
            # Explicitly retain v1 single ownership, not inferred v2 concurrency
            # or an invented mark-to-stop profit-giveback limit.
            base["portfolio_wallet_contract"] = dict(
                schema_version="explicit_single_position_v1_compatibility",
                max_positions=1, max_positions_per_symbol=1,
                aggregate_open_stop_risk="not_in_v1_profile",
                economic_profile_hash=canonical_hash(profile))
    if profile["schema_version"] not in RELEASE_PROFILE_SCHEMAS: return base
    if any(b["availability"] != "observed" for b in program.get("context", {}).values()):
        raise ValueError("CAPABILITY_REQUIRED: diagnostic context is not a release/shadow capability")
    validate_profile(profile)
    validate_runtime_sources(runtime_sources)
    if (profile["horizon_bars"] != program["exit"]["horizon_bars"] or profile["entry_latency_bars"] != program["entry"]["latency_bars"]
            or profile["exit_index_rule"] != ("timed_next_open" if program["exit"]["mode"] == "open" else "timed_close")):
        raise ValueError("release clock differs from the raw executable program")
    loss = profile["margin_per_trade_usdt"] * profile["leverage"] * profile["stop_fraction"] / profile["initial_equity_usdt"]
    if loss > .05 or profile["leverage"] > 20 or profile.get("max_open_stop_risk_pct", loss*100) > 5:
        raise ValueError("CAPABILITY_REQUIRED: registered release exceeds the existing 5% risk-budget/20x runtime boundary")
    base.update(program_artifact=dict(program_ref), executable_source_hashes={k:v["sha256"] for k,v in sources.items()},
        runtime_source_hashes=copy.deepcopy(runtime_sources),
        feature_history_origin=history_origin, entry_schedule_version="observed_receipt_next_open_v1",
        entry_policy=dict(signal_source="registered_raw_rule_program", entry_rule="observed_receipt_next_open", timeframe="1h"),
        exit_policy=dict(type="fixed_time_plus_mark_stop", max_horizon_bars=profile["horizon_bars"],
            stop_policy="protective_fixed_bps", target_policy="none", stop_atr_mult=0., stop_bps=profile["stop_fraction"]*10000,
            target_rr=0., time_stop_bars=profile["horizon_bars"], same_bar_priority="protective_stop_first", trigger_source="MARK_PRICE"),
        risk_policy=dict(profile_id=profile["profile_id"], sizing_mode="fixed_margin_usdt", risk_sizing=True,
            margin_per_trade_usdt=profile["margin_per_trade_usdt"], initial_equity_usdt=profile["initial_equity_usdt"],
            leverage=profile["leverage"], risk_budget_pct=loss, max_loss_pct=loss*100,
            max_symbol_exposure=profile["max_gross_exposure_pct"]/100, max_sleeve_exposure=profile["max_gross_exposure_pct"]/100,
            max_open_stop_risk_pct=profile.get("max_open_stop_risk_pct", loss*100)),
        portfolio_policy=dict(max_positions=position_limit(profile), max_positions_per_symbol=1, reentry_cooldown_bars=0,
            conflict_policy="registered_symbol_priority", symbol_priority=profile["symbol_priority"]),
        data_policy=dict(required_context=["observed_closed_receipts", "mark_price", "cash_funding"], stale_policy="block", gap_policy="block"),
        execution_policy=dict(fee_bps_per_side=profile["fee_bps_per_side"], slippage_bps_per_side=profile["slippage_bps_per_side"],
            scenario="registered_raw_rule_base", live_execution_enabled=False, wallet_model="shared_economic_backtrader_v1",
            stop_fill_model=profile["stop_fill_model"]))
    if profile["stop_fill_model"] == "observed_depth_mark_events_v1":
        validate_forward_policy(forward_policy)
        base["forward_observation_policy"] = copy.deepcopy(forward_policy)
        base["data_policy"]["required_context"] += ["observed_books", "dated_maintenance_tiers"]
        base["execution_policy"]["wallet_model"] = "shared_observed_book_backtrader_v1"
        base["execution_policy"]["event_execution"] = copy.deepcopy(profile["event_execution"])
    if program.get("context"):
        base["data_policy"]["required_context"] += sorted(program["context"])
    if not strategy_policy_completeness(base)["complete"]:
        raise ValueError("incomplete generated rule operational contract")
    return base
