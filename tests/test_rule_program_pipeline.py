import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from research.strategies.rule_program import SCHEMA, ADAPTER, VERSION, evaluate_program, validate_program, execution_frames
from research.execution.rule_execution import CORE_SOURCES, engine_config
from tests.test_economic_backtrader import inputs, profile

ROOT = Path(__file__).resolve().parents[1]


def program(side="LONG"):
    yes = {"left": {"field": "close"}, "op": "gt", "right": {"value": 99}}
    return dict(schema_version=SCHEMA, side=side, timeframe="1h", fields=["open", "high", "low", "close", "volume"],
        features={}, setup=yes, trigger=copy.deepcopy(yes), confirmation=copy.deepcopy(yes),
        invalidation={"left": {"field": "close"}, "op": "lt", "right": {"value": 0}},
        entry=dict(latency_bars=0, max_receipt_delay_seconds=60), exit=dict(horizon_bars=3, mode="open"))


def frame(n=10):
    return inputs(n)[0]["SOL"][["open", "high", "low", "close", "volume"]]


def test_full_masks_late_receipt_no_retrofill_and_collision():
    value = frame()
    clock = pd.Series(value.index + pd.Timedelta(hours=1), index=value.index)
    clock.iloc[0] += pd.Timedelta(seconds=5)
    decisions = evaluate_program(program(), value, observed_available_at=clock)
    assert decisions.setup.all()
    assert decisions.entry_at.iloc[0] == value.index[2]
    compiled, _ = execution_frames(program(), {"SOL": value}, observed_clocks={"SOL": clock})
    assert not compiled["SOL"].setup.iloc[0]
    assert compiled["SOL"].attrs["signal_origins"][value.index[1].isoformat()] == value.index[0].isoformat()
    assert compiled["SOL"].attrs["signal_scheduling"][value.index[1].isoformat()] == "scheduled_bar_collision"


def test_stale_and_missing_feature_are_blocked_not_false_signal():
    value = frame()
    clock = pd.Series(value.index + pd.Timedelta(hours=1), index=value.index)
    clock.iloc[-1] += pd.Timedelta(seconds=61)
    p = program()
    p["features"]["mean"] = dict(op="rolling_mean", arg={"field": "close"}, bars=3)
    p["setup"]["left"] = {"feature": "mean"}
    decisions = evaluate_program(p, value, observed_available_at=clock)
    assert decisions.eligible.iloc[:2].eq(False).all()
    assert not decisions.eligible.iloc[-1]
    assert decisions.setup.iloc[2:-1].all()


@pytest.mark.parametrize("mutate", [
    lambda p: p["fields"].append([]),
    lambda p: p["features"].update(loop={"feature": "loop"}),
    lambda p: p["features"].update(bad=dict(op="lag", arg={"field": "close"}, bars=-1)),
    lambda p: p["setup"].update(op=[]),
    lambda p: p["fields"].append("future_return"),
])
def test_malformed_future_or_recursive_program_rejected(mutate):
    p = program()
    mutate(p)
    with pytest.raises(ValueError):
        validate_program(p)


def rule_plan(root, side="LONG", name="UNSEEN_MECHANISM"):
    from tests.test_research_governance_v2 import _plan
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.registered_long_economic_execution import REQUIRED_SOURCES
    p = program(side)
    plan = _plan(root)
    plan["candidate_id"] = name
    plan["candidate_version"] = "my_rules_v1"
    plan["experiment_id"] = "rule_" + side.lower()
    plan["split"]["purge_bars"] = 4
    plan["input_time_policy"] = dict(naive_timezone="UTC", decision_clock_policy="observed_receipt_next_open_v1")
    raw = frame(216)
    raw["timestamp"] = raw.index
    raw["available_at"] = raw.index + pd.Timedelta(hours=1)
    raw.iloc[0, raw.columns.get_loc("available_at")] += pd.Timedelta(seconds=5)
    sources = []
    for kind, table in (("ohlcv_1h", raw), ("mark_price_1h", raw[["timestamp", "open", "high", "low", "close"]]),
            ("funding", pd.DataFrame(dict(timestamp=raw.index[::8], funding_rate=.0001, mark_price=100.)))):
        path = root / f"SOL_{kind}.parquet"
        table.to_parquet(path, index=False)
        sources.append(dict(path=path.name, sha256=gov.file_hash(path), role="data" if kind != "funding" else "context", input_kind=kind, symbol="SOL",
                            **({"availability_column": "available_at"} if kind == "ohlcv_1h" else {})))
    from data.candle_observation_store import CandleObservationStore
    store = CandleObservationStore(root/"receipts", "SOLUSDT", "1h")
    store.observe_many([(stamp, [float(row[k]) for k in ("open","high","low","close","volume")], row.available_at) for stamp,row in raw.iterrows()], pd.Timedelta(hours=1))
    snapshot = store.snapshot(root / "closed_receipts.sqlite3")
    receipt_ref = dict(path=snapshot.relative_to(root).as_posix(), sha256=gov.file_hash(snapshot))
    sources[0]["receipt_artifact"] = receipt_ref
    sources.append(dict(receipt_ref, role="context", input_kind="observed_closed_candle_receipts", symbol="SOL"))
    rule = root / "program.json"
    rule.write_text(json.dumps(p), encoding="utf-8")
    rule_ref = dict(path=rule.name, sha256=gov.file_hash(rule))
    risk = profile()
    execution = root / "execution.json"
    execution.write_text(json.dumps(risk), encoding="utf-8")
    risk_ref = dict(path=execution.name, sha256=gov.file_hash(execution))
    codes = []
    for relative in REQUIRED_SOURCES | CORE_SOURCES:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
        codes.append(dict(path=relative, sha256=gov.file_hash(target), role="code"))
    plan["inputs"] = [*sources, *codes, dict(rule_ref, role="execution", input_kind="strategy_program"),
        dict(risk_ref, role="execution"), next(ref for ref in plan["inputs"] if ref["role"] == "catalog")]
    plan["execution"].update(adapter=ADAPTER, adapter_version=VERSION,
        profile_encoding="registered_rule_economic_profile_v1", profile_artifact=risk_ref, program_artifact=rule_ref,
        profile_hash=gov.digest(risk), max_label_horizon_bars=4, funding_model="actual_timestamped_events")
    plan["execution"]["cohort_policy"] = "continuous_wallet_signal_cohorts_v1"
    parameters = dict(economic_profile=risk, execution_contract=engine_config(p, risk))
    plan["selection"].update(parameter_hash=gov.digest(parameters), max_trials=1)
    plan["trial_specs"] = [dict(trial_id="fixed_rules", parameters=parameters, seed=plan["seed"],
        trial_config_hash=gov.digest(dict(parameters=parameters, seed=plan["seed"])))]
    roles = {"signal": "research/strategies/rule_program.py", **{k: "research/execution/economic_backtrader.py"
        for k in ("entry", "exit", "suppression", "sizing", "risk")}}
    plan["executable_source_artifacts"] = {role: next({k: ref[k] for k in ("path", "sha256")} for ref in codes if ref["path"] == path)
        for role, path in roles.items()}
    identity = plan["strategy_identity"]
    identity.update(candidate_id=name, candidate_version=plan["candidate_version"], execution_profile_hash=gov.digest(risk),
        parameter_hash=gov.digest(parameters), executable_sources={k: v["sha256"] for k, v in plan["executable_source_artifacts"].items()},
        definition_inputs={"strategy_program": rule_ref["sha256"]})
    identity["identity_hash"] = gov.digest({k: v for k, v in identity.items() if k != "identity_hash"})
    return plan


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_unseen_candidate_raw_claim_execution_revalidation_restart(tmp_path, side):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory import registered_trial_runner as runner
    plan = rule_plan(tmp_path, side)
    path = gov.register(plan, tmp_path)
    ref = dict(path=path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(path))
    outcome = runner.run_registered_trial(tmp_path, ref, "fixed_rules")
    result = gov._read_verified_json(tmp_path, outcome["result_artifact"])
    assert outcome["status"] == "RESEARCH_MORE", result["reason"]
    gov.validate_registered_trial_result(tmp_path, result, outcome["receipt"], plan)
    trace = gov._read_verified_json(tmp_path, result["execution_artifacts"]["decision_trace"])
    assert len(trace["rows"]) == 216
    assert trace["rows"][1]["scheduling"] == "scheduled_bar_collision"
    assert runner.run_registered_trial(tmp_path, ref, "fixed_rules")["already_terminal"]
    execution = gov._read_verified_json(tmp_path, result["execution_artifacts"]["execution"])
    assert execution["cost_model"]["funding_status"] == "ACTUAL_CASH_TIMED"
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    report = publish_terminal_report(tmp_path, ref)
    assert report["validation"]["status"] == "REPORT_CONTRACT_PASS", report["validation"]
    from research.validation.rule_evidence import publish
    proof = publish(tmp_path, report["report_artifact"])
    assert proof["status"] == "PASS", proof
    assert proof["compared_bars"] == 216
    assert proof["validation"]["research_status"] != "PASS"
    from research.validation.rule_gates import publish as publish_gates
    gates = publish_gates(tmp_path, proof["report_artifact"])
    assert gates["validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert gates["checks"]["causality"]["status"] == "PASS"
    assert gates["checks"]["data_coverage"]["status"] == "NOT_VALIDATED"
    assert gates["checks"]["portfolio_risk"]["status"] != "PASS"
    from analysis.strategy_factory.research_orchestrator import _registered_decision_trace_gate
    registration = gov.read(path)
    structural = _registered_decision_trace_gate(tmp_path, gov._read_verified_json(tmp_path, gates["report_artifact"]), registration)
    assert structural["status"] == "PASS"
    assert structural["trials"][0]["decision_count"] == 216
    changed = copy.deepcopy(execution)
    changed["trade_count"] += 1
    changed["execution_hash"] = gov.digest({k: v for k, v in changed.items() if k != "execution_hash"})
    result["execution_artifacts"]["execution"] = runner._publish_json_artifact(tmp_path, "forged.json", changed)
    with pytest.raises(ValueError, match="recomputed"):
        gov.validate_registered_trial_result(tmp_path, result, outcome["receipt"], plan)


@pytest.mark.parametrize("method", ["place_sl_order", "place_tp_order"])
def test_protective_order_trigger_is_explicit_mark_price(method):
    from live_trading.core.order_executor import OrderExecutor
    exchange = SimpleNamespace(create_order=AsyncMock(return_value={"id": "guard"}),
        fetch_open_orders=AsyncMock(return_value=[{"id": "guard"}]))
    executor = OrderExecutor(exchange, SimpleNamespace(symbol="SOL/USDT", dry_run=False))
    executor._verify_open_order_exists = AsyncMock(return_value=True)
    assert asyncio.run(getattr(executor, method)("sell", .5, 98.)) == "guard"
    assert exchange.create_order.call_args.kwargs["params"]["workingType"] == "MARK_PRICE"


@pytest.mark.parametrize("op", ["lag", "difference", "pct_change", "rolling_mean", "rolling_std", "rolling_min", "rolling_max", "rolling_sum", "ema", "abs"])
def test_independent_scalar_oracle_all_decisions_and_prefixes(op):
    import numpy as np
    from research.validation.rule_reference import reference_masks
    value = frame(80)
    value["close"] = 100 + np.random.default_rng(17).uniform(-.8, .8, len(value))
    p = program()
    expression = dict(op=op, arg={"field": "close"}, **({} if op == "abs" else {"bars": 3}))
    p["features"] = {"indicator": expression}
    p["setup"] = {"left": {"feature": "indicator"}, "op": "gt", "right": {"value": 100 if op in {"ema", "rolling_mean", "abs"} else 0}}
    actual = evaluate_program(p, value)
    signals, eligible = reference_masks(p, value)
    assert actual.setup.equals(signals)
    assert actual.eligible.equals(eligible)
    for length in range(1, len(value) + 1):
        prefix = evaluate_program(p, value.iloc[:length])
        assert prefix.setup.equals(actual.setup.iloc[:length])


def test_out_of_order_backfill_cannot_enter_previous_feature_decision():
    value = frame()
    clock = pd.Series(value.index + pd.Timedelta(hours=1), index=value.index)
    clock.iloc[0] = value.index[5]
    result = evaluate_program(program(), value, observed_available_at=clock)
    assert not result.eligible.iloc[:4].any()
    assert result.decision_at.iloc[3] == value.index[5]


def test_rule_controls_reexecute_both_sides_and_mc_raw_features(tmp_path):
    from research.validation.rule_controls import protocol, run_case
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    for side in ("LONG", "SHORT"):
        root = tmp_path / side
        root.mkdir()
        plan = rule_plan(root, side)
        plan["rule_gate_protocol"] = protocol(plan, random_runs=2, monte_carlo_runs=2)
        prepared = prepare(plan, verify_registered_inputs(root, plan["inputs"]))
        results = [run_case(plan, prepared, case) for case in plan["rule_gate_protocol"]["cases"]]
        assert {row["case"]["kind"] for row in results} == {"baseline", "forward", "timing", "stress", "random", "monte_carlo"}
        assert all(row["scientific_status"] == "NOT_VALIDATED" for row in results)
        assert all(row["metrics"]["lifecycle_status"] == "COMPARABLE" for row in results)
        for row in results:
            assert row["metrics"]["funding_pnl_usdt"] <= 0 if side == "LONG" else row["metrics"]["funding_pnl_usdt"] >= 0


def test_shared_receipt_schedule_not_nominal_legacy_schedule():
    from live_trading.core.entry_schedule import entry_due_at
    from data.decision_schedule import entry_open
    signal = "2026-01-01T00:00:00+00:00"
    received = "2026-01-01T01:00:05+00:00"
    assert entry_due_at(signal, "1h", 0) == "2026-01-01T01:00:00+00:00"
    assert entry_due_at(signal, "1h", 0, available_at=received) == entry_open(signal, received, 0) == "2026-01-01T02:00:00+00:00"


def test_registered_controls_claim_outcome_restart_and_no_promotion(tmp_path):
    from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner
    from analysis.strategy_factory.rule_plan import lock_rule_controls
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.rule_controls import execute, SOURCE, BLOCK_SOURCE
    paths = (SOURCE, BLOCK_SOURCE, "research/validation/economic_assessment.py", "analysis/strategy_factory/registered_control_replay.py")
    plan = rule_plan(tmp_path)
    for relative in paths:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    plan = lock_rule_controls(plan, tmp_path, random_runs=2, monte_carlo_runs=2)
    path = gov.register(plan, tmp_path)
    reference = dict(path=path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(path))
    result = runner.run_registered_trial(tmp_path, reference, "fixed_rules")
    assert result["status"] == "RESEARCH_MORE", gov._read_verified_json(tmp_path, result["result_artifact"])["reason"]
    report = publish_terminal_report(tmp_path, reference)
    assessment_ref = execute(tmp_path, report["report_artifact"])
    assessment = gov._read_verified_json(tmp_path, assessment_ref)
    assert assessment["completed_cases"] == 14
    assert assessment["errors"] == 0
    assert not assessment["shadow_allowed"]
    assert execute(tmp_path, report["report_artifact"]) == assessment_ref
    from research.validation.rule_gates import publish as publish_gates
    gate_report = publish_gates(tmp_path, report["report_artifact"], controls_ref=assessment_ref)
    assert gate_report["validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert gate_report["checks"]["walk_forward"]["status"] == "NON_COMPARABLE"
    assert gate_report["checks"]["random_p90_beaten"]["status"] != "PASS"
    # More report evidence is not a new control budget or permission to rerun
    # an interrupted slot under another parent-report filename/hash.
    assert execute(tmp_path, gate_report["report_artifact"]) == assessment_ref
    corrupted = copy.deepcopy(assessment)
    corrupted["random_control"]["p90_final_equity_usdt"] += 1
    forged = runner._publish_json_artifact(tmp_path, "forged_control_summary.json", corrupted)
    with pytest.raises(ValueError, match="summary/status"):
        publish_gates(tmp_path, report["report_artifact"], controls_ref=forged)
    with pytest.raises(ValueError, match="immutable"):
        lock_rule_controls(plan, tmp_path)


def test_runtime_raw_rule_parity_and_missing_receipts_fail_closed(tmp_path):
    import hashlib
    from live_trading.strategies.declarative import RuleProgramAdapter
    from analysis.strategy_factory import research_governance as gov
    plan = rule_plan(tmp_path)
    bundle = dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
        side="LONG", timeframe="1h", symbols=["SOL"], component="generic_component", strategy_parameters=dict(
            program_artifact=plan["execution"]["program_artifact"], strategy_identity=plan["strategy_identity"]))
    adapter = RuleProgramAdapter(tmp_path, bundle)
    raw = frame()
    assert adapter.analyze_closed(raw, "SOL", decision_at=raw.index[-1] + pd.Timedelta(hours=1, seconds=5)).signal is None
    receipts = []
    for stamp, row in raw.iterrows():
        values = [float(row[k]) for k in ("open", "high", "low", "close", "volume")]
        receipts.append(dict(bar_open=stamp.isoformat(), available_at=(stamp+pd.Timedelta(hours=1, seconds=5)).isoformat(),
            source_hash=hashlib.sha256(json.dumps(values, allow_nan=False, separators=(",", ":")).encode()).hexdigest(), revision=0))
    raw.attrs["rule_receipt_records"] = tuple(receipts)
    now = raw.index[-1] + pd.Timedelta(hours=1, seconds=5)
    decision = adapter.analyze_closed(raw, "SOL", decision_at=now)
    assert decision.signal == "LONG"
    assert decision.metadata["execution_allowed"] is False
    assert pd.Timestamp(decision.metadata["scheduled_entry_at"]) == raw.index[-1] + pd.Timedelta(hours=2)
    raw.loc[raw.index[-1], "close"] = 100.1
    with pytest.raises(ValueError, match="snapshot hash"):
        adapter.analyze_closed(raw, "SOL", decision_at=now)


def test_partial_websocket_candle_is_not_observed_final_data():
    from tests.test_live_candle_input_contract import _fetcher
    fetcher = _fetcher()
    message = dict(e="kline", k=dict(t=1767225600000, o="100", h="101", l="99", c="100", v="1000", x=False))
    fetcher._handle_ws_message(json.dumps(message))
    assert not fetcher._closed_receipts
    message["k"]["x"] = True
    fetcher._handle_ws_message(json.dumps(message))
    assert len(fetcher._closed_receipts) == 1
    key = next(iter(fetcher._closed_receipts))
    first = dict(fetcher._closed_receipts[key])
    fetcher._handle_ws_message(json.dumps(message))
    assert fetcher._closed_receipts[key] == first
    message["k"]["c"] = "100.5"
    fetcher._handle_ws_message(json.dumps(message))
    assert fetcher._closed_receipts[key]["revision"] == 1
    assert fetcher._closed_receipts[key]["source_hash"] != first["source_hash"]


@pytest.mark.parametrize("gate", ["causality", "data_coverage", "walk_forward", "monte_carlo", "random_p90_beaten", "timing_controls", "cost_stress", "stress_positive", "max_drawdown", "portfolio_risk"])
def test_unimplemented_generic_gate_cannot_borrow_a_legacy_pass(tmp_path, gate):
    from analysis.strategy_factory import research_governance as gov
    plan = rule_plan(tmp_path)
    evidence = dict(check_id=gate, method=gov.CHECKS[gate], status="PASS", candidate_id=plan["candidate_id"],
        candidate_version=plan["candidate_version"], **{key: {"fake": "legacy-looking"} for key in gov.PASS_EVIDENCE_MARKERS[gate]})
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        gov._validate_pass_evidence(gate, evidence, tmp_path, context={"plan": plan})


def test_reused_feature_cannot_hide_deep_graph():
    p = program()
    p["features"]["f0"] = {"field": "close"}
    for n in range(1, 6):
        p["features"][f"f{n}"] = dict(op="lag", arg={"feature": f"f{n-1}"}, bars=1)
    deep = {"feature": "f5"}
    for _ in range(7): deep = dict(op="abs", arg=deep)
    p["setup"]["left"] = deep
    with pytest.raises(ValueError, match="bounded"):
        validate_program(p)


def test_bind_rule_plan_has_no_silent_timezone_or_registration_overwrite(tmp_path):
    from analysis.strategy_factory.rule_plan import bind_rule_plan, preflight
    from analysis.strategy_factory import research_governance as gov
    plan = rule_plan(tmp_path)
    rule, risk = plan["execution"]["program_artifact"], plan["execution"]["profile_artifact"]
    rebound = bind_rule_plan(plan, tmp_path, rule, risk)
    assert preflight(rebound, tmp_path)["execution_ready"]
    assert rebound["selection"]["max_trials"] == 1
    assert rebound["strategy_identity"]["definition_inputs"] == plan["strategy_identity"]["definition_inputs"]
    wrong = copy.deepcopy(plan)
    wrong["input_time_policy"]["naive_timezone"] = "Europe/Istanbul"
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        bind_rule_plan(wrong, tmp_path, rule, risk)
    gov.register(rebound, tmp_path)
    with pytest.raises(ValueError, match="immutable"):
        bind_rule_plan(plan, tmp_path, rule, risk)


def test_durable_receipts_restart_idempotency_correction_and_tamper(tmp_path):
    import sqlite3
    from data.candle_observation_store import CandleObservationStore
    store = CandleObservationStore(tmp_path, "SOLUSDT", "1h")
    bar, duration = pd.Timestamp("2026-01-01T00:00Z"), pd.Timedelta(hours=1)
    raw = [100., 101., 99., 100., 1000.]
    first = store.observe(bar, raw, bar + duration, duration)
    restarted = CandleObservationStore(tmp_path, "SOLUSDT", "1h")
    assert restarted.latest()[bar.isoformat()] == first
    assert restarted.observe(bar, raw, bar + duration * 2, duration) == first
    raw[3] = 100.5
    changed = restarted.observe(bar, raw, bar + duration * 2, duration)
    assert changed["revision"] == 1
    assert changed["source_hash"] != first["source_hash"]
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 2
        db.execute("UPDATE observations SET raw_json='[]' WHERE revision=0")
    with pytest.raises(ValueError, match="hash mismatch"):
        restarted.latest()


def test_receipt_batches_are_atomic_and_snapshots_do_not_change(tmp_path):
    import sqlite3
    from data.candle_observation_store import CandleObservationStore
    from analysis.strategy_factory.research_governance import file_hash
    store = CandleObservationStore(tmp_path / "collector", "SOLUSDT", "1h")
    bar, duration = pd.Timestamp("2026-01-01T00:00Z"), pd.Timedelta(hours=1)
    values = [100., 101., 99., 100., 1000.]
    with pytest.raises(ValueError, match="post-close"):
        store.observe_many([(bar, values, bar + duration), (bar + duration, values, bar + duration)], duration)
    assert store.latest() == {}
    store.observe(bar, values, bar + duration, duration)
    snapshot = store.snapshot(tmp_path / "frozen.sqlite3")
    digest = file_hash(snapshot)
    store.observe(bar, [100., 101., 99., 100.5, 1000.], bar + duration * 2, duration)
    assert file_hash(snapshot) == digest
    with sqlite3.connect(snapshot) as db:
        assert db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 1
    with pytest.raises(FileExistsError):
        store.snapshot(snapshot)


def test_declared_available_at_is_not_observed_receipt_proof(tmp_path):
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    plan = rule_plan(tmp_path)
    ref = next(r for r in plan["inputs"] if r.get("input_kind") == "ohlcv_1h")
    proved = prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))
    assert proved[-1] is True
    ref.pop("receipt_artifact")
    unproved = prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))
    assert unproved[-1] is False
    assert unproved[1]["SOL"].attrs["clock_basis"] == "unverified-declared-times"


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_preregistered_study_cutoff_keeps_raw_signals_and_runs_full_exit(tmp_path, side):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory import registered_trial_runner as runner
    from research.execution.rule_execution import prepare, run_raw, study_signal_end
    from research.execution.registered_inputs import verify_registered_inputs
    plan = rule_plan(tmp_path, side)
    cutoff = pd.Timestamp(plan["scope"]["end"]) - pd.Timedelta(hours=8)
    plan["execution"]["study_window"] = dict(schema_version="closed_lifecycle_study_v1", signal_end=cutoff.isoformat())
    gov.validate_plan(plan, tmp_path)
    registration = gov.register(plan, tmp_path)
    ref = dict(path=registration.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(registration))
    published = runner.run_registered_trial(tmp_path, ref, "fixed_rules")
    assert published["status"] == "RESEARCH_MORE"
    result = gov._read_verified_json(tmp_path, published["result_artifact"])
    gov.validate_registered_trial_result(tmp_path, result, published["receipt"], plan)
    trace = gov._read_verified_json(tmp_path, result["execution_artifacts"]["decision_trace"])
    suppressed = [row for row in trace["rows"] if pd.Timestamp(row["record"]["decision_at"]) >= cutoff]
    assert suppressed and all(row["source_setup"] for row in suppressed)
    assert all(row["scheduling"] == "preregistered_lifecycle_runoff" for row in suppressed)
    engine = gov._read_verified_json(tmp_path, result["execution_artifacts"]["execution"])["economic_engine_result"]
    assert not any(engine["unfinished"].values())
    assert all(pd.Timestamp(row["signal_time"]) + pd.Timedelta(hours=1) < cutoff for row in engine["trades"])
    prepared = prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))
    p, raw, clocks, marks, events, rules, _ = prepared
    diagnostic, _, decisions = run_raw(p, raw, clocks, marks, events, plan["trial_specs"][0]["parameters"]["economic_profile"], rules)
    assert any(diagnostic["unfinished"].values())
    assert decisions["SOL"].setup.all()
    plan["execution"]["study_window"]["signal_end"] = plan["scope"]["end"]
    with pytest.raises(ValueError, match="runoff"):
        study_signal_end(plan)


@pytest.mark.parametrize("alteration", ["json", "raw", "old_revision"])
def test_receipt_proof_requires_actual_matching_collector_revisions(tmp_path, alteration):
    import hashlib
    import sqlite3
    from analysis.strategy_factory import research_governance as gov
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    plan = rule_plan(tmp_path)
    raw_ref = next(r for r in plan["inputs"] if r.get("input_kind") == "ohlcv_1h")
    proof = next(r for r in plan["inputs"] if r.get("input_kind") == "observed_closed_candle_receipts")
    path = tmp_path / proof["path"]
    if alteration == "json":
        path.write_text('{"status":"PASS"}', encoding="utf-8")
    else:
        with sqlite3.connect(path) as db:
            if alteration == "raw":
                raw = '[100.0,101.0,99.0,98.0,1000.0]'
                db.execute("UPDATE observations SET raw_json=?, source_hash=? WHERE bar_open=(SELECT MIN(bar_open) FROM observations)", (raw, hashlib.sha256(raw.encode()).hexdigest()))
            else:
                row = db.execute("SELECT * FROM observations ORDER BY bar_open LIMIT 1").fetchone()
                db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?)", (*row[:3], 1, *row[4:]))
                db.execute("UPDATE observations SET raw_json='[]' WHERE revision=0 AND bar_open=?", (row[2],))
        db.close()
    proof["sha256"] = gov.file_hash(path)
    raw_ref["receipt_artifact"]["sha256"] = proof["sha256"]
    with pytest.raises(ValueError, match="SQLite snapshot|OHLCV revision|revision chain"):
        prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))


def test_recursive_feature_requires_exact_anchored_history(tmp_path):
    from live_trading.strategies.declarative import RuleProgramAdapter
    from research.strategies.rule_program import history_requirement
    from analysis.strategy_factory import research_governance as gov
    p = program()
    p["setup"]["left"] = dict(op="ema", arg={"field": "close"}, bars=3)
    assert history_requirement(p) is None
    path = tmp_path / "program.json"
    path.write_text(json.dumps(p), encoding="utf-8")
    # A valid scope/receipt fixture does not authorize silently reseeding EMA.
    plan = rule_plan(tmp_path)
    path.write_text(json.dumps(p), encoding="utf-8")
    ref = dict(path=path.name, sha256=gov.file_hash(path))
    identity = copy.deepcopy(plan["strategy_identity"])
    identity["definition_inputs"]["strategy_program"] = ref["sha256"]
    identity["identity_hash"] = gov.digest({k:v for k,v in identity.items() if k != "identity_hash"})
    bundle = dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"], side="LONG", timeframe="1h", symbols=["SOL"],
        component="any_name", strategy_parameters=dict(program_artifact=ref, strategy_identity=identity))
    adapter = RuleProgramAdapter(tmp_path, bundle)
    raw = frame()
    import hashlib
    raw.attrs["rule_receipt_records"] = tuple(dict(bar_open=stamp.isoformat(), available_at=(stamp+pd.Timedelta(hours=1)).isoformat(),
        source_hash=hashlib.sha256(json.dumps([float(row[k]) for k in ("open","high","low","close","volume")], separators=(",", ":")).encode()).hexdigest()) for stamp,row in raw.iterrows())
    assert adapter.analyze_closed(raw, "SOL", decision_at=raw.index[-1]+pd.Timedelta(hours=1)).reason == "anchored_recursive_feature_history_missing"
    bundle["strategy_parameters"]["feature_history_origin"] = raw.index[0].isoformat()
    assert adapter.analyze_closed(raw, "SOL", decision_at=raw.index[-1]+pd.Timedelta(hours=1)).reason == "anchored_recursive_feature_history_missing"
    adapter = RuleProgramAdapter(tmp_path, bundle)  # New diagnostic contract, not a mutable upgrade.
    assert adapter.analyze_closed(raw, "SOL", decision_at=raw.index[-1]+pd.Timedelta(hours=1)).signal == "LONG"


def test_release_profile_is_hash_exact_and_runtime_identity_has_no_parameter_cycle(tmp_path):
    from research.execution.rule_release import create_profile, RuleExecutionProfile
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from analysis.strategy_factory import research_governance as gov
    from analysis.pipeline_contracts import canonical_hash, strategy_policy_completeness
    from live_trading.strategies.declarative import RuleProgramAdapter
    plan = rule_plan(tmp_path)
    release = create_profile(profile(), program(), plan["execution"]["profile_id"])
    path = tmp_path / "release_profile.json"
    path.write_text(json.dumps(release), encoding="utf-8")
    ref = dict(path=path.name, sha256=gov.file_hash(path))
    bound = bind_rule_plan(plan, tmp_path, plan["execution"]["program_artifact"], ref)
    params = bound["trial_specs"][0]["parameters"]
    contract = RuleExecutionProfile(release)
    assert contract.to_dict() == release
    assert bound["execution"]["profile_hash"] == canonical_hash(contract.to_dict())
    assert strategy_policy_completeness(params)["complete"]
    assert canonical_hash(params) == bound["selection"]["parameter_hash"]
    bundle = dict(candidate_id=bound["candidate_id"], candidate_version=bound["candidate_version"], blueprint_hash=bound["strategy_identity"]["blueprint_hash"],
        execution_profile=release, strategy_parameters=params, side="LONG", timeframe="1h", symbols=["SOL"], component="any_component")
    assert RuleProgramAdapter(tmp_path, bundle).identity.to_dict() == bound["strategy_identity"]
    damaged = copy.deepcopy(release)
    damaged["margin_per_trade_usdt"] += 1
    with pytest.raises(ValueError, match="hash"):
        RuleExecutionProfile(damaged)
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    from research.validation.rule_controls import protocol, run_case
    bound["rule_gate_protocol"] = protocol(bound, random_runs=2, monte_carlo_runs=2)
    prepared = prepare(bound, verify_registered_inputs(tmp_path, bound["inputs"]))
    assert run_case(bound, prepared, bound["rule_gate_protocol"]["cases"][2])["case"]["kind"] == "timing"


def test_cli_uses_registered_financial_profile_without_default_conversion():
    from research.execution.rule_release import create_profile
    from analysis.strategy_factory.research_orchestrator import _cli_execution_profile
    release = create_profile(profile(), program(), "GENERIC_RULE_RELEASE")
    params = dict(economic_profile=release)
    actual = _cli_execution_profile(params, timeframe="1h", horizon_bars=None, protocol_report_path="pinned_report.json")
    assert actual.to_dict() == release
    with pytest.raises(ValueError, match="horizon"):
        _cli_execution_profile(params, timeframe="1h", horizon_bars=72, protocol_report_path="pinned_report.json")
    with pytest.raises(ValueError, match="protocol-report"):
        _cli_execution_profile(params, timeframe="1h", horizon_bars=None, protocol_report_path=None)
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        _cli_execution_profile(dict(economic_profile=profile()), timeframe="1h", horizon_bars=None, protocol_report_path="pinned_report.json")
    assert _cli_execution_profile({}, timeframe="1h", horizon_bars=None, protocol_report_path=None).horizon_bars == 72


def test_generic_release_named_like_legacy_uses_governed_run_not_legacy_dispatch(tmp_path, monkeypatch, capsys):
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.execution.rule_release import create_profile, RuleExecutionProfile
    from analysis.strategy_factory.research_orchestrator import build_research_run, build_validation_snapshot, build_shadow_bundle
    plan = rule_plan(tmp_path, name="MECH_LONG_NEW_NAME_ONLY")
    release = create_profile(profile(), program(), plan["execution"]["profile_id"])
    path = tmp_path / "new_release.json"
    path.write_text(json.dumps(release), encoding="utf-8")
    bound = bind_rule_plan(plan, tmp_path, plan["execution"]["program_artifact"], dict(path=path.name, sha256=gov.file_hash(path)))
    registered = gov.register(bound, tmp_path)
    registration_ref = dict(path=registered.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(registered))
    outcome = runner.run_registered_trial(tmp_path, registration_ref, "fixed_rules")
    assert outcome["status"] == "RESEARCH_MORE"
    published = publish_terminal_report(tmp_path, registration_ref)
    report = gov._read_verified_json(tmp_path, published["report_artifact"])
    params = bound["trial_specs"][0]["parameters"]
    run, manifest = build_research_run(root=tmp_path, candidate_id=bound["candidate_id"], candidate_version=bound["candidate_version"],
        blueprint_path=bound["blueprint"]["path"], report_paths=[], ledger_paths=[report["artifacts"]["ledger"]["path"]],
        data_snapshot_id="synthetic_fixture", context_snapshot_id=None, execution_profile=RuleExecutionProfile(release),
        parameters=params, scope=bound["scope"], protocol_report_path=published["report_artifact"]["path"], strict_blueprint=True)
    assert run.parameter_hash == bound["selection"]["parameter_hash"]
    assert manifest["execution_profile"] == release
    validation = build_validation_snapshot(run, report["metrics"], report["checks"],
        contract_ok=manifest["research_governance"]["status"] == "REPORT_CONTRACT_PASS", safety_ok=False)
    bundle = build_shadow_bundle(run, validation, root=tmp_path, execution_profile=RuleExecutionProfile(release),
        symbols=["SOL"], sleeve="generic", component="no_name_dispatch", side="LONG", timeframe="1h", strategy_parameters=params)
    assert bundle.status == "SHADOW_PAUSED"
    assert bundle.execution_profile == release
    import sys
    from analysis.strategy_factory import research_orchestrator as orchestrator
    parameters_path = tmp_path / "registered_parameters.json"
    parameters_path.write_text(json.dumps(params), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["research_orchestrator", "--root", str(tmp_path),
        "--candidate-id", bound["candidate_id"], "--candidate-version", bound["candidate_version"],
        "--blueprint", bound["blueprint"]["path"], "--ledger", report["artifacts"]["ledger"]["path"],
        "--symbol", "SOL", "--sleeve", "generic", "--side", "LONG", "--timeframe", "1h", "--data-snapshot-id", "synthetic_fixture",
        "--protocol-report", published["report_artifact"]["path"], "--parameters-json", str(parameters_path)])
    assert orchestrator.main() == 0
    outputs = json.loads(capsys.readouterr().out)
    packaged = gov.read(Path(outputs["bundle"]))
    assert packaged["status"] == "SHADOW_PAUSED"
    assert packaged["execution_profile"] == release
    assert not (tmp_path / "analysis/runs/latest_shadow_bundle.json").exists()


def test_control_roster_has_a_central_cli_before_registration(tmp_path, monkeypatch, capsys):
    import sys
    from analysis.strategy_factory import research_governance as gov
    plan = rule_plan(tmp_path)
    from research.validation.rule_controls import SOURCE, BLOCK_SOURCE
    for relative in (SOURCE, BLOCK_SOURCE, "research/validation/economic_assessment.py", "analysis/strategy_factory/registered_control_replay.py"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    path = tmp_path / "control_request.json"
    path.write_text(json.dumps(dict(plan=plan, random_runs=2, monte_carlo_runs=2)), encoding="utf-8")
    monkeypatch.setattr(gov, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["research_governance", "rule-lock-controls", str(path)])
    gov.main()
    locked = json.loads(capsys.readouterr().out)
    assert locked["rule_gate_protocol"]["random_runs"] == 2
    assert locked["rule_gate_protocol"]["monte_carlo_runs"] == 2
    assert locked["selection"]["max_trials"] == 1
    assert locked["strategy_identity"] == plan["strategy_identity"]
    gov.register(locked, tmp_path)
    with pytest.raises(SystemExit) as error:
        gov.main()
    assert error.value.code == 2
    assert "immutable" in capsys.readouterr().out


@pytest.mark.parametrize("alteration", ["none", "missing_event", "wrong_rate", "metadata_only"])
def test_funding_completeness_compares_captured_cash_records_not_metadata(tmp_path, alteration):
    from analysis.strategy_factory import research_governance as gov
    from research.execution.registered_inputs import verify_registered_inputs
    from research.execution.rule_execution import prepare
    from research.validation.rule_gates import funding_coverage
    plan = rule_plan(tmp_path)
    events = prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))[4]
    provider = dict(schema_version="registered_funding_cash_records_v1", symbol="SOL", start=plan["scope"]["start"], end=plan["scope"]["end"],
        events=[{k:v for k,v in e.items() if k != "symbol"} for e in events])
    if alteration == "metadata_only":
        provider = dict(symbol="SOL", start=plan["scope"]["start"], end=plan["scope"]["end"], settlements=[e["timestamp"] for e in events])
    path = tmp_path / "provider.json"
    path.write_text(json.dumps(provider), encoding="utf-8")
    origin = dict(path=path.name, sha256=gov.file_hash(path))
    schedule = dict(schema_version="funding_settlement_schedule_v1", symbol="SOL", start=plan["scope"]["start"], end=plan["scope"]["end"],
        settlements=[e["timestamp"] for e in events], source_artifact=origin)
    path = tmp_path / "funding_schedule.json"
    path.write_text(json.dumps(schedule), encoding="utf-8")
    plan["inputs"] += [dict(origin, role="context", input_kind="funding_schedule_source", symbol="SOL"),
        dict(path=path.name, sha256=gov.file_hash(path), role="context", input_kind="funding_schedule", symbol="SOL")]
    if alteration == "missing_event": events.pop()
    if alteration == "wrong_rate": events[0]["funding_rate"] *= 2
    if alteration == "metadata_only":
        with pytest.raises(ValueError, match="not a copied date roster"):
            funding_coverage(tmp_path, plan, events)
    else:
        assert funding_coverage(tmp_path, plan, events)["status"] == ("PASS" if alteration == "none" else "FAIL")


def test_runtime_helper_drift_and_in_memory_rule_changes_are_blocked(tmp_path, monkeypatch):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from research.execution import rule_release
    from live_trading.strategies.declarative import RuleProgramAdapter
    from live_trading.core.rule_observer import RuleEconomicObserver
    plan = rule_plan(tmp_path)
    release = rule_release.create_profile(profile(), program(), plan["execution"]["profile_id"])
    path = tmp_path / "runtime_release.json"
    path.write_text(json.dumps(release), encoding="utf-8")
    bound = bind_rule_plan(plan, tmp_path, plan["execution"]["program_artifact"], dict(path=path.name, sha256=gov.file_hash(path)))
    params = copy.deepcopy(bound["trial_specs"][0]["parameters"])
    assert set(params["runtime_source_hashes"]) == rule_release.RUNTIME_SOURCES
    bundle = dict(candidate_id=bound["candidate_id"], candidate_version=bound["candidate_version"], blueprint_hash=bound["strategy_identity"]["blueprint_hash"],
        execution_profile=release, strategy_parameters=params, side="LONG", timeframe="1h", symbols=["SOL"], component="generic")
    adapter = RuleProgramAdapter(tmp_path, bundle)
    bundle["strategy_parameters"]["runtime_source_hashes"].clear()
    assert adapter.analyze_closed(pd.DataFrame(), "SOL", decision_at=pd.Timestamp("2026-01-02T00:00Z")).signal is None
    adapter.program["setup"]["right"]["value"] = 999
    with pytest.raises(ValueError, match="contract changed"):
        adapter.analyze_closed(pd.DataFrame(), "SOL", decision_at=pd.Timestamp("2026-01-02T00:00Z"))
    bundle["strategy_parameters"] = copy.deepcopy(bound["trial_specs"][0]["parameters"])
    adapter = RuleProgramAdapter(tmp_path, bundle)
    # Verify against a copied fixture repository; never edit workspace code.
    monkeypatch.setattr(rule_release, "__file__", str(tmp_path / "research/execution/rule_release.py"))
    (tmp_path / "data/decision_schedule.py").write_text("# changed helper\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source dependency"):
        adapter.analyze_closed(pd.DataFrame(), "SOL", decision_at=pd.Timestamp("2026-01-02T00:00Z"))
    with pytest.raises(ValueError, match="runtime source closure"):
        RuleEconomicObserver(tmp_path / "observer", program=program(), profile=release,
            strategy_identity_hash=bound["strategy_identity"]["identity_hash"], history_origin=bound["scope"]["start"])
    assert not (tmp_path / "observer").exists()


def test_observed_historical_receipts_after_claim_are_not_executable(tmp_path):
    from research.execution.rule_execution import execute_rule_trial
    from research.execution.registered_inputs import verify_registered_inputs
    plan = rule_plan(tmp_path)
    spec = plan["trial_specs"][0]
    receipt = dict(strategy_identity_hash=plan["strategy_identity"]["identity_hash"], trial_id=spec["trial_id"],
        parameter_hash=spec["trial_config_hash"], claimed_at="2025-12-31T00:00:00Z")
    with pytest.raises(ValueError, match="after its trial claim"):
        execute_rule_trial(plan, spec, receipt, verify_registered_inputs(tmp_path, plan["inputs"]))


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_shared_wallet_observer_restart_no_duplicate_trade_and_correction_pause(tmp_path, side):
    import sqlite3
    from live_trading.core.rule_observer import RuleEconomicObserver
    p = program(side)
    raw = {"SOL": frame(16)}
    clocks = {"SOL": pd.Series(raw["SOL"].index + pd.Timedelta(hours=1), index=raw["SOL"].index)}
    marks = {"SOL": raw["SOL"][["open","high","low","close"]].copy()}
    funding = [dict(symbol="SOL", timestamp=raw["SOL"].index[2].isoformat(), funding_rate=.001, mark_price=100.)]
    kwargs = dict(program=p, profile=profile(), strategy_identity_hash="a"*64, history_origin=raw["SOL"].index[0].isoformat())
    observer = RuleEconomicObserver(tmp_path, **kwargs)
    first = observer.advance({s:f.iloc[:10] for s,f in raw.items()}, {s:f.iloc[:10] for s,f in clocks.items()}, {s:f.iloc[:10] for s,f in marks.items()}, funding,
        decision_at=raw["SOL"].index[10])
    assert first["closed_trades"] > 0
    restarted = RuleEconomicObserver(tmp_path, **kwargs)
    duplicate = restarted.advance({s:f.iloc[:10] for s,f in raw.items()}, {s:f.iloc[:10] for s,f in clocks.items()}, {s:f.iloc[:10] for s,f in marks.items()}, funding,
        decision_at=raw["SOL"].index[10])
    assert duplicate["already_committed"] and duplicate["newly_published_trades"] == 0
    result = restarted.advance(raw, clocks, marks, funding, decision_at=raw["SOL"].index[-1]+pd.Timedelta(hours=1))
    assert result["closed_trades"] >= first["closed_trades"]
    assert not result["actual_exchange_fills_verified"]
    assert not result["shadow_admission_granted"]
    with sqlite3.connect(restarted.path) as db:
        assert db.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == result["closed_trades"]
    damaged = copy.deepcopy(raw)
    damaged["SOL"].iloc[0, damaged["SOL"].columns.get_loc("close")] = 100.5
    with pytest.raises(ValueError, match="consumed market facts changed"):
        restarted.advance(damaged, clocks, marks, funding, decision_at=raw["SOL"].index[-1]+pd.Timedelta(hours=1))
    with pytest.raises(ValueError, match="invalidated"):
        restarted.advance(raw, clocks, marks, funding, decision_at=raw["SOL"].index[-1]+pd.Timedelta(hours=1))


def test_runtime_program_uses_collision_renamed_immutable_copy(tmp_path):
    from live_trading.strategies.declarative import RuleProgramAdapter
    from analysis.strategy_factory import research_governance as gov
    plan = rule_plan(tmp_path)
    params = dict(program_artifact=plan["execution"]["program_artifact"], strategy_identity=plan["strategy_identity"])
    directory = tmp_path / "bundle"
    (directory/"artifacts").mkdir(parents=True)
    raw = (tmp_path/params["program_artifact"]["path"]).read_bytes()
    copy_path = directory/"artifacts"/"collision--program.json"
    copy_path.write_bytes(raw)
    origin = dict(params["program_artifact"], kind="registered_plan_input", byte_size=len(raw))
    manifest = dict(run=dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"], parameter_hash=gov.digest(params), artifacts=[origin]),
        immutable_artifacts=[dict(origin, path="analysis/runs/example/artifacts/collision--program.json")])
    (directory/"artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    bundle = dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"], side="LONG", timeframe="1h", symbols=["SOL"],
        component="renamed_copy", strategy_parameters=params, _source_path=str(directory/"shadow_bundle.json"))
    (tmp_path/params["program_artifact"]["path"]).write_text("{}", encoding="utf-8")
    assert RuleProgramAdapter(directory, bundle).program == program()
    copy_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        RuleProgramAdapter(directory, bundle)


def test_parallel_control_workers_match_the_sequential_slots(tmp_path):
    from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner
    from analysis.strategy_factory.rule_plan import lock_rule_controls
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.rule_controls import execute, SOURCE, BLOCK_SOURCE
    paths = (SOURCE, BLOCK_SOURCE, "research/validation/economic_assessment.py", "analysis/strategy_factory/registered_control_replay.py")
    summaries, results, gates = {}, {}, {}
    for name, workers in (("sequential", 1), ("parallel", 2)):
        root = tmp_path / name
        root.mkdir()
        plan = rule_plan(root)
        for relative in paths:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / relative).read_bytes())
        plan = lock_rule_controls(plan, root, random_runs=3, monte_carlo_runs=2)
        path = gov.register(plan, root)
        reference = dict(path=path.relative_to(root).as_posix(), sha256=gov.file_hash(path))
        assert runner.run_registered_trial(root, reference, "fixed_rules")["status"] == "RESEARCH_MORE"
        report = publish_terminal_report(root, reference)
        assessment_ref = execute(root, report["report_artifact"], workers=workers)
        summary = gov._read_verified_json(root, assessment_ref)
        from research.validation.rule_gates import publish as publish_gates
        gated = publish_gates(root, report["report_artifact"], controls_ref=assessment_ref, workers=workers)
        gates[name] = {k: v["status"] for k, v in gated["checks"].items()}
        summaries[name] = {k: summary[k] for k in ("claimed_cases", "completed_cases", "errors", "random_control", "monte_carlo")}
        results[name] = [{k: v for k, v in gov._read_verified_json(root, ref).items() if k in ("status", "case", "result", "reason")}
                         for ref in summary["outcomes"]]
    assert summaries["parallel"] == summaries["sequential"] and summaries["parallel"]["errors"] == 0
    assert results["parallel"] == results["sequential"]
    assert gates["parallel"] == gates["sequential"]  # parallel recomputation reaches the same gate statuses
    with pytest.raises(ValueError, match="workers"):
        execute(tmp_path / "parallel", report["report_artifact"], workers=0)


def test_rule_chain_runs_every_step_with_one_isolated_raw_execution(tmp_path, monkeypatch):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.rule_chain import run_chain
    from analysis.strategy_factory.rule_plan import lock_rule_controls
    from research.execution import rule_execution
    from research.validation.rule_controls import SOURCE, BLOCK_SOURCE
    paths = (SOURCE, BLOCK_SOURCE, "research/validation/economic_assessment.py", "analysis/strategy_factory/registered_control_replay.py")
    plan = rule_plan(tmp_path)
    for relative in paths:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    plan = lock_rule_controls(plan, tmp_path, random_runs=2, monte_carlo_runs=2)
    path = gov.register(plan, tmp_path)
    reference = dict(path=path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(path))
    workers_started = []
    real_run = rule_execution.subprocess.run
    monkeypatch.setattr(rule_execution.subprocess, "run", lambda *a, **k: workers_started.append(1) or real_run(*a, **k))
    monkeypatch.setattr(rule_execution, "_VERIFIED_REPLAYS", {})
    chain = run_chain(tmp_path, reference, "fixed_rules", controls=True)
    assert chain["trial_status"] == "RESEARCH_MORE" and chain["gates"]["validation"] == "REPORT_CONTRACT_PASS"
    assert chain["controls_artifact"] is not None and set(chain["timings_seconds"]) >= {"execute", "report", "independent_signal", "controls", "gates"}
    assert len(workers_started) == 1  # report/independent/gates validations reuse the one verified raw execution
    assert chain["shadow_allowed"] is False and chain["live_allowed"] is False
