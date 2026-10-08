from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
from research.validation.long_independent_signal import (
    ORACLE_NAME, ORACLE_PATH, recompute_selected_long_masks, validate_selected_long_independent_signal,
)
from tests.test_registered_trial_runner import _registered_long_plan


@pytest.mark.parametrize("ema_gate", [False, True])
@pytest.mark.parametrize("rule", [
    {"name": "base"},
    {"name": "temporal", "prior_shift": 4, "return48_max": 0.10,
     "return72_max": 0.15, "return96_max": 0.20, "prior_range48_max": 0.85},
    {"name": "bounded", "return24_min": -0.10, "return36_max": 0.20,
     "return120_min": -0.30, "return168_max": 0.30, "flow_z_min": -0.5,
     "oi6_max": 0.2, "oi24_min": -0.2, "funding_z_max": 1.5,
     "relative_min": -0.1, "atr_rank_max": 0.98, "shock_min": 0.8,
     "compression_max": 2.0, "rvol_min": 0.5},
])
@pytest.mark.parametrize("mode", ["and", "or", None])
def test_long_oracle_equations_match_canonical_rules_with_missing_exclusion_context(ema_gate, rule, mode):
    import numpy as np
    from research.strategies.long_core import prepare_long_frames
    from research.validation.long_reference import generate_reference_long_signal_masks

    rng = np.random.default_rng(3901)
    clock = pd.date_range("2026-01-01", periods=400, freq="1h", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.006, len(clock))))
    frame = pd.DataFrame({"close": close, "open": close * 0.998,
        "high": close * 1.008, "low": close * 0.992, "volume": 100,
        "ema24": pd.Series(close, index=clock).ewm(span=24, adjust=False).mean(),
        "return24": pd.Series(close, index=clock).pct_change(24, fill_method=None),
        "range_position48": rng.uniform(0, 1, len(clock)),
        "flow_delta": rng.uniform(-0.2, 0.2, len(clock)),
        "flow_z48": rng.normal(0, 1, len(clock)), "rvol20": rng.uniform(0.5, 2.5, len(clock)),
        "peer_basket_return_24": rng.normal(0, 0.03, len(clock)),
        "relative_strength_24": rng.normal(0, 0.03, len(clock)),
        "close_location": rng.uniform(0.4, 0.9, len(clock)),
        "oi_pct_6": rng.normal(0, 0.1, len(clock)), "oi_pct_24": rng.normal(0, 0.1, len(clock)),
        "funding_z_48": rng.normal(0, 1, len(clock)), "shock_ratio": rng.uniform(0.8, 1.8, len(clock)),
        "atr_rank_240": rng.uniform(0, 1, len(clock)), "compression_ratio96": rng.uniform(0.5, 1.5, len(clock))}, index=clock)
    frame.loc[clock[::7], "oi_pct_6"] = np.nan
    frame.loc[clock[::11], "flow_z48"] = np.nan
    config = {"range_floor": 0.1, "ret_floor": -0.1, "ema_gate": ema_gate,
        "slope_floor": -0.1, "flow_floor": -0.2, "rvol_floor": 0.5,
        "peer_floor": -0.1, "candle": "mild_upper_failure", "vol": "expansion", "context": "none"}
    source = {"scope": {"scope_start": clock[30].isoformat()}, "results": [{"mechanism_research": {
        "choices": {s: {"base_config": config, "rule": rule} for s in ("BTC", "ETH", "SOL")}}}]}
    gates = {"results": [{"gates": [] if mode is None else [{"scope": "ALL", "mode": mode,
        "conditions": [{"feature": "signal_oi6", "operator": "ge", "threshold": 0.03},
                       {"feature": "signal_return6", "operator": "le", "threshold": -0.015}]}]}]}
    raw = {s: frame.copy(deep=True) for s in ("BTC", "ETH", "SOL")}
    canonical = prepare_long_frames(raw, source_payload=source, gates_payload=gates,
                                    start=clock[0], end=clock[-1])
    reference = generate_reference_long_signal_masks(raw, source, gates)
    for symbol in raw:
        pd.testing.assert_series_equal(reference[symbol], canonical[symbol]["setup"].astype(bool), check_names=False)


def _context(root, plan, report, registration):
    trial = next(item for item in report["trials"] if item["trial_id"] == report["selected_trial_id"])
    result = gov._read_verified_json(root, trial["artifact"])
    return {"plan": plan, "v2_selected_context": {
        "registration": registration, "selected_trial_id": trial["trial_id"],
        "selected_receipt": trial["receipt"], "selected_receipt_hash": trial["receipt"]["receipt_hash"],
        "selected_result_ref": trial["artifact"], "selected_result_sha256": trial["artifact"]["sha256"],
        "selected_result": result, "selected_execution_ref": result["execution_artifacts"]["execution"],
    }}


@pytest.fixture
def selected(tmp_path):
    plan = _registered_long_plan(tmp_path, scope_bars=240)
    path = gov.register(plan, tmp_path)
    ref = {"path": path.relative_to(tmp_path).as_posix(), "sha256": gov.file_hash(path)}
    trial_id = plan["trial_specs"][0]["trial_id"]
    assert runner.run_registered_trial(tmp_path, ref, trial_id)["status"] == "RESEARCH_MORE"
    report = gov._read_verified_json(tmp_path, publish_terminal_report(tmp_path, ref)["report_artifact"])
    return _context(tmp_path, plan, report, gov.registration(tmp_path, path))


def _source(context):
    return next(ref for ref in context["plan"]["inputs"] if ref["path"] == ORACLE_PATH)


def _snapshot(mask, start, end, symbol):
    values = mask.loc[(mask.index >= pd.Timestamp(start)) & (mask.index < pd.Timestamp(end))]
    decisions = [{"time": stamp.isoformat(), "signal": bool(value)} for stamp, value in values.items()]
    lines = [f"{item['time']}|{int(item['signal'])}" for item in decisions]
    return {"symbol": symbol, "rows": len(decisions), "true_count": sum(item["signal"] for item in decisions), "decisions": decisions,
            "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(), "scope_start": start, "scope_end": end}


def _evidence(root, context, replay):
    plan, selected = replay.plan, replay.selected
    binding = {"candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
        "experiment_id": plan["experiment_id"], "registration_hash": selected["registration"]["registration_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"], "selected_trial_id": selected["selected_trial_id"],
        "selected_receipt_hash": selected["selected_receipt_hash"], "selected_result_sha256": selected["selected_result_sha256"]}
    generated = runner._publish_json_artifact(root, "oracle/generated.json", {"rows": list(replay.generated_rows)})
    ledger = gov._read_verified_json(root, replay.ledger_ref)
    source_rows = [dict(row, candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"]) for row in ledger["rows"]]
    source_ref = runner._publish_json_artifact(root, "oracle/source.json", {"rows": source_rows})
    net = sum(row["net_return_bps"] for row in replay.generated_rows)
    comparison = runner._publish_json_artifact(root, "oracle/comparison.json", {**binding, "status": "PASS",
        "source_artifact": source_ref, "selected_ledger_artifact": replay.ledger_ref, "generated_artifact": generated,
        "expected_count": len(replay.generated_rows), "actual_count": len(replay.generated_rows), "mismatch_count": 0,
        "expected_net_bps": net, "actual_net_bps": net})
    implementation = runner._publish_json_artifact(root, "oracle/implementation.json", {**binding,
        "implementation_source": {key: _source(context)[key] for key in ("path", "sha256")},
        "implementation": ORACLE_NAME, "source_read_guard": "PASS", "generated_event_count": len(replay.generated_rows)})
    start, end = plan["split"]["evaluation_start"], plan["scope"]["end"]
    return {**binding, "check_id": "independent_signal", "method": gov.CHECKS["independent_signal"], "status": "PASS",
        "implementation": ORACLE_NAME, "source_read_guard": "PASS", "parity_comparison": "PASS",
        "generated_event_count": len(replay.generated_rows), "implementation_artifact": implementation, "comparison_artifact": comparison,
        "mask_scope": {"start": start, "end": end, "symbols": plan["scope"]["symbols"], "timeframe": "1h"},
        "signal_mask_comparison": {"status": "PASS", "mismatch_count": 0,
            "by_symbol": {symbol: {"expected": _snapshot(mask, start, end, symbol), "actual": _snapshot(mask, start, end, symbol)}
                          for symbol, mask in replay.masks.items()}}}


def test_long_independent_gate_rebuilds_raw_signals_lifecycle_and_ledger(tmp_path, selected, monkeypatch):
    import research.execution.long_inputs as production
    import research.strategies.long_core as signal
    import research.validation.long_reference as reference
    forbidden = lambda *a, **k: pytest.fail("cached production/reference implementation reached independent LONG")
    monkeypatch.setattr(production, "_prepare_registered_market_frames", forbidden)
    monkeypatch.setattr(signal, "prepare_long_frames", forbidden)
    monkeypatch.setattr(reference, "generate_reference_long_signal_masks", forbidden)
    replay = recompute_selected_long_masks(tmp_path, selected, _source(selected), ORACLE_NAME)
    assert replay.setup_count > 0
    assert len(replay.generated_rows) > 0
    evidence = _evidence(tmp_path, selected, replay)
    gov._validate_pass_evidence("independent_signal", evidence, tmp_path, context=selected)


@pytest.mark.parametrize("problem", ["unregistered_source", "different_implementation", "wrong_trial", "fabricated_snapshot", "wrong_ledger"])
def test_long_independent_gate_rejects_forged_proof(tmp_path, selected, problem):
    replay = recompute_selected_long_masks(tmp_path, selected, _source(selected), ORACLE_NAME)
    evidence = _evidence(tmp_path, selected, replay)
    source = dict(_source(selected))
    name = ORACLE_NAME
    if problem == "unregistered_source":
        selected["plan"]["inputs"] = [ref for ref in selected["plan"]["inputs"] if ref["path"] != ORACLE_PATH]
    elif problem == "different_implementation":
        name = "research.strategies.long_core.prepare_long_frames"
    elif problem == "wrong_trial":
        evidence["selected_trial_id"] = "invented-trial"
    elif problem == "fabricated_snapshot":
        mask = evidence["signal_mask_comparison"]["by_symbol"]["BTC"]["actual"]
        mask["decisions"][0]["signal"] = not mask["decisions"][0]["signal"]
    else:
        comparison = gov._read_verified_json(tmp_path, evidence["comparison_artifact"])
        comparison["selected_ledger_artifact"] = comparison["generated_artifact"]
        evidence["comparison_artifact"] = runner._publish_json_artifact(tmp_path, "oracle/forged_comparison.json", comparison)
    with pytest.raises(ValueError):
        validate_selected_long_independent_signal(evidence, tmp_path, selected, source, name)


def test_public_independent_successor_keeps_parent_and_other_gates_immutable(tmp_path, selected):
    from research.validation.independent_reporting import publish_independent_successor
    from research.validation.report_successor import attach_gate_update
    registration = selected["v2_selected_context"]["registration"]
    registration_path = Path(gov.STORE) / registration["plan"]["experiment_id"] / "registration.json"
    registration_ref = {"path": registration_path.as_posix(), "sha256": gov.file_hash(tmp_path / registration_path)}
    base_ref = publish_terminal_report(tmp_path, registration_ref)["report_artifact"]
    before = (tmp_path / base_ref["path"]).read_bytes()
    base = gov._read_verified_json(tmp_path, base_ref)
    # A prior gate update must remain reachable, not be overwritten by the
    # independent update. Use an honest unresolved WF check in this fixture.
    prior = attach_gate_update(base, base_ref, "walk_forward", base["checks"]["walk_forward"], base["artifacts"]["human_report"])
    prior_ref = runner._publish_json_artifact(tmp_path, "oracle/prior_gate_report.json", prior)
    assert gov.validate_report(prior, tmp_path)["status"] == "REPORT_CONTRACT_PASS"
    output = publish_independent_successor(tmp_path, prior_ref)
    successor = gov._read_verified_json(tmp_path, output["report_artifact"])
    assert output["independent_signal_status"] == "PASS"
    assert output["validation"]["research_status"] == "RESEARCH_MORE"
    assert successor["gate_evidence_update"]["parent_report"] == prior_ref
    assert (tmp_path / base_ref["path"]).read_bytes() == before
    assert {key: value for key, value in successor["checks"].items() if key != "independent_signal"} == {
        key: value for key, value in prior["checks"].items() if key != "independent_signal"}
    assert publish_independent_successor(tmp_path, prior_ref) == output
    forged = copy.deepcopy(successor)
    forged["checks"]["causality"] = forged["checks"]["independent_signal"]
    with pytest.raises(ValueError, match="unrelated evidence"):
        gov.validate_report(forged, tmp_path)


def test_unknown_ohlcv_availability_cannot_pass_independent_gate(tmp_path):
    from research.validation.independent_reporting import publish_independent_successor
    plan = _registered_long_plan(tmp_path, scope_bars=240)
    # Remove only observed clocks from the fixture, and preregister that the
    # remaining candles are diagnostics. No real immutable source is changed.
    plan["input_time_policy"]["unknown_ohlcv_availability"] = "bar_close_assumed_diagnostic_only"
    for ref in plan["inputs"]:
        if ref.get("input_kind") != "ohlcv_1h":
            continue
        path = tmp_path / ref["path"]
        frame = pd.read_parquet(path).drop(columns=["received_at"])
        frame.to_parquet(path, index=False)
        ref.pop("availability_column", None)
        ref["sha256"] = gov.file_hash(path)
    path = gov.register(plan, tmp_path)
    registration_ref = {"path": path.relative_to(tmp_path).as_posix(), "sha256": gov.file_hash(path)}
    result = runner.run_registered_trial(tmp_path, registration_ref, plan["trial_specs"][0]["trial_id"])
    assert result["status"] == "RESEARCH_MORE"
    parent_ref = publish_terminal_report(tmp_path, registration_ref)["report_artifact"]
    output = publish_independent_successor(tmp_path, parent_ref)
    assert output["independent_signal_status"] == "NOT_VALIDATED"
    report = gov._read_verified_json(tmp_path, output["report_artifact"])
    assert "lacks observed availability" in report["checks"]["independent_signal"]["reason"]
