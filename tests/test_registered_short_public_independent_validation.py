from __future__ import annotations

import hashlib
import json

import pandas as pd

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_short_input_adapter as short_adapter
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_short_execution import (
    SHORT_REGISTERED_EXECUTION_VERSION,
    execute_registered_short_trial,
)
from analysis.strategy_factory.registered_short_input_adapter import (
    SHORT_CANDIDATE_REGIMES,
    SHORT_CANDIDATE_VERSION,
    prepare_registered_short_inputs,
)
from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS
from analysis.strategy_factory.trial_receipts import (
    get_trial_execution_state,
    seal_trial_receipts,
)
from test_registered_short_execution import _fixture as _execution_fixture
from test_registered_short_input_adapter import (
    _fixture as _captured_raw_fixture,
    _stub_classifier,
)
from tests.test_research_governance_v2 import _plan as _v2_plan_fixture


_ORACLE_PATH = "analysis/strategy_factory/registered_short_signal_reference.py"


def _metric_window(rows: list[dict], start: pd.Timestamp, end: pd.Timestamp) -> dict:
    selected = sorted(
        (
            row
            for row in rows
            if start <= pd.Timestamp(row["exit_time"]) < end
        ),
        key=lambda row: pd.Timestamp(row["exit_time"]),
    )
    net_returns = [float(row["net_return_bps"]) for row in selected]
    equity = peak = max_drawdown = 0.0
    for value in net_returns:
        equity += value
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return {
        "return_basis": "unlevered_fixed_notional_bps",
        "trade_count": len(selected),
        "net_bps": sum(net_returns),
        "gross_winner_bps": sum(max(value, 0.0) for value in net_returns),
        "gross_loser_bps": sum(min(value, 0.0) for value in net_returns),
        "max_dd_bps": max_drawdown,
    }


def _reference(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": gov.file_hash(path)}


def test_registered_short_raw_trial_public_report_keeps_independent_gate_unresolved(
    tmp_path, monkeypatch
):
    candidate_id = IDS[1]
    candidate_version = SHORT_CANDIDATE_VERSION
    candidate_pair = (candidate_id, candidate_version)
    total_bars = 485 * 24
    raw_plan, raw_refs, index, _, _ = _captured_raw_fixture(
        tmp_path,
        candidate_pair,
        history_bars=total_bars,
        scope_start_bar=0,
        scope_bars=total_bars,
        history_start="2024-01-01",
    )

    execution_plan, trial_spec, _, execution_inputs, _ = _execution_fixture(
        candidate_id=candidate_id,
    )
    code_entries = tuple(
        entry
        for entry in execution_inputs.verified_inputs
        if entry.reference.get("role") == "code"
    )
    code_refs = [dict(entry.reference) for entry in code_entries]
    for entry in code_entries:
        captured_path = tmp_path / entry.reference["path"]
        captured_path.parent.mkdir(parents=True, exist_ok=True)
        captured_path.write_bytes(entry.verified_bytes)

    oracle_bytes = (gov.ROOT / _ORACLE_PATH).read_bytes()
    oracle_ref = {
        "path": _ORACLE_PATH,
        "sha256": hashlib.sha256(oracle_bytes).hexdigest(),
        "role": "code",
    }
    oracle_copy = tmp_path / _ORACLE_PATH
    oracle_copy.parent.mkdir(parents=True, exist_ok=True)
    oracle_copy.write_bytes(oracle_bytes)
    code_refs.append(oracle_ref)
    assert [
        ref
        for ref in code_refs
        if ref.get("role") == "code" and ref.get("path") == _ORACLE_PATH
    ] == [oracle_ref]

    plan = _v2_plan_fixture(tmp_path)
    plan["experiment_id"] = "registered_short_public_independent_validation"
    plan["candidate_id"] = candidate_id
    plan["candidate_version"] = SHORT_REGISTERED_EXECUTION_VERSION
    plan["candidate_family"] = candidate_id
    plan["scope"] = raw_plan["scope"]
    plan["input_time_policy"] = raw_plan["input_time_policy"]
    plan["split"] = {
        "train_end": index[365 * 24].isoformat(),
        "evaluation_start": index[395 * 24].isoformat(),
        "holdout_start": index[455 * 24].isoformat(),
        "purge_bars": 96,
        "embargo_bars": 3,
        "holdout_previously_seen": True,
    }
    plan["execution"]["max_label_horizon_bars"] = 96
    plan["execution"]["entry_latency_bars"] = 0
    plan["seed"] = trial_spec["seed"]
    plan["selection"]["max_trials"] = 1
    plan["trial_specs"] = [trial_spec]
    plan["evaluated_periods"] = [{
        "period_id": "registered_validation_window",
        "start": plan["split"]["evaluation_start"],
        "end": plan["scope"]["end"],
        "previously_seen": True,
    }]

    # Keep the common v2 contract fixtures for blueprint/baseline/profile fields,
    # then bind the actual SHORT runtime source set and captured raw inputs.
    plan["inputs"] = [
        *(ref for ref in plan["inputs"] if ref.get("role") != "code"),
        *raw_refs,
        *code_refs,
    ]
    plan["executable_source_artifacts"] = {
        role: dict(reference)
        for role, reference in execution_plan["executable_source_artifacts"].items()
    }
    identity = dict(plan["strategy_identity"])
    identity["candidate_id"] = candidate_id
    identity["candidate_version"] = candidate_version
    identity["executable_sources"] = {
        role: reference["sha256"]
        for role, reference in plan["executable_source_artifacts"].items()
    }
    identity.pop("identity_hash", None)
    from analysis.pipeline_contracts import strategy_definition_inputs
    identity["definition_inputs"] = strategy_definition_inputs(plan["inputs"])
    identity["identity_hash"] = canonical_hash(identity)
    plan["strategy_identity"] = identity

    registration_path = gov.register(plan, tmp_path)
    registration_ref = _reference(tmp_path, registration_path)
    registration = gov.registration(tmp_path, registration_path)

    # The real raw input preparation and SHORT execution run under the test's
    # deterministic regime classifier. run_registered_trial still performs
    # its durable claim, result publication, artifact publication, and outcome.
    _stub_classifier(
        monkeypatch,
        SHORT_CANDIDATE_REGIMES[(candidate_id, candidate_version)],
    )

    def execute_captured_raw(plan, spec, receipt, _code_inputs, *, project_root):
        all_inputs = verify_registered_inputs(project_root, plan["inputs"])
        prepared = prepare_registered_short_inputs(plan, all_inputs)
        return execute_registered_short_trial(
            plan, spec, receipt, all_inputs, prepared
        ).to_payload()

    monkeypatch.setitem(
        runner._STATIC_ADAPTERS,
        (candidate_id, candidate_version),
        execute_captured_raw,
    )
    trial_id = trial_spec["trial_id"]
    execution = runner.run_registered_trial(
        tmp_path, registration_ref, trial_id
    )

    assert execution["status"] == "RESEARCH_MORE"
    assert execution["already_terminal"] is False
    result_ref = execution["result_artifact"]
    result = gov._read_verified_json(tmp_path, result_ref)
    assert result["status"] == "RESEARCH_MORE"
    assert {"execution", "decision_trace", "ledger"} <= set(
        result["execution_artifacts"]
    )
    state = get_trial_execution_state(tmp_path, registration)
    assert state["claims"] == [execution["receipt"]]
    assert state["outcomes"] == [execution["outcome"]]

    sealed = seal_trial_receipts(tmp_path, registration)
    assert sealed["terminal"] is True
    assert sealed["receipts"] == [execution["receipt"]]

    ledger_ref = result["execution_artifacts"]["ledger"]
    ledger = gov._read_verified_json(tmp_path, ledger_ref)
    ledger_rows = ledger["rows"]
    scope_start = pd.Timestamp(plan["scope"]["start"])
    scope_end = pd.Timestamp(plan["scope"]["end"])
    train_end = pd.Timestamp(plan["split"]["train_end"])
    evaluation_start = pd.Timestamp(plan["split"]["evaluation_start"])
    holdout_start = pd.Timestamp(plan["split"]["holdout_start"])
    recent_start = max(scope_start, scope_end - pd.Timedelta(days=120))
    metrics = {
        "train_diagnostic": _metric_window(ledger_rows, scope_start, train_end),
        "evaluation": _metric_window(ledger_rows, evaluation_start, holdout_start),
        "holdout": _metric_window(ledger_rows, holdout_start, scope_end),
        "recent_120d": _metric_window(ledger_rows, recent_start, scope_end),
    }

    baseline_path = tmp_path / "baseline_comparison.json"
    baseline_path.write_text(
        json.dumps({
            "status": "NOT_VALIDATED",
            "reason": "This integration fixture does not evaluate baseline economics.",
        }),
        encoding="utf-8",
    )
    environment_path = tmp_path / "environment.json"
    environment_path.write_text(
        json.dumps({"execution_status": result["status"], "python": "pytest"}),
        encoding="utf-8",
    )
    human_report_path = tmp_path / "research_report.md"
    human_report_path.write_text(
        "# Registered SHORT integration\n\n"
        "The report contract is checked. Independent raw feature and regime "
        "reconstruction remains unresolved; this is not shadow permission.\n",
        encoding="utf-8",
    )

    trial = {
        "trial_id": trial_id,
        "receipt": execution["receipt"],
        "status": result["status"],
        "started_at": result["started_at"],
        "finished_at": result["finished_at"],
        "train_score": result["train_score"],
        "train_observations_artifact": result["train_observations_artifact"],
        "reason": result["reason"],
        "artifact": result_ref,
    }
    report = {
        "schema_version": "research_report_v2",
        "experiment_id": plan["experiment_id"],
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "registration": registration_ref,
        "trial_execution_seal_hash": sealed["seal_hash"],
        "strategy_identity_hash": identity["identity_hash"],
        "candidate_family": plan["candidate_family"],
        "evaluated_periods": plan["evaluated_periods"],
        "started_at": registration["registered_at"],
        "finished_at": result["finished_at"],
        "training_pnl_included_in_headline": False,
        "ledger_dimensions": {
            "scenario_id": "registered_short_h96",
            "engine": "backtrader_reference",
        },
        "selected_trial_id": trial_id,
        "trials": [trial],
        "artifacts": {
            "ledger": ledger_ref,
            "baseline_comparison": _reference(tmp_path, baseline_path),
            "environment": _reference(tmp_path, environment_path),
            "human_report": _reference(tmp_path, human_report_path),
        },
        "metrics": metrics,
        "checks": {
            name: {
                "status": "NOT_VALIDATED",
                "reason": (
                    "Independent raw feature/regime replay is incomplete."
                    if name == "independent_signal"
                    else "Not evaluated by this contract integration fixture."
                ),
            }
            for name in gov.CHECKS
        },
        "conclusion": (
            "Registered SHORT raw execution and report accounting completed; "
            "independent signal validation and shadow admission remain unresolved."
        ),
    }

    validation = gov.validate_report(report, tmp_path)

    assert validation["status"] == "REPORT_CONTRACT_PASS"
    assert validation["research_status"] == "RESEARCH_MORE"
    assert "independent_signal" in validation["unresolved"]
    assert report["checks"]["independent_signal"]["status"] == "NOT_VALIDATED"
    assert validation["live_eligibility"] == "BLOCKED"
    assert "no automatic quality or shadow approval" in validation["warning"]
