"""The v2 registration/report path must fail closed on provenance drift."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from analysis.pipeline_contracts import STRATEGY_IDENTITY_SCHEMA_VERSION, ResearchRun
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.research_orchestrator import build_validation_snapshot
from analysis.strategy_factory.trial_receipts import (
    claim_trial,
    list_trial_receipts,
    record_trial_outcome,
    seal_trial_receipts,
)
from tests.research_governance_fixture import write_v1_registration_fixture


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return {"path": path.name, "sha256": gov.file_hash(path)}


def _write_published_artifact(path, value):
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    path.write_bytes(raw.encode("utf-8") + b"\n")
    return {"path": path.name, "sha256": gov.file_hash(path)}


def _plan(tmp_path):
    blueprint = _write(
        tmp_path / "blueprint.json",
        {key: "defined" for key in gov.BLUEPRINT_FIELDS},
    )
    source_paths = {
        "signal": "signal.py",
        "entry": "entry.py",
        "suppression": "suppression.py",
        "exit": "exit.py",
        "sizing": "shared_sizing_risk.py",
        "risk": "shared_sizing_risk.py",
    }
    source_artifacts = {}
    code_inputs = {}
    for role, relative in source_paths.items():
        if relative not in code_inputs:
            code_inputs[relative] = _write(
                tmp_path / relative, {"source": relative}
            )
        source_artifacts[role] = code_inputs[relative]
    data = _write(tmp_path / "data.json", {"data": "pinned"})
    execution = _write(tmp_path / "execution.json", {"execution": "pinned"})
    catalog = _write(tmp_path / "catalog.json", {"catalog": "pinned"})
    identity = {
        "schema_version": STRATEGY_IDENTITY_SCHEMA_VERSION,
        "candidate_id": "TEST_CANDIDATE",
        "candidate_version": "v2",
        "blueprint_hash": gov.digest(gov.read(tmp_path / "blueprint.json")),
        "execution_profile_hash": "a" * 64,
        "parameter_hash": "b" * 64,
        "executable_sources": {
            role: source_artifacts[role]["sha256"] for role in source_paths
        },
        "definition_inputs": {},
    }
    identity["identity_hash"] = gov.digest(identity)
    plan = {
        "schema_version": "research_plan_v2",
        "experiment_id": "test_v2_claims",
        "candidate_id": identity["candidate_id"],
        "candidate_version": identity["candidate_version"],
        "question": "Does the registered decision chain work?",
        "hypothesis": "A deterministic chain is reproducible.",
        "falsification": "A mismatched trace rejects the claim.",
        "change_scope": ["validation"],
        "baseline": data,
        "blueprint": blueprint,
        "inputs": [
            dict(data, role="data"),
            *[dict(ref, role="code") for ref in code_inputs.values()],
            dict(execution, role="execution"),
            dict(catalog, role="catalog"),
        ],
        "scope": {
            "symbols": ["SOL"], "regimes": ["ALL"], "timeframe": "1h",
            "start": "2026-01-01T00:00:00Z", "end": "2026-01-10T00:00:00Z",
        },
        "split": {
            "train_end": "2026-01-03T00:00:00Z",
            "evaluation_start": "2026-01-04T00:00:00Z",
            "holdout_start": "2026-01-06T00:00:00Z",
            "purge_bars": 2,
            "embargo_bars": 1,
            "holdout_previously_seen": True,
        },
        "execution": {
            "profile_id": "test_profile", "profile_hash": "a" * 64,
            "max_label_horizon_bars": 2, "entry_latency_bars": 0,
            "fee_model": "fee", "slippage_model": "slippage", "funding_model": "funding",
            "return_basis": "unlevered_fixed_notional_bps",
        },
        "selection": {
            "objective": "maximize_train_score", "threshold_source": "train_only",
            "max_trials": 2, "parameter_hash": "b" * 64,
            "metric": "train_score", "score_formula": "sum_net_bps", "direction": "max",
            "tie_breaker": "lexicographic_trial_id",
        },
        "seed": 17,
        "strategy_identity": identity,
        "executable_source_artifacts": source_artifacts,
        "candidate_family": "test_mechanism_family",
        "evaluated_periods": [
            {"period_id": "historical_v1", "start": "2026-01-01T00:00:00Z",
             "end": "2026-01-10T00:00:00Z", "previously_seen": True}
        ],
    }
    return plan


def _walk_forward_schedule():
    from analysis.strategy_factory.temporal_validation import walk_forward_schedule_hash

    schedule = {
        "schema_version": "registered_walk_forward_schedule_v1",
        "method": "purged_rolling_raw_execution_v1",
        "timeframe": "1h",
        "purge_bars": 2,
        "embargo_bars": 1,
        "label_horizon_bars": 2,
        "folds": [{
            "fold_id": "fold_001",
            "symbol": "SOL",
            "train_start": "2026-01-01T00:00:00Z",
            "train_end_exclusive": "2026-01-03T00:00:00Z",
            "test_start": "2026-01-04T00:00:00Z",
            "test_end_exclusive": "2026-01-05T00:00:00Z",
        }],
    }
    schedule["schedule_sha256"] = walk_forward_schedule_hash(schedule)
    return schedule


def _selected_walk_forward_context(tmp_path):
    plan = {
        "experiment_id": "selected_short_walk_forward_test",
        "candidate_id": "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
        "candidate_version": "short_h96_rolling_raw_v1",
        "strategy_identity": {"identity_hash": "a" * 64},
        "walk_forward_schedule": _walk_forward_schedule(),
        "inputs": [{"path": "registered_input.csv", "sha256": "b" * 64, "role": "data"}],
        "selection": {"max_trials": 1},
    }
    parameters = {"entry_threshold": 0.25}
    trial_spec = {
        "trial_id": "selected-trial",
        "parameters": parameters,
        "seed": 17,
        "trial_config_hash": gov.digest({"parameters": parameters, "seed": 17}),
    }
    plan["trial_specs"] = [trial_spec]
    receipt = {
        "trial_id": trial_spec["trial_id"],
        "parameter_hash": trial_spec["trial_config_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "receipt_hash": "c" * 64,
    }
    result = {
        "trial_id": trial_spec["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "status": "PASS",
    }
    result_ref = _write_published_artifact(tmp_path / "selected_result.json", result)
    registration = {
        "schema_version": "research_registration_v2",
        "registration_hash": "d" * 64,
        "plan": plan,
    }
    registration_ref = {"path": "registration.json", "sha256": "e" * 64}
    context = {
        "plan": plan,
        "v2_selected_context": {
            "selected_trial_id": trial_spec["trial_id"],
            "selected_receipt_hash": receipt["receipt_hash"],
            "selected_result_sha256": result_ref["sha256"],
            "selected_result_ref": result_ref,
            "selected_result": result,
            "selected_receipt": receipt,
            "registration_hash": registration["registration_hash"],
            "registration": registration,
            "registration_ref": registration_ref,
            "trial_spec": trial_spec,
        },
    }
    return context


def _write_selected_walk_forward_artifact(root, path, value):
    reference = _write_published_artifact(path, value)
    reference["path"] = path.relative_to(root).as_posix()
    return reference


def _selected_walk_forward_artifacts(tmp_path, context):
    (tmp_path / "wf").mkdir(parents=True, exist_ok=True)
    plan = context["plan"]
    selected = context["v2_selected_context"]
    schedule = plan["walk_forward_schedule"]
    common = {
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "registration_hash": selected["registration_hash"],
        "selected_trial_id": selected["selected_trial_id"],
        "selected_receipt_hash": selected["selected_receipt_hash"],
        "selected_result_sha256": selected["selected_result_sha256"],
        "fold_schedule_sha256": schedule["schedule_sha256"],
        "raw_input_hashes": {"registered_input.csv": "b" * 64},
    }
    scheduled_fold = schedule["folds"][0]
    binding = {**common, **scheduled_fold}
    trade = {
        "trade_id": "fold-trade-1",
        "net_return_bps": 5.0,
        "exit_time": "2026-01-04T01:00:00Z",
    }
    artifacts = {}
    for name in (
        "raw_input_manifest", "signal_rows", "decision_trace",
        "shared_engine_execution", "trade_ledger",
    ):
        payload = {
            "artifact_kind": f"registered_walk_forward_{name}",
            "schema_version": "registered_walk_forward_fold_artifact_v1",
            **binding,
            "synthetic_evidence": name,
        }
        if name == "trade_ledger":
            payload.update({"ledger_hash": gov.digest([trade]), "rows": [trade]})
        payload["artifact_sha256"] = gov.digest(payload)
        artifacts[name] = payload
    fold = {
        **binding,
        "status": "EXECUTED",
        "refit_evidence_sha256": gov.digest({"refit": "fold_001"}),
        "artifacts": artifacts,
    }
    replay = {
        "artifact_kind": "registered_walk_forward_replay",
        "schema_version": "registered_walk_forward_replay_v1",
        "status": "EXECUTED",
        "validation_status": "NOT_VALIDATED",
        "reason": "Synthetic deterministic SHORT replay for governance tests.",
        **common,
        "folds": [fold],
    }
    replay["replay_sha256"] = gov.digest(replay)

    source_ref = _write_selected_walk_forward_artifact(
        tmp_path, tmp_path / "wf" / "source_replay.json", replay
    )
    fold_references = []
    for index, replay_fold in enumerate(replay["folds"], start=1):
        artifact_refs = {}
        artifact_hashes = {}
        for name, payload in replay_fold["artifacts"].items():
            artifact_path = tmp_path / "wf" / "folds" / f"fold-{index:04d}" / f"{name}.json"
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_ref = _write_selected_walk_forward_artifact(
                tmp_path,
                artifact_path,
                payload,
            )
            artifact_refs[name] = artifact_ref
            artifact_hashes[name] = payload["artifact_sha256"]
        fold_references.append({
            "fold_id": replay_fold["fold_id"],
            "symbol": replay_fold["symbol"],
            "status": replay_fold["status"],
            "binding": {key: replay_fold[key] for key in (
                "candidate_id", "candidate_version", "strategy_identity_hash",
                "registration_hash", "selected_trial_id", "selected_receipt_hash",
                "selected_result_sha256", "fold_schedule_sha256", "raw_input_hashes",
                "fold_id", "symbol", "train_start", "train_end_exclusive",
                "test_start", "test_end_exclusive",
            )},
            "refit_evidence_sha256": replay_fold["refit_evidence_sha256"],
            "artifacts": artifact_refs,
            "artifact_payload_sha256": artifact_hashes,
        })
    manifest = {
        "artifact_kind": "registered_selected_trial_walk_forward_replay",
        "schema_version": "selected_trial_walk_forward_replay_v1",
        "status": "EXECUTED",
        "validation_status": "NOT_VALIDATED",
        "reason": replay["reason"],
        "experiment_id": plan["experiment_id"],
        **{key: value for key, value in common.items() if key != "raw_input_hashes"},
        "registration_artifact": selected["registration_ref"],
        "report_sha256": "f" * 64,
        "source_replay_artifact": source_ref,
        "source_replay_sha256": gov.digest(replay),
        "folds": fold_references,
    }
    manifest_ref = _write_selected_walk_forward_artifact(
        tmp_path, tmp_path / "wf" / "manifest.json", manifest
    )
    evidence = {
        "registration_hash": selected["registration_hash"],
        "selected_trial_id": selected["selected_trial_id"],
        "selected_receipt_hash": selected["selected_receipt_hash"],
        "selected_result_sha256": selected["selected_result_sha256"],
        gov._SELECTED_WALK_FORWARD_REPLAY_FIELD: manifest_ref,
    }
    return evidence, replay, manifest


def _raw_control_replay(plan, tmp_path, *, register_input=True, **overrides):
    helper_path = tmp_path / "analysis" / "strategy_factory" / "registered_control_replay.py"
    serializer_path = tmp_path / "analysis" / "strategy_factory" / "registered_control_frames.py"
    helper_path.parent.mkdir(parents=True, exist_ok=True)
    helper_path.write_text("# registered raw-control helper fixture\n", encoding="utf-8")
    serializer_path.write_text("# registered frame serializer fixture\n", encoding="utf-8")
    helper_ref = {
        "path": "analysis/strategy_factory/registered_control_replay.py",
        "sha256": gov.file_hash(helper_path),
    }
    serializer_ref = {
        "path": "analysis/strategy_factory/registered_control_frames.py",
        "sha256": gov.file_hash(serializer_path),
    }
    if register_input:
        plan["inputs"].append({**helper_ref, "role": "code"})
        plan["inputs"].append({**serializer_ref, "role": "code"})
    replay = {
        "schema_version": "registered_raw_control_replay_plan_v1",
        "extra_latency_bars": 1,
        "random_runs": 1,
        "seed": 0,
        "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
        "source_window_id": "full_scope",
        "implementation_artifact": helper_ref,
        "frames_serializer_artifact": serializer_ref,
    }
    replay.update(overrides)
    return replay


def test_v2_plan_registers_with_immutable_identity(tmp_path):
    plan = _plan(tmp_path)
    path = gov.register(plan, tmp_path)
    value = gov.registration(tmp_path, path)
    assert value["schema_version"] == "research_registration_v2"
    assert value["plan"]["strategy_identity"]["identity_hash"] == plan["strategy_identity"]["identity_hash"]
    assert plan["executable_source_artifacts"]["sizing"] == plan["executable_source_artifacts"]["risk"]


def test_v2_plan_accepts_one_explicit_artifact_for_multiple_roles(tmp_path):
    plan = _plan(tmp_path)

    assert plan["executable_source_artifacts"]["sizing"] == plan["executable_source_artifacts"]["risk"]
    gov.validate_plan(plan, tmp_path)


def test_v2_plan_without_raw_control_replay_remains_valid(tmp_path):
    plan = _plan(tmp_path)

    assert "raw_control_replay" not in plan
    gov.validate_plan(plan, tmp_path)


def test_v2_plan_registers_hash_bound_walk_forward_fold_schedule(tmp_path):
    plan = _plan(tmp_path)
    plan["walk_forward_schedule"] = _walk_forward_schedule()

    registration_path = gov.register(plan, tmp_path)
    registered = gov.registration(tmp_path, registration_path)

    assert registered["plan"]["walk_forward_schedule"] == plan["walk_forward_schedule"]


def test_v2_plan_rejects_walk_forward_schedule_hash_drift(tmp_path):
    plan = _plan(tmp_path)
    plan["walk_forward_schedule"] = _walk_forward_schedule()
    plan["walk_forward_schedule"]["folds"][0]["test_end_exclusive"] = "2026-01-05T01:00:00Z"

    with pytest.raises(ValueError, match="schedule_sha256 mismatch"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_walk_forward_schedule_outside_registered_scope(tmp_path):
    plan = _plan(tmp_path)
    plan["walk_forward_schedule"] = _walk_forward_schedule()
    plan["walk_forward_schedule"]["folds"][0]["symbol"] = "BTC"
    from analysis.strategy_factory.temporal_validation import walk_forward_schedule_hash
    plan["walk_forward_schedule"]["schedule_sha256"] = walk_forward_schedule_hash(plan["walk_forward_schedule"])

    with pytest.raises(ValueError, match="outside registered scope"):
        gov.validate_plan(plan, tmp_path)


def test_static_registered_adapters_have_no_fold_window_replay_capability():
    from analysis.strategy_factory.registered_trial_runner import _STATIC_ADAPTERS

    assert _STATIC_ADAPTERS
    assert all(
        not callable(getattr(adapter, "replay_registered_walk_forward_folds", None))
        for adapter in _STATIC_ADAPTERS.values()
    )


def test_v2_template_pins_the_raw_control_helper_as_a_code_input():
    template_path = (
        Path(__file__).resolve().parents[1]
        / "analysis"
        / "strategy_factory"
        / "templates"
        / "research_plan_v2.template.json"
    )
    template = json.loads(template_path.read_text(encoding="utf-8"))
    implementation = template["raw_control_replay"]["implementation_artifact"]
    serializer = template["raw_control_replay"]["frames_serializer_artifact"]

    assert implementation["path"] == "analysis/strategy_factory/registered_control_replay.py"
    assert any(
        item.get("role") == "code"
        and item.get("path") == implementation["path"]
        and item.get("sha256") == implementation["sha256"]
        for item in template["inputs"]
    )
    assert serializer["path"] == "analysis/strategy_factory/registered_control_frames.py"
    assert any(
        item.get("role") == "code"
        and item.get("path") == serializer["path"]
        and item.get("sha256") == serializer["sha256"]
        for item in template["inputs"]
    )
    schedule = template["walk_forward_schedule"]
    assert schedule["schema_version"] == "registered_walk_forward_schedule_v1"
    assert schedule["method"] == "purged_rolling_raw_execution_v1"
    assert set(schedule["folds"][0]) == {
        "fold_id", "symbol", "train_start", "train_end_exclusive", "test_start", "test_end_exclusive",
    }


def test_v2_plan_registers_and_preserves_raw_control_replay_contract(tmp_path):
    plan = _plan(tmp_path)
    plan["execution"]["timing_source_window_id"] = "full_scope"
    plan["raw_control_replay"] = _raw_control_replay(
        plan, tmp_path, extra_latency_bars=2, random_runs=250, seed=-7
    )

    registration_path = gov.register(plan, tmp_path)
    registered = gov.registration(tmp_path, registration_path)
    assert registered["plan"]["raw_control_replay"] == plan["raw_control_replay"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("extra_latency_bars", True),
        ("extra_latency_bars", 0),
        ("extra_latency_bars", 25),
        ("random_runs", False),
        ("random_runs", 0),
        ("random_runs", 1001),
        ("seed", True),
    ],
)
def test_v2_plan_rejects_invalid_raw_control_replay_integer_values(tmp_path, field, value):
    plan = _plan(tmp_path)
    plan["execution"]["timing_source_window_id"] = "full_scope"
    plan["raw_control_replay"] = _raw_control_replay(plan, tmp_path)
    plan["raw_control_replay"][field] = value

    with pytest.raises(ValueError, match="raw_control_replay"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_wrong_raw_control_replay_algorithm(tmp_path):
    plan = _plan(tmp_path)
    plan["execution"]["timing_source_window_id"] = "full_scope"
    plan["raw_control_replay"] = _raw_control_replay(
        plan, tmp_path, sampling_algorithm="random_v1"
    )

    with pytest.raises(ValueError, match="sampling_algorithm"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_wrong_raw_control_replay_window(tmp_path):
    plan = _plan(tmp_path)
    plan["execution"]["timing_source_window_id"] = "evaluation"
    plan["raw_control_replay"] = _raw_control_replay(plan, tmp_path)

    with pytest.raises(ValueError, match="must match execution.timing_source_window_id"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_requires_explicit_timing_window_for_raw_control_replay(tmp_path):
    plan = _plan(tmp_path)
    plan["raw_control_replay"] = _raw_control_replay(plan, tmp_path)

    with pytest.raises(ValueError, match="requires explicit execution.timing_source_window_id"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_unexpected_raw_control_replay_field(tmp_path):
    plan = _plan(tmp_path)
    plan["execution"]["timing_source_window_id"] = "full_scope"
    plan["raw_control_replay"] = _raw_control_replay(
        plan, tmp_path, comment="unregistered"
    )

    with pytest.raises(ValueError, match="exactly the registered fields"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_raw_control_replay_source_not_registered_as_code(tmp_path):
    plan = _plan(tmp_path)
    plan["execution"]["timing_source_window_id"] = "full_scope"
    plan["raw_control_replay"] = _raw_control_replay(
        plan, tmp_path, register_input=False
    )

    with pytest.raises(ValueError, match="exactly one registered code input"):
        gov.validate_plan(plan, tmp_path)


def test_v2_raw_control_replay_rejects_non_full_prepared_scope(tmp_path):
    plan = _plan(tmp_path)
    plan["execution"]["timing_source_window_id"] = "evaluation"
    plan["raw_control_replay"] = _raw_control_replay(
        plan, tmp_path, source_window_id="evaluation"
    )

    with pytest.raises(ValueError, match="complete prepared frame scope"):
        gov.validate_plan(plan, tmp_path)


def test_v1_plan_remains_valid_without_v2_source_artifact_mapping(tmp_path):
    plan = _plan(tmp_path)
    plan["schema_version"] = "research_plan_v1"
    plan.pop("executable_source_artifacts")

    gov.validate_plan(plan, tmp_path)


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_v2_plan_requires_exact_executable_source_role_coverage(tmp_path, mutation):
    plan = _plan(tmp_path)
    if mutation == "missing":
        del plan["executable_source_artifacts"]["risk"]
    else:
        plan["executable_source_artifacts"]["optimizer"] = {
            "path": "signal.py",
            "sha256": plan["executable_source_artifacts"]["signal"]["sha256"],
        }

    with pytest.raises(ValueError, match="artifact roles must exactly match"):
        gov.validate_plan(plan, tmp_path)


@pytest.mark.parametrize(
    ("source_role", "match"),
    [
        ("entry", "StrategyIdentity source hash mismatch: signal"),
        ("data", "not exactly one registered code/execution input"),
        ("catalog", "not exactly one registered code/execution input"),
    ],
)
def test_v2_plan_rejects_wrong_path_or_non_executable_source_substitution(
    tmp_path, source_role, match
):
    plan = _plan(tmp_path)
    if source_role in {"entry"}:
        plan["executable_source_artifacts"]["signal"] = dict(
            plan["executable_source_artifacts"][source_role]
        )
    else:
        ref = next(item for item in plan["inputs"] if item["role"] == source_role)
        plan["executable_source_artifacts"]["signal"] = {
            "path": ref["path"],
            "sha256": ref["sha256"],
        }

    with pytest.raises(ValueError, match=match):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_source_reference_with_wrong_path_hash_pair(tmp_path):
    plan = _plan(tmp_path)
    plan["executable_source_artifacts"]["signal"]["path"] = "entry.py"

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_source_reference_matching_multiple_registered_inputs(tmp_path):
    plan = _plan(tmp_path)
    signal_ref = plan["executable_source_artifacts"]["signal"]
    plan["inputs"].append({**signal_ref, "role": "execution"})

    with pytest.raises(ValueError, match="not exactly one registered code/execution input"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_source_input_separator_alias_duplicate(tmp_path):
    plan = _plan(tmp_path)
    source_ref = plan["executable_source_artifacts"]["signal"]
    old_input = next(ref for ref in plan["inputs"] if ref.get("path") == source_ref["path"])
    nested_dir = tmp_path / "src"
    nested_dir.mkdir()
    nested_file = nested_dir / "signal.py"
    nested_file.write_bytes((tmp_path / source_ref["path"]).read_bytes())
    nested_ref = {"path": "src/signal.py", "sha256": gov.file_hash(nested_file)}
    assert nested_ref["sha256"] == source_ref["sha256"]

    old_input_index = plan["inputs"].index(old_input)
    plan["inputs"][old_input_index] = {**nested_ref, "role": old_input["role"]}
    plan["executable_source_artifacts"]["signal"] = nested_ref
    plan["inputs"].append({"path": "src\\signal.py", "sha256": nested_ref["sha256"], "role": "execution"})

    with pytest.raises(ValueError, match="not exactly one registered code/execution input"):
        gov.validate_plan(plan, tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="case aliases are Windows filesystem semantics")
def test_v2_plan_rejects_source_input_case_alias_duplicate(tmp_path):
    plan = _plan(tmp_path)
    source_ref = plan["executable_source_artifacts"]["signal"]
    plan["inputs"].append({
        "path": source_ref["path"].upper(),
        "sha256": source_ref["sha256"],
        "role": "execution",
    })

    with pytest.raises(ValueError, match="not exactly one registered code/execution input"):
        gov.validate_plan(plan, tmp_path)


@pytest.mark.skipif(os.name == "nt", reason="requires case-sensitive filesystem semantics")
def test_v2_plan_distinguishes_case_sensitive_source_paths(tmp_path):
    plan = _plan(tmp_path)
    source_ref = plan["executable_source_artifacts"]["signal"]
    lower_path = tmp_path / source_ref["path"]
    upper_path = tmp_path / source_ref["path"].upper()
    if upper_path.exists() and upper_path.samefile(lower_path):
        pytest.skip("temporary directory is on a case-insensitive filesystem")
    upper_path.write_bytes(lower_path.read_bytes())
    assert upper_path != lower_path
    plan["inputs"].append({
        "path": source_ref["path"].upper(),
        "sha256": source_ref["sha256"],
        "role": "execution",
    })

    gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_source_artifact_hash_not_bound_to_its_identity_role(tmp_path):
    plan = _plan(tmp_path)
    plan["executable_source_artifacts"]["signal"]["sha256"] = "0" * 64

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_identity_hash_bound_to_another_source_role(tmp_path):
    plan = _plan(tmp_path)
    plan["strategy_identity"]["executable_sources"]["signal"] = (
        plan["executable_source_artifacts"]["entry"]["sha256"]
    )
    plan["strategy_identity"]["identity_hash"] = gov.digest({
        key: value for key, value in plan["strategy_identity"].items() if key != "identity_hash"
    })

    with pytest.raises(ValueError, match="StrategyIdentity source hash mismatch: signal"):
        gov.validate_plan(plan, tmp_path)


def test_registration_rejects_caller_supplied_value_not_matching_disk(tmp_path):
    path = gov.register(_plan(tmp_path), tmp_path)
    supplied = json.loads(path.read_text(encoding="utf-8"))
    supplied["plan"]["question"] = "caller-controlled replacement"
    supplied["plan_hash"] = gov.digest(supplied["plan"])
    supplied["registration_hash"] = gov.digest(
        {key: value for key, value in supplied.items() if key != "registration_hash"}
    )

    with pytest.raises(ValueError, match="differs from verified on-disk contents"):
        gov.registration(tmp_path, path, verified_value=supplied)


def test_v2_plan_rejects_unpinned_source_and_renamed_candidate(tmp_path):
    plan = _plan(tmp_path)
    plan["strategy_identity"]["executable_sources"]["risk"] = "c" * 64
    plan["strategy_identity"]["identity_hash"] = gov.digest({
        key: value for key, value in plan["strategy_identity"].items() if key != "identity_hash"
    })
    with pytest.raises(ValueError, match="source hash"):
        gov.validate_plan(plan, tmp_path)
    plan = _plan(tmp_path)
    plan["candidate_id"] = "SAME_MECHANISM_NEW_NAME"
    with pytest.raises(ValueError, match="candidate_id mismatch"):
        gov.validate_plan(plan, tmp_path)


def test_v2_plan_rejects_holdout_claim_that_conflicts_with_seen_period(tmp_path):
    plan = _plan(tmp_path)
    plan["split"]["holdout_previously_seen"] = False
    with pytest.raises(ValueError, match="holdout exposure contradicts"):
        gov.validate_plan(plan, tmp_path)

    # A historical period ending exactly at the holdout boundary is not an
    # overlapping exposure to the held-out interval.
    plan["evaluated_periods"][0]["end"] = plan["split"]["holdout_start"]
    gov.validate_plan(plan, tmp_path)


def test_v1_registration_is_readable_idempotent_and_read_only_for_any_root(tmp_path):
    legacy_plan = _plan(tmp_path)
    legacy_plan["schema_version"] = "research_plan_v1"
    legacy_plan.pop("executable_source_artifacts")
    existing = write_v1_registration_fixture(legacy_plan, tmp_path)

    assert gov.register(legacy_plan, tmp_path) == existing
    assert gov.registration(tmp_path, existing)["schema_version"] == "research_registration_v1"
    new_legacy = dict(legacy_plan, experiment_id="new_v1_registration")
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED"):
        gov.register(new_legacy, tmp_path)
    assert not (tmp_path / gov.STORE / new_legacy["experiment_id"] / "registration.json").exists()


def _report(
    tmp_path,
    plan,
    reg_path,
    scores,
    *,
    ledger_ref=None,
    statuses=None,
    score_overrides=None,
    observation_updates=None,
    result_parameter_hash_overrides=None,
    completed_research_more=(),
    result_enrichers=None,
):
    reg = gov.read(reg_path)
    trial_specs_by_id = gov._trial_specs_by_id(plan)
    trials = []
    common = ledger_ref or _write(tmp_path / "common.json", {"trades": []})
    for trial_id, score in scores:
        status = (statuses or {}).get(trial_id, "PASS")
        reported_score = (score_overrides or {}).get(trial_id, score)
        completed_diagnostic = status == "RESEARCH_MORE" and trial_id in completed_research_more
        if status in {"ERROR", "CAPABILITY_REQUIRED"} or (status == "RESEARCH_MORE" and not completed_diagnostic):
            reported_score = None
        default_parameter_hash = (
            trial_specs_by_id[trial_id]["trial_config_hash"]
            if trial_specs_by_id is not None and trial_id in trial_specs_by_id
            else plan["selection"]["parameter_hash"]
        )
        receipt = claim_trial(
            tmp_path, reg, trial_id,
            strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
            parameter_hash=default_parameter_hash,
            candidate_family=plan["candidate_family"],
            evaluated_periods=plan["evaluated_periods"],
        )
        finished = (
            datetime.now(timezone.utc).isoformat()
            if status in {"PASS", "FAIL"} or completed_diagnostic
            else None
        )
        observations = None
        if status in {"PASS", "FAIL"} or completed_diagnostic:
            observation = {
                "artifact_kind": "train_observations", "trial_id": trial_id,
                "receipt_hash": receipt["receipt_hash"],
                "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
                "score_formula": "sum_net_bps",
                "window_start": plan["scope"]["start"],
                "window_end": plan["split"]["train_end"],
                "rows": [{
                    "event_id": f"{trial_id}-event",
                    "signal_available_at": "2026-01-02T00:00:00Z",
                    "outcome_available_at": "2026-01-02T01:00:00Z",
                    "gross_return_bps": score, "fee_bps": 0.0,
                    "slippage_bps": 0.0, "funding_pnl_bps": 0.0,
                    "net_bps": score,
                }],
            }
            observation.update((observation_updates or {}).get(trial_id, {}))
            observations = _write(tmp_path / f"{trial_id}_train.json", observation)
        reason = None if status in {"PASS", "FAIL"} else "synthetic execution did not complete"
        result = {
            "artifact_kind": "trial_result", "trial_id": trial_id,
            "receipt_hash": receipt["receipt_hash"], "status": status,
            "started_at": receipt["claimed_at"], "finished_at": finished,
            "train_score": reported_score, "reason": reason,
            "score_window": "train_only",
            "ledger_artifact": common,
        }
        if trial_specs_by_id is not None:
            result["parameter_hash"] = (result_parameter_hash_overrides or {}).get(
                trial_id, receipt["parameter_hash"]
            )
        if observations is not None:
            result["train_observations_artifact"] = observations
        enricher = (result_enrichers or {}).get(trial_id)
        if callable(enricher):
            result.update(enricher(trial_id, receipt, common, observations, finished))
        artifact = _write(tmp_path / f"{trial_id}_result.json", result)
        record_trial_outcome(tmp_path, reg, receipt, artifact)
        trial = {
            "trial_id": trial_id, "receipt": receipt, "status": status,
            "started_at": receipt["claimed_at"], "finished_at": finished,
            "train_score": reported_score, "reason": reason,
            "artifact": artifact,
        }
        if observations is not None:
            trial["train_observations_artifact"] = observations
        trials.append(trial)
    metrics = {
        name: {
            "return_basis": "unlevered_fixed_notional_bps", "trade_count": 0,
            "net_bps": 0.0, "gross_winner_bps": 0.0,
            "gross_loser_bps": 0.0, "max_dd_bps": 0.0,
        }
        for name in ("evaluation", "holdout", "recent_120d")
    }
    return {
        "schema_version": "research_report_v2",
        "experiment_id": plan["experiment_id"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "registration": {"path": str(reg_path.relative_to(tmp_path)), "sha256": gov.file_hash(reg_path)},
        "trial_execution_seal_hash": seal_trial_receipts(tmp_path, reg)["seal_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "candidate_family": plan["candidate_family"],
        "evaluated_periods": plan["evaluated_periods"],
        "started_at": reg["registered_at"],
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "training_pnl_included_in_headline": False,
        "conclusion": "Only registration and trial accounting are verified.",
        "trials": trials,
        "selected_trial_id": (
            sorted(
                (
                    (trial["trial_id"], trial["train_score"])
                    for trial in trials
                    if (
                        trial["status"] in {"PASS", "FAIL"}
                        or trial["status"] == "RESEARCH_MORE" and trial["finished_at"] is not None
                    ) and isinstance(trial["train_score"], (int, float))
                ),
                key=lambda item: (-item[1], item[0]),
            )[0][0]
            if any(
                (
                    trial["status"] in {"PASS", "FAIL"}
                    or trial["status"] == "RESEARCH_MORE" and trial["finished_at"] is not None
                ) and isinstance(trial["train_score"], (int, float))
                for trial in trials
            )
            else None
        ),
        "artifacts": {
            "ledger": common, "baseline_comparison": common,
            "environment": common, "human_report": common,
        },
        "metrics": metrics,
        "checks": {name: {"status": "NOT_VALIDATED", "reason": "not run"} for name in gov.CHECKS},
    }


def _install_code_input(plan, tmp_path, relative):
    source = Path(gov.__file__).resolve().parents[2] / relative
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    ref = {"path": relative, "sha256": gov.file_hash(target)}
    plan["inputs"] = [
        item for item in plan["inputs"]
        if not (
            item.get("role") == "code"
            and item.get("path", "").replace("\\", "/").lower() == relative.lower()
        )
    ]
    plan["inputs"].append({**ref, "role": "code"})
    return ref


def _add_supported_long_rule_inputs(plan, root):
    from analysis.pipeline_contracts import strategy_definition_inputs
    from research.strategies.identities import IDS
    recipe = json.loads((Path(__file__).resolve().parents[1] /
        "analysis/reports/bt_strategy_refs_20260907_v3_long/frozen_recipes.json").read_text(encoding="utf-8"))[IDS[0]]
    for name, kind, payload in (
        ("control_long_source.json", "long_signal_source", {"scope": {"scope_start": plan["scope"]["start"]},
            "results": [{"mechanism_research": {"choices": recipe["choices"]}}]}),
        ("control_long_gates.json", "long_exit_gates", {"results": [{"gates": recipe["gates"]}]}),
    ):
        plan["inputs"].append(dict(_write(root / name, payload), role="context", input_kind=kind))
    return strategy_definition_inputs(plan["inputs"])


def _raw_control_report_fixture(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd

    from analysis.strategy_factory import (
        backtrader_reference_strategy,
        registered_control_frames,
        registered_control_replay,
        registered_long_execution,
        registered_trial_runner,
    )
    from analysis.strategy_factory.three_reference_strategy_backtrader import IDS

    plan = _plan(tmp_path)
    plan["candidate_id"] = IDS[0]
    plan["candidate_version"] = registered_long_execution.LONG_REGISTERED_EXECUTION_VERSION
    identity = dict(plan["strategy_identity"])
    identity["candidate_id"] = plan["candidate_id"]
    identity["candidate_version"] = plan["candidate_version"]
    identity.pop("identity_hash")
    # This fixture isolates raw-control semantics, but still supplies the
    # complete supported rule definition required by a registered LONG plan.
    identity["definition_inputs"] = _add_supported_long_rule_inputs(plan, tmp_path)
    identity["identity_hash"] = gov.digest(identity)
    plan["strategy_identity"] = identity
    plan["execution"]["timing_source_window_id"] = "full_scope"
    execution_contract = {
        "side": "LONG",
        "delay": 4,
        "horizon": 48,
        "extensions": {"BTC": None, "ETH": None, "SOL": None},
        "loss_pause": True,
        "legacy_reservations": False,
        "exit_mode": "next_open",
        "fee_bps_per_side": 0.0,
        "slippage_bps_per_side": 0.0,
        "funding_model": "excluded_raw_diagnostic",
    }
    parameters = {"execution_contract": execution_contract}
    plan["selection"]["max_trials"] = 1
    plan["trial_specs"] = [{
        "trial_id": "raw-control-trial",
        "parameters": parameters,
        "seed": plan["seed"],
        "trial_config_hash": gov.digest({"parameters": parameters, "seed": plan["seed"]}),
    }]
    plan["raw_control_replay"] = _raw_control_replay(
        plan, tmp_path, extra_latency_bars=1, random_runs=4, seed=13
    )
    code_refs = {
        relative: _install_code_input(plan, tmp_path, relative)
        for relative in (
            "analysis/strategy_factory/registered_control_replay.py",
            "analysis/strategy_factory/registered_control_frames.py",
            "analysis/strategy_factory/registered_long_execution.py",
            "analysis/strategy_factory/backtrader_reference_strategy.py",
        )
    }
    plan["raw_control_replay"]["implementation_artifact"] = code_refs[
        "analysis/strategy_factory/registered_control_replay.py"
    ]
    plan["raw_control_replay"]["frames_serializer_artifact"] = code_refs[
        "analysis/strategy_factory/registered_control_frames.py"
    ]
    reg_path = gov.register(plan, tmp_path)
    registration = gov.registration(tmp_path, reg_path)

    stamps = pd.date_range("2026-01-01T00:00:00Z", periods=112, freq="h")
    opens = 100.0 + np.arange(len(stamps), dtype=float) * 0.1
    frame = pd.DataFrame({
        "open": opens,
        "high": opens + 0.1,
        "low": opens - 0.1,
        "close": opens + 0.05,
        "volume": np.ones(len(stamps)),
        "setup": np.zeros(len(stamps), dtype=int),
        "context_available": np.ones(len(stamps), dtype=bool),
        "oi6": np.zeros(len(stamps)),
        "shock": np.zeros(len(stamps)),
    }, index=stamps)
    frame.iloc[0, frame.columns.get_loc("setup")] = 1
    frame.iloc[1, frame.columns.get_loc("setup")] = 1
    # Preserve a blocked raw signal while retaining one actionable signal, so
    # the fixture can still exercise positive timing/random comparisons.
    frame.iloc[1, frame.columns.get_loc("context_available")] = False
    frames = {"SOL": frame}
    snapshot_bytes = registered_control_frames.serialize_engine_frames(frames)
    snapshot_path = tmp_path / "engine_frames.zip"
    snapshot_path.write_bytes(snapshot_bytes)
    snapshot_ref = {"path": snapshot_path.name, "sha256": gov.file_hash(snapshot_path)}
    trace_ref = _write(tmp_path / "trace.json", {"trace": "test-only binding"})
    engine_input_hash = backtrader_reference_strategy.hash_engine_inputs(frames)
    spec = gov._trial_specs_by_id(plan)["raw-control-trial"]
    _contract, engine_config = registered_long_execution._execution_contract(plan, spec)

    def enrich(_trial_id, receipt, ledger_ref, _observations_ref, _finished_at):
        ledger_payload = {
            "artifact_kind": "registered_long_trade_ledger",
            "schema_version": "registered_long_trade_ledger_v1",
            "experiment_id": plan["experiment_id"],
            "trial_id": receipt["trial_id"],
            "receipt_hash": receipt["receipt_hash"],
            "parameter_hash": receipt["parameter_hash"],
            "candidate_id": plan["candidate_id"],
            "candidate_version": plan["candidate_version"],
            "strategy_identity_hash": identity["identity_hash"],
            "rows": [],
        }
        ledger_payload["ledger_hash"] = gov.digest(ledger_payload)
        ledger_ref = _write_published_artifact(
            tmp_path / "selected_ledger.json", ledger_payload
        )
        execution_payload = {
            "artifact_kind": "registered_long_execution",
            "schema_version": registered_long_execution.LONG_REGISTERED_EXECUTION_VERSION,
            "execution_version": registered_long_execution.LONG_REGISTERED_EXECUTION_VERSION,
            "experiment_id": plan["experiment_id"],
            "trial_id": receipt["trial_id"],
            "receipt_hash": receipt["receipt_hash"],
            "parameter_hash": receipt["parameter_hash"],
            "candidate_id": plan["candidate_id"],
            "candidate_version": plan["candidate_version"],
            "strategy_identity_hash": identity["identity_hash"],
            "execution_contract": execution_contract,
            "input_artifacts": sorted(
                ({"path": item["path"], "sha256": item["sha256"]} for item in plan["inputs"]),
                key=lambda item: (item["path"], item["sha256"]),
            ),
            "engine_input_hash": engine_input_hash,
            "decision_trace_hash": gov.digest({"trace": "test-only binding"}),
            "decision_count": sum(len(item) for item in frames.values()),
            "trade_count": 0,
            "input_artifacts": sorted(
                ({"path": item["path"], "sha256": item["sha256"]} for item in plan["inputs"]),
                key=lambda item: (item["path"], item["sha256"]),
            ),
            "decision_trace_artifact": trace_ref,
            "ledger_artifact": ledger_ref,
            "engine_frames_snapshot_artifact": snapshot_ref,
        }
        execution_payload["execution_hash"] = gov.digest(execution_payload)
        execution_ref = _write_published_artifact(
            tmp_path / "selected_execution.json", execution_payload
        )
        portfolio_ref = registered_trial_runner._publish_portfolio_diagnostic(
            tmp_path, registration, receipt, execution_ref, ledger_ref
        )
        return {
            "execution_artifacts": {
                "execution": execution_ref,
                "decision_trace": trace_ref,
                "ledger": ledger_ref,
                "engine_frames_snapshot": snapshot_ref,
                "portfolio_diagnostic": portfolio_ref,
            }
        }

    monkeypatch.setattr(gov, "validate_registered_trial_result", lambda *_args, **_kwargs: None)
    report = _report(
        tmp_path,
        plan,
        reg_path,
        [("raw-control-trial", 0.0)],
        statuses={"raw-control-trial": "RESEARCH_MORE"},
        completed_research_more={"raw-control-trial"},
        observation_updates={"raw-control-trial": {"rows": []}},
        result_enrichers={"raw-control-trial": enrich},
    )
    selected_trial = report["trials"][0]
    selected_result = gov.read(tmp_path / selected_trial["artifact"]["path"])
    execution_ref = selected_result["execution_artifacts"]["execution"]
    raw_payload = registered_control_replay.replay_registered_controls(
        frames,
        engine_config,
        plan["raw_control_replay"]["seed"],
        plan["raw_control_replay"]["extra_latency_bars"],
        plan["raw_control_replay"]["random_runs"],
    )
    wrapper = {
        "artifact_kind": "registered_selected_trial_raw_control_replay",
        "schema_version": "selected_trial_raw_control_replay_v1",
        "experiment_id": plan["experiment_id"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "strategy_identity_hash": identity["identity_hash"],
        "registration_hash": registration["registration_hash"],
        "plan_contract_hash": registered_control_replay._canonical_hash(plan["raw_control_replay"]),
        "selected_trial_id": selected_trial["trial_id"],
        "selected_receipt_hash": selected_trial["receipt"]["receipt_hash"],
        "selected_result_sha256": selected_trial["artifact"]["sha256"],
        "selected_execution_sha256": execution_ref["sha256"],
        "engine_input_hash": engine_input_hash,
        "decision_count": sum(len(item) for item in frames.values()),
        "trial_seed": spec["seed"],
        "source_window_id": plan["raw_control_replay"]["source_window_id"],
        "implementation_artifact": plan["raw_control_replay"]["implementation_artifact"],
        "frames_serializer_artifact": plan["raw_control_replay"]["frames_serializer_artifact"],
        "raw_control_payload": raw_payload,
    }
    wrapper_ref = _write(tmp_path / "selected_raw_control.json", wrapper)
    base_count, base_net = gov._raw_control_trades_summary(
        raw_payload["base"]["result"]["trades"], "fixture base"
    )
    shifted_count, shifted_net = gov._raw_control_trades_summary(
        raw_payload["shifted_entry"]["result"]["trades"], "fixture shifted"
    )
    random_nets = [
        gov._raw_control_trades_summary(run["result"]["trades"], "fixture random")[1]
        for run in raw_payload["random_runs"]
    ]
    p90 = gov._quantile(random_nets, 0.90, "fixture random returns")
    common_identity = {
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": identity["identity_hash"],
        "selected_trial_id": selected_trial["trial_id"],
        "selected_receipt_hash": selected_trial["receipt"]["receipt_hash"],
        "selected_result_sha256": selected_trial["artifact"]["sha256"],
    }
    for name in ("random_p90_beaten", "timing_controls"):
        evidence = {
            "check_id": name,
            "method": gov.CHECKS[name],
            "status": "PASS",
            **common_identity,
            "raw_control_replay_artifact": wrapper_ref,
        }
        if name == "random_p90_beaten":
            evidence.update({
                "actual_net_bps": base_net,
                "p90_net_bps": p90,
                "runs": plan["raw_control_replay"]["random_runs"],
                "seed": plan["raw_control_replay"]["seed"],
                "lifecycle": "first_signal_wins_non_overlapping",
                "real_event_count": 1,
                "random_event_count": 1,
            })
        else:
            evidence.update({
                "required_scenarios": ["base", "shifted_entry"],
                "scenarios": {
                    "base": {
                        "trade_count": base_count,
                        "net_bps": base_net,
                        "latency_bars": raw_payload["base"]["engine_config"]["delay"],
                        "non_comparable_count": 0,
                    },
                    "shifted_entry": {
                        "trade_count": shifted_count,
                        "net_bps": shifted_net,
                        "latency_bars": raw_payload["shifted_entry"]["engine_config"]["delay"],
                        "non_comparable_count": 0,
                    },
                },
                "latency_map": {"base": 4, "shifted_entry": 5},
                "control_comparison": {"basis": "recomputed raw-control replay"},
            })
        evidence_ref = _write(tmp_path / f"{name}_evidence.json", evidence)
        report["checks"][name] = {"status": "PASS", "evidence": evidence_ref}
    return plan, reg_path, report, wrapper_ref, frames


def test_selected_raw_control_workflow_publishes_and_revalidates_successor(tmp_path, monkeypatch):
    from analysis.strategy_factory import registered_trial_runner

    _plan_value, _registration_path, source_report, replay_ref, _frames = _raw_control_report_fixture(
        tmp_path, monkeypatch
    )
    registration_ref = source_report["registration"]
    source_ref = _write(tmp_path / "first_report.json", source_report)
    source_bytes = (tmp_path / source_ref["path"]).read_bytes()
    calls = []

    def replay_selected(root, registration, report):
        calls.append((registration, gov.digest(report)))
        return replay_ref

    monkeypatch.setattr(
        registered_trial_runner, "run_selected_trial_control_replay", replay_selected
    )
    source_validation = gov.validate_report(source_report, tmp_path)
    first = gov.finalize_selected_trial_raw_control_successor(
        tmp_path, registration_ref, source_ref
    )
    first_report_bytes = (tmp_path / first["successor_report_artifact"]["path"]).read_bytes()
    second = gov.finalize_selected_trial_raw_control_successor(
        tmp_path, registration_ref, source_ref
    )

    assert first["status"] == "SELECTED_RAW_CONTROL_SUCCESSOR_VALID"
    assert first["report_validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert first["report_validation"]["selected_trial_id"] == source_validation["selected_trial_id"]
    assert first["raw_control_replay_artifact"] == replay_ref
    assert first["successor_report_artifact"] == second["successor_report_artifact"]
    assert first["successor_evidence_artifact"] == second["successor_evidence_artifact"]
    assert (tmp_path / source_ref["path"]).read_bytes() == source_bytes
    assert (tmp_path / first["successor_report_artifact"]["path"]).read_bytes() == first_report_bytes
    assert len(calls) == 2

    successor = gov._read_verified_json(tmp_path, first["successor_report_artifact"])
    assert {name: check["status"] for name, check in successor["checks"].items()} == {
        name: check["status"] for name, check in source_report["checks"].items()
    }
    assert gov.validate_report(successor, tmp_path)["report_hash"] == gov.digest(successor)


def test_selected_raw_control_successor_recomputes_replay_instead_of_trusting_metadata(
    tmp_path, monkeypatch
):
    from analysis.strategy_factory import registered_trial_runner

    _plan_value, _registration_path, source_report, replay_ref, _frames = _raw_control_report_fixture(
        tmp_path, monkeypatch
    )
    source_ref = _write(tmp_path / "first_report.json", source_report)
    monkeypatch.setattr(
        registered_trial_runner,
        "run_selected_trial_control_replay",
        lambda *_args: replay_ref,
    )
    finalized = gov.finalize_selected_trial_raw_control_successor(
        tmp_path, source_report["registration"], source_ref
    )
    successor = gov._read_verified_json(tmp_path, finalized["successor_report_artifact"])
    manifest = gov._read_verified_json(tmp_path, finalized["successor_evidence_artifact"])
    original_wrapper = gov._read_verified_json(tmp_path, replay_ref)
    forged_wrapper = dict(original_wrapper)
    forged_payload = dict(original_wrapper["raw_control_payload"])
    forged_payload["base"] = dict(forged_payload["base"], result={"trades": []})
    forged_wrapper["raw_control_payload"] = forged_payload
    forged_ref = _write(tmp_path / "forged_control_replay.json", forged_wrapper)
    manifest["raw_control_replay_artifact"] = forged_ref

    source_sha = source_ref["sha256"]
    evidence_directory = (
        Path("analysis/research_protocol/selected_raw_control_successors_v1")
        / source_report["experiment_id"]
        / source_sha
        / forged_ref["sha256"]
    )
    forged_manifest_ref = registered_trial_runner._publish_json_artifact(
        tmp_path,
        (evidence_directory / "successor_evidence.json").as_posix(),
        manifest,
    )
    successor["artifacts"]["selected_raw_control_successor"] = forged_manifest_ref

    with pytest.raises(ValueError, match="differs from deterministic frame replay"):
        gov.validate_report(successor, tmp_path)


def test_selected_raw_control_cli_requires_exact_hash_pinned_request(
    tmp_path, monkeypatch, capsys
):
    request = {
        "registration": {"path": "registration.json", "sha256": "a" * 64},
        "report": {"path": "first_report.json", "sha256": "b" * 64},
    }
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    called = []
    monkeypatch.setattr(gov, "ROOT", tmp_path)
    monkeypatch.setattr(
        gov,
        "finalize_selected_trial_raw_control_successor",
        lambda root, registration, report: called.append((root, registration, report)) or {"status": "ok"},
    )
    monkeypatch.setattr("sys.argv", ["research_governance", "selected-raw-control", str(request_path)])

    gov.main()

    assert called == [(tmp_path, request["registration"], request["report"])]
    assert json.loads(capsys.readouterr().out) == {"status": "ok"}


def _plan_with_trial_specs(tmp_path):
    plan = _plan(tmp_path)
    plan["selection"]["max_trials"] = 1
    parameters = {"entry_threshold": 0.25}
    seed = plan["seed"]
    plan["trial_specs"] = [{
        "trial_id": "registered-trial",
        "parameters": parameters,
        "seed": seed,
        "trial_config_hash": gov.digest({"parameters": parameters, "seed": seed}),
    }]
    return plan


def _install_forward_capture_stub(monkeypatch, *, enforce_window=False):
    from analysis.strategy_factory import three_reference_forward_evidence

    calls = []

    def validate(root, capture_ref, *, registration, ledger_ref):
        calls.append((root, capture_ref, registration, ledger_ref))
        if enforce_window:
            payload = gov._read_verified_json(root, capture_ref)
            contract = registration["plan"]["forward_observation_contract"]
            if (
                payload.get("observation_start") != contract["observation_start"]
                or payload.get("observation_end_exclusive") != contract["observation_end_exclusive"]
            ):
                raise ValueError("forward capture does not match the preregistered observation window")

    monkeypatch.setattr(
        three_reference_forward_evidence,
        "validate_forward_capture_evidence",
        validate,
        raising=False,
    )
    return calls


def _fixed_candidate_report(
    tmp_path,
    monkeypatch,
    *,
    capture_window_matches=True,
    bad_capture_hash=False,
    result_training_field=None,
):
    from analysis.strategy_factory import trial_receipts

    timeline = {"now": datetime.now(timezone.utc)}

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = timeline["now"]
            return value.astimezone(tz) if tz is not None else value.replace(tzinfo=None)

    monkeypatch.setattr(gov, "datetime", FixedDateTime)
    monkeypatch.setattr(trial_receipts, "datetime", FixedDateTime)
    registered_at = timeline["now"]
    observation_start = registered_at.replace(microsecond=0) + timedelta(hours=2)
    observation_end = observation_start + timedelta(hours=2)
    holdout_start = observation_start + timedelta(hours=1)

    plan = _plan(tmp_path)
    plan["experiment_id"] = "fixed_candidate_observation_test"
    plan["experiment_mode"] = "fixed_candidate_prospective_observation"
    plan["candidate_family"] = plan["candidate_id"]
    plan["scope"].update({
        "start": (observation_start - timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
        "end": observation_end.isoformat().replace("+00:00", "Z"),
    })
    plan["split"].update({
        "train_end": observation_start.isoformat().replace("+00:00", "Z"),
        "evaluation_start": observation_start.isoformat().replace("+00:00", "Z"),
        "holdout_start": holdout_start.isoformat().replace("+00:00", "Z"),
        "holdout_previously_seen": False,
    })
    plan["evaluated_periods"] = [{
        "period_id": "prospective_observation",
        "start": observation_start.isoformat().replace("+00:00", "Z"),
        "end": observation_end.isoformat().replace("+00:00", "Z"),
        "previously_seen": False,
    }]

    def write_ref(relative, payload):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return {"path": Path(relative).as_posix(), "sha256": gov.file_hash(path)}

    source_paths = gov._FIXED_CANDIDATE_SOURCE_PATHS
    source_artifacts = {}
    code_inputs = []
    for role, relative in source_paths.items():
        if relative not in {item["path"] for item in code_inputs}:
            code_inputs.append(write_ref(relative, {"source_role": role}))
            code_inputs[-1]["role"] = "code"
        source_ref = next(item for item in code_inputs if item["path"] == relative)
        source_artifacts[role] = {"path": relative, "sha256": source_ref["sha256"]}
    recipe_ref = write_ref("analysis/fixtures/deployed_recipe.json", {"recipe": "frozen"})
    execution_ref = write_ref("analysis/fixtures/execution_profile.json", {"profile": "frozen"})
    data_ref = write_ref("analysis/fixtures/data_snapshot.json", {"snapshot": "baseline"})
    catalog_ref = write_ref("analysis/fixtures/catalog.json", {"catalog": "frozen"})
    recipe_input = {**recipe_ref, "role": "execution"}
    plan["inputs"] = [data_ref | {"role": "data"}, execution_ref | {"role": "execution"},
                       catalog_ref | {"role": "catalog"}, recipe_input, *code_inputs]
    plan["executable_source_artifacts"] = source_artifacts
    identity = plan["strategy_identity"]
    identity["parameter_hash"] = recipe_ref["sha256"]
    identity["executable_sources"] = {
        role: artifact["sha256"] for role, artifact in source_artifacts.items()
    }
    identity["identity_hash"] = gov.digest(
        {key: value for key, value in identity.items() if key != "identity_hash"}
    )
    plan["selection"] = {
        "mode": "none", "objective": "fixed_candidate_observation",
        "threshold_source": "not_applicable", "max_trials": 1,
        "parameter_hash": recipe_ref["sha256"],
    }
    plan["forward_observation_contract"] = {
        "observation_start": observation_start.isoformat().replace("+00:00", "Z"),
        "observation_end_exclusive": observation_end.isoformat().replace("+00:00", "Z"),
        "prospective_holdout_start": holdout_start.isoformat().replace("+00:00", "Z"),
        "frozen_model_refit": False,
        "signal_entry_exit_risk_changes": False,
        "future_capture_hashes_in_registration": False,
        "deployed_recipe": recipe_ref,
    }

    reg_path = gov.register(plan, tmp_path)
    reg = gov.read(reg_path)
    trial_id = "prospective_observation"
    timeline["now"] = registered_at + timedelta(hours=1)
    receipt = claim_trial(
        tmp_path, reg, trial_id,
        strategy_identity_hash=identity["identity_hash"],
        parameter_hash=recipe_ref["sha256"],
        candidate_family=plan["candidate_family"],
        evaluated_periods=plan["evaluated_periods"],
    )
    started_at = timeline["now"] + timedelta(minutes=1)
    finished_at = observation_end + timedelta(seconds=1)
    ledger_ref = _write(tmp_path / "fixed_ledger.json", {"trades": []})
    capture_start = plan["forward_observation_contract"]["observation_start"]
    capture_end = plan["forward_observation_contract"]["observation_end_exclusive"]
    if not capture_window_matches:
        capture_start = (observation_start - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    capture_ref = _write(tmp_path / "forward_capture.json", {
        "artifact_kind": "forward_capture_evidence",
        "observation_start": capture_start,
        "observation_end_exclusive": capture_end,
    })
    if bad_capture_hash:
        capture_ref["sha256"] = "0" * 64
    result_value = {
        "artifact_kind": "trial_result", "trial_id": trial_id,
        "receipt_hash": receipt["receipt_hash"], "status": "OBSERVATION_COMPLETE",
        "started_at": started_at.isoformat().replace("+00:00", "Z"),
        "finished_at": finished_at.isoformat().replace("+00:00", "Z"),
        "ledger_artifact": ledger_ref,
        "forward_capture_evidence_artifact": capture_ref,
    }
    if result_training_field is not None:
        result_value[result_training_field] = None
    result_ref = _write(tmp_path / "fixed_trial_result.json", result_value)
    trial = {
        "trial_id": trial_id, "receipt": receipt, "status": "OBSERVATION_COMPLETE",
        "started_at": result_value["started_at"], "finished_at": result_value["finished_at"],
        "artifact": result_ref,
    }
    timeline["now"] = finished_at + timedelta(minutes=1)
    record_trial_outcome(tmp_path, reg, receipt, result_ref)
    seal = seal_trial_receipts(tmp_path, reg)
    metrics = {
        name: {
            "return_basis": "unlevered_fixed_notional_bps", "trade_count": 0,
            "net_bps": 0.0, "gross_winner_bps": 0.0,
            "gross_loser_bps": 0.0, "max_dd_bps": 0.0,
        }
        for name in ("evaluation", "holdout", "recent_120d")
    }
    report = {
        "schema_version": "research_report_v2",
        "experiment_id": plan["experiment_id"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "registration": {"path": str(reg_path.relative_to(tmp_path)), "sha256": gov.file_hash(reg_path)},
        "trial_execution_seal_hash": seal["seal_hash"],
        "strategy_identity_hash": identity["identity_hash"],
        "candidate_family": plan["candidate_family"],
        "evaluated_periods": plan["evaluated_periods"],
        "started_at": reg["registered_at"],
        "finished_at": timeline["now"].isoformat().replace("+00:00", "Z"),
        "training_pnl_included_in_headline": False,
        "conclusion": "The frozen candidate completed its registered prospective capture.",
        "trials": [trial], "selected_trial_id": trial_id,
        "forward_observation": {
            "status": "STRUCTURAL_CAPTURE_ONLY",
            "observation_start": plan["forward_observation_contract"]["observation_start"],
            "observation_end_exclusive": plan["forward_observation_contract"]["observation_end_exclusive"],
            "forward_capture_evidence_artifact": capture_ref,
            "ledger_artifact": ledger_ref,
        },
        "artifacts": {
            "ledger": ledger_ref,
            "baseline_comparison": _write(tmp_path / "fixed_baseline.json", {"comparison": "not run"}),
            "environment": _write(tmp_path / "fixed_environment.json", {"environment": "test"}),
            "human_report": _write(tmp_path / "fixed_summary.json", {"summary": "observation"}),
        },
        "metrics": metrics,
        "checks": {name: {"status": "NOT_VALIDATED", "reason": "not run"} for name in gov.CHECKS},
    }
    return plan, reg_path, report, capture_ref


def _fixed_pass_evidence(tmp_path, plan, reg_path, report, *, capture_ref=None, result_hash=None):
    trial = report["trials"][0]
    registration = gov.read(reg_path)
    if capture_ref is None:
        result_artifact = gov.read(tmp_path / trial["artifact"]["path"])
        capture_ref = result_artifact["forward_capture_evidence_artifact"]
    evidence = {
        "check_id": "causality", "method": gov.CHECKS["causality"], "status": "PASS",
        "candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
        "registration_hash": registration["registration_hash"],
        "experiment_id": plan["experiment_id"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "selected_trial_id": trial["trial_id"],
        "selected_receipt_hash": trial["receipt"]["receipt_hash"],
        "selected_result_sha256": result_hash or trial["artifact"]["sha256"],
        "forward_capture_evidence_artifact": capture_ref,
        "real_prefix_decisions_checked": 1,
    }
    return _write(tmp_path / "fixed_causality_evidence.json", evidence)


def test_v2_report_binds_all_claims_and_train_only_winner(tmp_path):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("a", 1.0), ("b", 2.0)])

    result = gov.validate_report(report, tmp_path)

    assert result["status"] == "REPORT_CONTRACT_PASS"
    assert result["schema_version"] == "research_report_v2"
    assert result["research_status"] == "RESEARCH_MORE"
    assert len(result["trial_receipt_hashes"]) == 2
    assert result["trial_execution_seal_hash"] == report["trial_execution_seal_hash"]


def test_v2_report_rejects_metadata_only_walk_forward_pass(tmp_path):
    plan = _plan(tmp_path)
    plan["execution"]["walk_forward_min_net_bps"] = 0.0
    plan["walk_forward_schedule"] = _walk_forward_schedule()
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("trial", 2.0)])
    registration = gov.registration(tmp_path, reg_path)
    trial = report["trials"][0]
    identity = {
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "registration_hash": registration["registration_hash"],
        "selected_trial_id": trial["trial_id"],
        "selected_receipt_hash": trial["receipt"]["receipt_hash"],
        "selected_result_sha256": trial["artifact"]["sha256"],
    }
    fold_rows = [
        {"timestamp": "2026-01-04T00:00:00Z", "net_bps": 10.0},
        {"timestamp": "2026-01-04T01:00:00Z", "net_bps": 10.0},
    ]
    fold_ref = _write(tmp_path / "wf_fold.json", {
        **identity, "status": "PASS", "fold_id": "fold_001", "train_rows": 100,
        "trades": 2, "test_rows": fold_rows,
    })
    prediction_rows = [
        {"timestamp": row["timestamp"], "prediction": 1.0} for row in fold_rows
    ]
    prediction_hash = hashlib.sha256(
        "\n".join(
            f"{datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00')).isoformat()}|1"
            for row in prediction_rows
        ).encode()
    ).hexdigest()
    refit_ref = _write(tmp_path / "wf_refit.json", {
        **identity, "status": "PASS", "model_hash": "model-1",
        "train_rows": 100, "test_rows": 2,
        "train_features_hash": "a" * 64, "train_targets_hash": "b" * 64,
        "max_training_outcome": "2026-01-03T22:00:00Z",
        "prediction_count": 2, "prediction_hash": prediction_hash,
        "prediction_rows": prediction_rows,
    })
    evidence = {
        **identity, "check_id": "walk_forward", "method": "purged_rolling_refit",
        "status": "PASS", "timeframe": "1h", "windows": 1, "refit_folds": 1,
        "purge_bars": 2, "embargo_bars": 1, "label_horizon_bars": 2,
        "fold_schedule_sha256": plan["walk_forward_schedule"]["schedule_sha256"],
        "fold_artifacts": [dict(fold_ref, fold_index=0)],
        "refit_artifacts": [dict(refit_ref, refit_index=0)],
        "folds": [{
            "symbol": "SOL", "fold_index": 0, "fold_id": "fold_001",
            "train_start": "2026-01-01T00:00:00Z",
            "train_end": "2026-01-03T00:00:00Z",
            "scheduled_train_start": "2026-01-01T00:00:00Z",
            "scheduled_train_end_exclusive": "2026-01-03T00:00:00Z",
            "test_start": "2026-01-04T00:00:00Z",
            "test_end": "2026-01-05T00:00:00Z",
            "train_rows": 100, "trades": 2,
            "refit": {"status": "PASS", "model_hash": "model-1"},
        }],
    }
    report["checks"]["walk_forward"] = {
        "status": "PASS", "evidence": _write(tmp_path / "wf_evidence.json", evidence),
    }

    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED: registered_raw_input_fold_execution_replay_v1"):
        gov.validate_report(report, tmp_path)


def _stub_selected_walk_forward_recomputation(monkeypatch, context, replay):
    from analysis.strategy_factory import registered_walk_forward_execution as walk_forward
    from analysis.strategy_factory import registered_trial_inputs

    captured = {}

    def capture_inputs(root, refs):
        captured["root"] = Path(root)
        captured["refs"] = refs
        return object()

    def replay_folds(registration, trial_spec, receipt, result_ref, inputs):
        captured["registration"] = registration
        captured["trial_spec"] = trial_spec
        captured["receipt"] = receipt
        captured["result_ref"] = result_ref
        captured["inputs"] = inputs
        return replay

    monkeypatch.setattr(registered_trial_inputs, "verify_registered_inputs", capture_inputs)
    monkeypatch.setattr(walk_forward, "replay_registered_walk_forward_folds", replay_folds)
    monkeypatch.setattr(walk_forward, "validate_registered_walk_forward_replay", lambda *args, **kwargs: None)
    return captured


def test_selected_short_walk_forward_recomputes_and_binds_persisted_trade_summary(
    tmp_path, monkeypatch
):
    context = _selected_walk_forward_context(tmp_path)
    evidence, replay, _manifest = _selected_walk_forward_artifacts(tmp_path, context)
    captured = _stub_selected_walk_forward_recomputation(monkeypatch, context, replay)

    summaries = gov._selected_walk_forward_replay(
        evidence,
        tmp_path,
        context,
        [{"fold_id": "fold_001", "symbol": "SOL", "trades": 1, "net_bps": 5.0}],
    )

    selected = context["v2_selected_context"]
    assert summaries == [{"fold_id": "fold_001", "symbol": "SOL", "trades": 1, "net_bps": 5.0}]
    assert captured["root"] == tmp_path
    assert captured["refs"] == context["plan"]["inputs"]
    assert captured["registration"] == selected["registration"]
    assert captured["trial_spec"] == selected["trial_spec"]
    assert captured["receipt"] == selected["selected_receipt"]
    assert captured["result_ref"] == selected["selected_result_ref"]


@pytest.mark.parametrize("tamper", ["manifest", "source_replay", "fold_artifact", "manifest_bytes"])
def test_selected_short_walk_forward_rejects_persisted_replay_tampering(
    tmp_path, monkeypatch, tamper
):
    context = _selected_walk_forward_context(tmp_path)
    evidence, replay, manifest = _selected_walk_forward_artifacts(tmp_path, context)
    manifest_ref = evidence[gov._SELECTED_WALK_FORWARD_REPLAY_FIELD]

    if tamper == "manifest":
        manifest["candidate_version"] = "tampered-version"
        manifest_ref = _write_selected_walk_forward_artifact(
            tmp_path, tmp_path / manifest_ref["path"], manifest
        )
        evidence[gov._SELECTED_WALK_FORWARD_REPLAY_FIELD] = manifest_ref
    elif tamper == "source_replay":
        source_ref = manifest["source_replay_artifact"]
        altered_source = gov.read(tmp_path / source_ref["path"])
        altered_source["reason"] = "tampered after publication"
        altered_source["replay_sha256"] = gov.digest({
            key: value for key, value in altered_source.items() if key != "replay_sha256"
        })
        source_ref = _write_selected_walk_forward_artifact(
            tmp_path, tmp_path / source_ref["path"], altered_source
        )
        manifest["source_replay_artifact"] = source_ref
        manifest["source_replay_sha256"] = gov.digest(altered_source)
        manifest_ref = _write_selected_walk_forward_artifact(
            tmp_path, tmp_path / manifest_ref["path"], manifest
        )
        evidence[gov._SELECTED_WALK_FORWARD_REPLAY_FIELD] = manifest_ref
    elif tamper == "fold_artifact":
        ledger_ref = manifest["folds"][0]["artifacts"]["trade_ledger"]
        altered_ledger = gov.read(tmp_path / ledger_ref["path"])
        altered_ledger["rows"][0]["net_return_bps"] = 8.0
        altered_ledger["artifact_sha256"] = gov.digest({
            key: value for key, value in altered_ledger.items() if key != "artifact_sha256"
        })
        ledger_ref = _write_selected_walk_forward_artifact(
            tmp_path, tmp_path / ledger_ref["path"], altered_ledger
        )
        manifest["folds"][0]["artifacts"]["trade_ledger"] = ledger_ref
        manifest["folds"][0]["artifact_payload_sha256"]["trade_ledger"] = altered_ledger["artifact_sha256"]
        manifest_ref = _write_selected_walk_forward_artifact(
            tmp_path, tmp_path / manifest_ref["path"], manifest
        )
        evidence[gov._SELECTED_WALK_FORWARD_REPLAY_FIELD] = manifest_ref
    else:
        manifest_path = tmp_path / manifest_ref["path"]
        manifest_path.write_bytes(manifest_path.read_bytes() + b" ")

    _stub_selected_walk_forward_recomputation(monkeypatch, context, replay)
    expected_error = (
        "SHA-256 mismatch"
        if tamper == "manifest_bytes"
        else "differs from recomputation|binding mismatch|hash differs from recomputation"
    )
    with pytest.raises(ValueError, match=expected_error):
        gov._selected_walk_forward_replay(
            evidence,
            tmp_path,
            context,
            [{"fold_id": "fold_001", "symbol": "SOL", "trades": 1, "net_bps": 5.0}],
        )


def test_selected_short_walk_forward_rejects_report_summary_drift(tmp_path, monkeypatch):
    context = _selected_walk_forward_context(tmp_path)
    evidence, replay, _manifest = _selected_walk_forward_artifacts(tmp_path, context)
    _stub_selected_walk_forward_recomputation(monkeypatch, context, replay)

    with pytest.raises(ValueError, match="trade summary differs from recomputed output"):
        gov._selected_walk_forward_replay(
            evidence,
            tmp_path,
            context,
            [{"fold_id": "fold_001", "symbol": "SOL", "trades": 1, "net_bps": 6.0}],
        )


@pytest.mark.parametrize("artifact_present", [False, True])
def test_selected_walk_forward_remains_fail_closed_without_short_capability(
    tmp_path, monkeypatch, artifact_present
):
    context = _selected_walk_forward_context(tmp_path)
    evidence, _replay, _manifest = _selected_walk_forward_artifacts(tmp_path, context)
    if not artifact_present:
        evidence.pop(gov._SELECTED_WALK_FORWARD_REPLAY_FIELD)
    else:
        context["plan"]["candidate_id"] = "LONG_FROZEN_CORE_69K"
        context["v2_selected_context"]["registration"]["plan"] = context["plan"]

    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED: registered_raw_input_fold_execution_replay_v1"):
        gov._selected_walk_forward_replay(
            evidence,
            tmp_path,
            context,
            [{"fold_id": "fold_001", "symbol": "SOL", "trades": 1, "net_bps": 5.0}],
        )


def test_selected_short_independent_signal_rejects_root_supplied_oracle_code(tmp_path):
    source_path = "analysis/strategy_factory/registered_short_signal_reference.py"
    rogue_source = b"raise RuntimeError('artifact-root oracle executed')\n"
    source_file = tmp_path / source_path
    source_file.parent.mkdir(parents=True, exist_ok=True)
    source_file.write_bytes(rogue_source)
    source_ref = {
        "path": source_path,
        "sha256": hashlib.sha256(rogue_source).hexdigest(),
        "role": "code",
    }
    plan = {
        "candidate_id": "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
        "candidate_version": "short_h96_rolling_raw_v1",
        "inputs": [source_ref],
    }
    context = {"plan": plan, "v2_selected_context": {"registration": {}}}

    with pytest.raises(ValueError, match="validator-pinned trusted implementation"):
        gov._validate_selected_short_independent_signal(
            {},
            tmp_path,
            context,
            source_ref,
            "analysis.strategy_factory.registered_short_signal_reference.generate_reference_short_signal_masks",
        )


def test_v2_report_accepts_result_bound_to_registered_trial_configuration(tmp_path):
    plan = _plan_with_trial_specs(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("registered-trial", 2.5)])

    result = gov.validate_report(report, tmp_path)

    assert result["status"] == "REPORT_CONTRACT_PASS"
    assert result["research_status"] == "RESEARCH_MORE"


def _monte_carlo_evidence_ref(tmp_path, plan, reg_path, report, *, status="NOT_VALIDATED"):
    registration = gov.registration(tmp_path, reg_path)
    trial = next(item for item in report["trials"] if item["trial_id"] == report["selected_trial_id"])
    evidence = {
        "check_id": "monte_carlo",
        "method": gov.CHECKS["monte_carlo"],
        "status": status,
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "experiment_id": plan["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "selected_trial_id": trial["trial_id"],
        "selected_receipt_hash": trial["receipt"]["receipt_hash"],
        "selected_result_sha256": trial["artifact"]["sha256"],
    }
    if status == "NOT_VALIDATED":
        evidence["validation_error"] = "Monte Carlo path derivation is incomplete."
    elif status == "FAIL":
        evidence["reason"] = "Registered Monte Carlo economic threshold failed."
    return _write(tmp_path / "monte_carlo_evidence.json", evidence)


def test_monte_carlo_successor_attaches_actual_status_through_cli(tmp_path, monkeypatch, capsys):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("trial", 2.0)])
    report_ref = _write(tmp_path / "source_report.json", report)
    evidence_ref = _monte_carlo_evidence_ref(tmp_path, plan, reg_path, report)
    request_ref = _write(tmp_path / "monte_carlo_successor_request.json", {
        "registration": report["registration"],
        "report": report_ref,
        "evidence": evidence_ref,
    })
    source_bytes = (tmp_path / report_ref["path"]).read_bytes()
    monkeypatch.setattr(gov, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["research_governance", "monte-carlo-successor", str(tmp_path / request_ref["path"])])

    gov.main()

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "MONTE_CARLO_REPORT_SUCCESSOR_VALID"
    assert result["monte_carlo_status"] == "NOT_VALIDATED"
    successor_ref = result["successor_report_artifact"]
    successor = gov.read(tmp_path / successor_ref["path"])
    expected = dict(report)
    expected_checks = dict(report["checks"])
    expected_checks["monte_carlo"] = {
        "status": "NOT_VALIDATED",
        "evidence": evidence_ref,
        "reason": "Monte Carlo path derivation is incomplete.",
    }
    expected["checks"] = expected_checks
    expected["artifacts"] = {**report["artifacts"], "human_report": successor["artifacts"]["human_report"]}
    expected["gate_evidence_update"] = {
        "schema_version": "single_gate_evidence_successor_v1",
        "parent_report": report_ref,
        "check_id": "monte_carlo",
    }
    assert successor == expected
    summary = (tmp_path / successor["artifacts"]["human_report"]["path"]).read_text(encoding="utf-8")
    assert "monte_carlo | NOT_VALIDATED" in summary and evidence_ref["path"] in summary
    assert (tmp_path / report_ref["path"]).read_bytes() == source_bytes
    assert result["report_validation"]["research_status"] == "RESEARCH_MORE"
    assert "monte_carlo" in result["report_validation"]["unresolved"]


def test_monte_carlo_successor_cli_exits_nonzero_when_evidence_is_invalid(
    tmp_path, monkeypatch, capsys
):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("trial", 2.0)])
    report_ref = _write(tmp_path / "source_report.json", report)
    valid_evidence_ref = _monte_carlo_evidence_ref(tmp_path, plan, reg_path, report)
    bad_evidence_ref = {**valid_evidence_ref, "sha256": "0" * 64}
    request_ref = _write(tmp_path / "monte_carlo_successor_request.json", {
        "registration": report["registration"],
        "report": report_ref,
        "evidence": bad_evidence_ref,
    })
    source_bytes = (tmp_path / report_ref["path"]).read_bytes()
    monkeypatch.setattr(gov, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "research_governance", "monte-carlo-successor", str(tmp_path / request_ref["path"])
    ])

    with pytest.raises(SystemExit) as exc:
        gov.main()

    assert exc.value.code == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "NOT_VALIDATED"
    assert result["successor_report_artifact"] is None
    assert (tmp_path / report_ref["path"]).read_bytes() == source_bytes


@pytest.mark.parametrize("forgery", ["status", "hash"])
def test_monte_carlo_successor_rejects_forged_status_or_hash_without_rewriting_source(tmp_path, forgery):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("trial", 2.0)])
    report_ref = _write(tmp_path / "source_report.json", report)
    evidence_ref = _monte_carlo_evidence_ref(tmp_path, plan, reg_path, report)
    if forgery == "status":
        evidence = gov.read(tmp_path / evidence_ref["path"])
        evidence["status"] = "PASS"
        evidence_ref = _write(tmp_path / "forged_monte_carlo_evidence.json", evidence)
    else:
        evidence_ref = {**evidence_ref, "sha256": "0" * 64}
    source_bytes = (tmp_path / report_ref["path"]).read_bytes()

    result = gov.finalize_monte_carlo_report_successor(
        tmp_path, report["registration"], report_ref, evidence_ref
    )

    assert result["status"] == "NOT_VALIDATED"
    assert result["live_eligibility"] == "BLOCKED"
    assert result["successor_report_artifact"] is None
    assert (tmp_path / report_ref["path"]).read_bytes() == source_bytes


def test_v2_report_cannot_be_built_from_result_with_different_trial_configuration(tmp_path):
    plan = _plan_with_trial_specs(tmp_path)
    reg_path = gov.register(plan, tmp_path)

    with pytest.raises(ValueError, match="parameter_hash does not match its durable receipt"):
        _report(
            tmp_path,
            plan,
            reg_path,
            [("registered-trial", 2.5)],
            result_parameter_hash_overrides={"registered-trial": "0" * 64},
        )


def test_v2_trial_result_binds_to_preregistered_trial_configuration(tmp_path):
    plan = _plan_with_trial_specs(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("registered-trial", 1.0)])
    trial = report["trials"][0]
    result_artifact = gov.read(tmp_path / trial["artifact"]["path"])
    expected_hash = plan["trial_specs"][0]["trial_config_hash"]

    assert trial["receipt"]["parameter_hash"] == expected_hash
    assert result_artifact["parameter_hash"] == expected_hash
    assert gov.validate_report(report, tmp_path)["status"] == "REPORT_CONTRACT_PASS"


@pytest.mark.parametrize(
    ("trial_id", "receipt_hash", "result_hash", "match"),
    [
        (
            "unregistered-trial", "registered", "receipt",
            "does not match its registered trial configuration",
        ),
        (
            "registered-trial", "wrong", "receipt",
            "durable receipt does not match its registered trial configuration",
        ),
        (
            "registered-trial", "registered", "wrong",
            "trial result parameter_hash does not match its durable receipt",
        ),
    ],
)
def test_v2_trial_result_rejects_roster_and_configuration_mismatches(
    tmp_path, trial_id, receipt_hash, result_hash, match
):
    plan = _plan_with_trial_specs(tmp_path)
    registered_hash = plan["trial_specs"][0]["trial_config_hash"]
    bad_hash = "c" * 64
    receipt = {
        "trial_id": trial_id,
        "parameter_hash": bad_hash if receipt_hash == "wrong" else registered_hash,
        "receipt_hash": "a" * 64,
    }
    result = {
        "trial_id": trial_id,
        "parameter_hash": bad_hash if result_hash == "wrong" else receipt["parameter_hash"],
        "score_window": "train_only",
        "status": "ERROR",
        "train_score": None,
        "reason": "synthetic execution did not complete",
    }

    with pytest.raises(ValueError, match=match):
        gov._validate_trial_spec_result(tmp_path, result, receipt, plan)


def test_fixed_candidate_observation_report_uses_one_sealed_trial_and_stays_unresolved(tmp_path, monkeypatch):
    calls = _install_forward_capture_stub(monkeypatch)
    plan, reg_path, report, capture_ref = _fixed_candidate_report(tmp_path, monkeypatch)

    result = gov.validate_report(report, tmp_path)

    registration = gov.read(reg_path)
    assert result["status"] == "REPORT_CONTRACT_PASS"
    assert result["schema_version"] == "research_report_v2"
    assert result["research_status"] == "RESEARCH_MORE"
    assert set(gov.CHECKS).issubset(result["unresolved"])
    assert result["trial_receipt_hashes"] == [report["trials"][0]["receipt"]["receipt_hash"]]
    assert result["shadow_observation_allowed"] is False
    assert result["live_eligibility"] == "BLOCKED"
    assert result["observation_status"] == "COMPLETE"
    assert result["training_metrics_status"] == "NOT_APPLICABLE"
    assert len(calls) == 1
    actual_root, actual_capture_ref, actual_registration, actual_ledger_ref = calls[0]
    assert actual_root == tmp_path
    assert actual_capture_ref == capture_ref
    assert actual_registration == registration
    assert actual_ledger_ref == report["artifacts"]["ledger"]


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("identity", "identity drift"),
        ("status", "status must be OBSERVATION_COMPLETE"),
        ("receipt", "receipt"),
        ("extra_trial", "exactly one claimed receipt"),
        ("winner_anchor", "sole accounting trial"),
        ("capture_hash", "SHA-256 mismatch"),
        ("window", "preregistered observation window"),
        ("train_score", "cannot contain train_score"),
        ("train_observations", "cannot contain train_score or train observations"),
        ("result_train_score", "trial result cannot contain train_score"),
        ("result_train_observations", "trial result cannot contain train_score or train observations"),
        ("train_metrics", "must not declare train metrics"),
    ],
)
def test_fixed_candidate_observation_rejects_identity_status_receipt_hash_window_and_training_leaks(
    tmp_path, monkeypatch, case, match
):
    _install_forward_capture_stub(monkeypatch, enforce_window=(case == "window"))
    plan, _reg_path, report, _capture_ref = _fixed_candidate_report(
        tmp_path,
        monkeypatch,
        capture_window_matches=(case != "window"),
        bad_capture_hash=(case == "capture_hash"),
        result_training_field={
            "result_train_score": "train_score",
            "result_train_observations": "train_observations_artifact",
        }.get(case),
    )
    trial = report["trials"][0]
    if case == "identity":
        report["candidate_id"] = "WRONG_CANDIDATE"
    elif case == "status":
        trial["status"] = "PASS"
    elif case == "receipt":
        trial["receipt"]["receipt_hash"] = "0" * 64
    elif case == "extra_trial":
        report["trials"].append(dict(trial))
    elif case == "winner_anchor":
        report["selected_trial_id"] = "different_trial"
    elif case == "train_score":
        trial["train_score"] = None
    elif case == "train_observations":
        trial["train_observations_artifact"] = None
    elif case == "train_metrics":
        report["metrics"]["train_diagnostic"] = {
            "return_basis": "unlevered_fixed_notional_bps", "trade_count": 0,
            "net_bps": 0.0, "gross_winner_bps": 0.0,
            "gross_loser_bps": 0.0, "max_dd_bps": 0.0,
        }

    with pytest.raises(ValueError, match=match):
        gov.validate_report(report, tmp_path)


def test_fixed_candidate_pass_evidence_binds_experiment_trial_and_capture(tmp_path, monkeypatch):
    calls = _install_forward_capture_stub(monkeypatch)
    plan, reg_path, report, capture_ref = _fixed_candidate_report(tmp_path, monkeypatch)
    evidence_ref = _fixed_pass_evidence(tmp_path, plan, reg_path, report)
    report["checks"]["causality"] = {"status": "PASS", "evidence": evidence_ref}
    monkeypatch.setattr(gov, "_validate_pass_evidence", lambda *args, **kwargs: None)

    result = gov.validate_report(report, tmp_path)

    assert result["research_status"] == "RESEARCH_MORE"
    assert "causality" not in result["unresolved"]
    assert "data_coverage" in result["unresolved"]
    assert len(calls) == 1
    assert calls[0][1] == capture_ref


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("experiment_id", "wrong_experiment", "its experiment"),
        ("strategy_identity_hash", "0" * 64, "strategy identity"),
        ("selected_receipt_hash", "0" * 64, "sole trial"),
        ("selected_result_sha256", "0" * 64, "sole trial"),
        ("forward_capture_evidence_artifact", None, "forward capture evidence"),
    ],
)
def test_fixed_candidate_pass_evidence_rejects_unbound_provenance(
    tmp_path, monkeypatch, field, value, match
):
    _install_forward_capture_stub(monkeypatch)
    plan, reg_path, report, _capture_ref = _fixed_candidate_report(tmp_path, monkeypatch)
    evidence_ref = _fixed_pass_evidence(tmp_path, plan, reg_path, report)
    evidence_path = tmp_path / evidence_ref["path"]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if field == "forward_capture_evidence_artifact":
        value = _write(tmp_path / "other_capture.json", {"capture": "other"})
    evidence[field] = value
    evidence_ref = _write(evidence_path, evidence)
    report["checks"]["causality"] = {"status": "PASS", "evidence": evidence_ref}

    with pytest.raises(ValueError, match=match):
        gov.validate_report(report, tmp_path)


def test_report_reconciliation_receives_preverified_ledger_bytes(tmp_path, monkeypatch):
    from analysis.strategy_factory import ledger_reconciliation

    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("a", 1.0)])
    selected = report["trials"][0]
    registration = gov.registration(tmp_path, reg_path)
    ledger_ref = report["artifacts"]["ledger"]
    evidence_ref = _write(
        tmp_path / "ledger_arithmetic.json",
        {
            "check_id": "ledger_arithmetic",
            "method": gov.CHECKS["ledger_arithmetic"],
            "status": "PASS",
            "candidate_id": plan["candidate_id"],
            "candidate_version": plan["candidate_version"],
            "registration_hash": registration["registration_hash"],
            "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
            "selected_trial_id": selected["trial_id"],
            "selected_receipt_hash": selected["receipt"]["receipt_hash"],
            "selected_result_sha256": selected["artifact"]["sha256"],
            "rows": 0,
            "ledger": ledger_ref,
            "ledger_path": ledger_ref["path"],
            "max_abs_price_error_bps": 0.0,
            "max_abs_cost_error_bps": 0.0,
        },
    )
    report["checks"]["ledger_arithmetic"] = {"status": "PASS", "evidence": evidence_ref}
    report["ledger_dimensions"] = {"scenario_id": "base", "engine": "canonical"}
    monkeypatch.setattr(gov, "_validate_pass_evidence", lambda *args, **kwargs: None)
    original_reconcile = ledger_reconciliation.reconcile_ledger
    observed = {}

    def poison_path_after_governance_read(path, plan_value, metrics, dimensions, *, verified_bytes=None):
        observed["bytes"] = verified_bytes
        path.write_bytes(b"path content changed after governance verification")
        return original_reconcile(
            path,
            plan_value,
            metrics,
            dimensions,
            verified_bytes=verified_bytes,
        )

    monkeypatch.setattr(ledger_reconciliation, "reconcile_ledger", poison_path_after_governance_read)

    result = gov.validate_report(report, tmp_path)

    assert observed["bytes"] == b'{"trades": []}'
    assert result["ledger_reconciliation"]["status"] == "PASS"


def test_v2_report_cannot_rebind_a_result_after_execution_seal(tmp_path):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("a", 1.0)])
    trial = report["trials"][0]
    alternate = gov.read(tmp_path / trial["artifact"]["path"])
    alternate["reason"] = "rewritten after sealed execution"
    trial = dict(trial)
    trial["artifact"] = _write(tmp_path / "alternate_result.json", alternate)
    report["trials"] = [trial]

    with pytest.raises(ValueError, match="does not match its sealed terminal outcome"):
        gov.validate_report(report, tmp_path)


def test_read_verified_json_parses_bytes_captured_before_path_mutation(tmp_path, monkeypatch):
    target = tmp_path / "evidence.json"
    original_bytes = b'{"artifact_kind":"evidence"}'
    mutated_bytes = b'{"artifact_kind":"tampered-after-hash"}'
    target.write_bytes(original_bytes)
    ref = {"path": target.name, "sha256": hashlib.sha256(original_bytes).hexdigest()}
    original_reader = gov._read_verified_bytes
    changed = False

    def mutate_after_hash_verified(root, reference, label):
        nonlocal changed
        path, raw = original_reader(root, reference, label)
        if reference.get("path") == ref["path"] and not changed:
            assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
            target.write_bytes(mutated_bytes)
            changed = True
        return path, raw

    monkeypatch.setattr(gov, "_read_verified_bytes", mutate_after_hash_verified)

    payload = gov._read_verified_json(tmp_path, ref)

    assert changed
    assert target.read_bytes() == mutated_bytes
    assert payload == {"artifact_kind": "evidence"}


def test_v2_report_validation_fails_closed_if_result_changes_after_verified_read(tmp_path, monkeypatch):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("a", 1.0)])
    result_ref = report["trials"][0]["artifact"]
    result_path = tmp_path / result_ref["path"]
    original_reader = gov._read_verified_bytes
    mutation = {}

    def mutate_result_after_hash_verified(root, reference, label):
        path, raw = original_reader(root, reference, label)
        if label == "verified research artifact" and reference.get("path") == result_ref["path"] and not mutation:
            assert hashlib.sha256(raw).hexdigest() == result_ref["sha256"]
            result = json.loads(raw.decode("utf-8"))
            result["reason"] = "tampered after verified bytes were captured"
            result_path.write_text(json.dumps(result), encoding="utf-8")
            mutation["changed"] = True
        return path, raw

    monkeypatch.setattr(gov, "_read_verified_bytes", mutate_result_after_hash_verified)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        gov.validate_report(report, tmp_path)
    assert mutation["changed"]
    assert json.loads(result_path.read_text(encoding="utf-8"))["reason"] == "tampered after verified bytes were captured"


def test_report_artifact_reader_rejects_ancestor_swap(tmp_path, monkeypatch):
    from analysis.strategy_factory import trial_receipts

    payload = b'{"artifact_kind":"trial_result"}'
    evidence = tmp_path / "evidence"
    outside = tmp_path / "outside"
    evidence.mkdir()
    outside.mkdir()
    (evidence / "result.json").write_bytes(payload)
    (outside / "result.json").write_bytes(payload)
    reference = {
        "path": "evidence/result.json",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    safe_reader = trial_receipts._root_verified_bytes
    swapped = False

    def swap_parent_before_verified_read(root_path, ref, *, label):
        nonlocal swapped
        if label == "verified research artifact" and ref.get("path") == reference["path"] and not swapped:
            root_path = Path(root_path)
            (root_path / "evidence").rename(root_path / "evidence-original")
            swapped = True
            try:
                (root_path / "evidence").symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                pytest.skip(f"directory symlinks unavailable for report-reader race test: {exc}")
        return safe_reader(root_path, ref, label=label)

    monkeypatch.setattr(trial_receipts, "_root_verified_bytes", swap_parent_before_verified_read)
    with pytest.raises(ValueError, match="safely|unsafe|changed|escapes"):
        gov._read_verified_json(tmp_path, reference)
    assert swapped


def test_v2_report_rejects_hidden_trial_wrong_winner_and_v1_bypass(tmp_path):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("a", 1.0), ("b", 2.0)])
    hidden = dict(report, trials=report["trials"][:1])
    with pytest.raises(ValueError, match="hides"):
        gov.validate_report(hidden, tmp_path)
    wrong = dict(report, selected_trial_id="a")
    with pytest.raises(ValueError, match="deterministic train-only winner"):
        gov.validate_report(wrong, tmp_path)
    bypass = dict(report, schema_version="research_report_v1")
    with pytest.raises(ValueError, match="requires research_report_v2"):
        gov.validate_report(bypass, tmp_path)


def test_v2_jointly_edited_scores_do_not_override_train_observations(tmp_path):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(
        tmp_path, plan, reg_path, [("a", 1.0), ("b", 2.0)],
        score_overrides={"a": 100.0},
    )

    with pytest.raises(ValueError, match="train score disagrees"):
        gov.validate_report(report, tmp_path)


def test_v2_completed_fail_cannot_hide_from_ranking_by_omitting_score(tmp_path):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(
        tmp_path, plan, reg_path, [("a", 1.0), ("b", 2.0)],
        statuses={"b": "FAIL"},
        score_overrides={"b": None},
    )
    # If the missing score were silently dropped, this lower-scoring trial wins.
    report["selected_trial_id"] = "a"

    with pytest.raises(ValueError, match="completed v2 PASS/FAIL trial requires a train-only selection score"):
        gov.validate_report(report, tmp_path)


@pytest.mark.parametrize("status", ["ERROR", "RESEARCH_MORE", "CAPABILITY_REQUIRED"])
def test_v2_interrupted_trial_requires_no_score_or_observations_and_a_reason(tmp_path, status):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(
        tmp_path, plan, reg_path, [("interrupted", 1.0)],
        statuses={"interrupted": status},
    )

    assert gov.validate_report(report, tmp_path)["research_status"] == "RESEARCH_MORE"


def _registered_long_terminal_context(tmp_path):
    from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
    from analysis.strategy_factory.three_reference_strategy_backtrader import IDS

    plan = _plan(tmp_path)
    plan["candidate_id"] = IDS[0]
    plan["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    identity = dict(plan["strategy_identity"])
    identity["candidate_id"] = IDS[0]
    identity["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    identity.pop("identity_hash")
    identity["identity_hash"] = gov.digest(identity)
    plan["strategy_identity"] = identity

    trial_id = "registered-long-terminal"
    parameters = {"threshold": 0.5}
    seed = 17
    parameter_hash = gov.digest({"parameters": parameters, "seed": seed})
    plan["selection"]["max_trials"] = 1
    plan["trial_specs"] = [{
        "trial_id": trial_id,
        "parameters": parameters,
        "seed": seed,
        "trial_config_hash": parameter_hash,
    }]
    receipt = {
        "trial_id": trial_id,
        "parameter_hash": parameter_hash,
        "receipt_hash": "c" * 64,
    }
    observations = _write(tmp_path / "long_train_observations.json", {
        "artifact_kind": "train_observations",
        "trial_id": trial_id,
        "receipt_hash": receipt["receipt_hash"],
        "strategy_identity_hash": identity["identity_hash"],
        "score_formula": "sum_net_bps",
        "window_start": plan["scope"]["start"],
        "window_end": plan["split"]["train_end"],
        "rows": [{
            "event_id": "train-event",
            "signal_available_at": "2026-01-01T01:00:00Z",
            "outcome_available_at": "2026-01-02T01:00:00Z",
            "gross_return_bps": 1.0,
            "fee_bps": 0.0,
            "slippage_bps": 0.0,
            "funding_pnl_bps": 0.0,
            "net_bps": 1.0,
        }],
    })
    return plan, receipt, observations


def test_registered_long_v2_plan_requires_a_valid_trial_specs_roster(tmp_path):
    from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
    from analysis.strategy_factory.three_reference_strategy_backtrader import IDS

    plan = _plan(tmp_path)
    plan["candidate_id"] = IDS[0]
    plan["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    identity = dict(plan["strategy_identity"])
    identity["candidate_id"] = IDS[0]
    identity["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    identity.pop("identity_hash")
    identity["identity_hash"] = gov.digest(identity)
    plan["strategy_identity"] = identity

    with pytest.raises(ValueError, match="requires a valid non-empty preregistered trial_specs roster"):
        gov.validate_plan(plan, tmp_path)
    with pytest.raises(ValueError, match="requires a valid non-empty preregistered trial_specs roster"):
        gov.register(plan, tmp_path)

    # The same rosterless v2 plan remains supported for other identities.
    other_plan = _plan(tmp_path)
    gov.validate_plan(other_plan, tmp_path)


def test_registered_long_v2_plan_rejects_an_empty_trial_specs_roster(tmp_path):
    from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
    from analysis.strategy_factory.three_reference_strategy_backtrader import IDS

    plan = _plan(tmp_path)
    plan["candidate_id"] = IDS[0]
    plan["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    identity = dict(plan["strategy_identity"])
    identity["candidate_id"] = IDS[0]
    identity["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    identity.pop("identity_hash")
    identity["identity_hash"] = gov.digest(identity)
    plan["strategy_identity"] = identity
    plan["selection"]["max_trials"] = 1
    plan["trial_specs"] = []

    with pytest.raises(ValueError, match="trial_specs must contain exactly selection.max_trials rows"):
        gov.validate_plan(plan, tmp_path)


@pytest.mark.parametrize("status", ["PASS", "FAIL"])
def test_registered_long_rejects_scored_terminal_status_without_execution_artifacts(
    tmp_path, status
):
    plan, receipt, observations = _registered_long_terminal_context(tmp_path)
    result = {
        "trial_id": receipt["trial_id"],
        "parameter_hash": receipt["parameter_hash"],
        "score_window": "train_only",
        "status": status,
        "train_score": 1.0,
        "train_observations_artifact": observations,
    }

    # Native identity chooses the engine-bound observation schema. A forged
    # generic score cannot bypass that binding even at the inner validator.
    with pytest.raises(ValueError, match="train observations require execution artifacts"):
        gov._validate_trial_spec_result(tmp_path, result, receipt, plan)
    # The public boundary also rejects native PASS/FAIL regardless of score.
    with pytest.raises(ValueError, match="cannot have PASS/FAIL status"):
        gov.validate_registered_trial_result(tmp_path, result, receipt, plan)


def test_registered_long_research_more_still_requires_execution_artifacts(tmp_path):
    plan, receipt, _observations = _registered_long_terminal_context(tmp_path)
    result = {
        "trial_id": receipt["trial_id"],
        "parameter_hash": receipt["parameter_hash"],
        "score_window": "train_only",
        "status": "RESEARCH_MORE",
        "train_score": None,
        "reason": "raw diagnostic execution requires review",
    }

    with pytest.raises(ValueError, match="missing its execution evidence artifacts"):
        gov.validate_registered_trial_result(tmp_path, result, receipt, plan)


@pytest.mark.parametrize("status", ["ERROR", "CAPABILITY_REQUIRED"])
def test_registered_long_incomplete_execution_can_terminalize_without_artifacts(
    tmp_path, status
):
    plan, receipt, _observations = _registered_long_terminal_context(tmp_path)
    result = {
        "trial_id": receipt["trial_id"],
        "parameter_hash": receipt["parameter_hash"],
        "score_window": "train_only",
        "status": status,
        "train_score": None,
        "reason": "execution could not be completed",
    }

    gov._validate_trial_spec_result(tmp_path, result, receipt, plan)
    assert gov.validate_registered_trial_result(tmp_path, result, receipt, plan) is None


@pytest.mark.parametrize("status", ["ERROR", "CAPABILITY_REQUIRED"])
def test_registered_long_incomplete_execution_rejects_execution_artifacts(
    tmp_path, status
):
    plan, receipt, _observations = _registered_long_terminal_context(tmp_path)
    result = {
        "trial_id": receipt["trial_id"],
        "parameter_hash": receipt["parameter_hash"],
        "score_window": "train_only",
        "status": status,
        "train_score": None,
        "reason": "execution could not be completed",
        "execution_artifacts": {},
    }

    with pytest.raises(ValueError, match="cannot have execution artifacts"):
        gov.validate_registered_trial_result(tmp_path, result, receipt, plan)


def test_registered_long_status_policy_remains_scoped_to_candidate_and_version(tmp_path):
    from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
    from analysis.strategy_factory.three_reference_strategy_backtrader import IDS

    for candidate_id, candidate_version, status in (
        (IDS[1], LONG_REGISTERED_EXECUTION_VERSION, "PASS"),
        (IDS[0], "previous-version", "ERROR"),
    ):
        assert gov.validate_registered_trial_result(
            tmp_path,
            {"status": status},
            {},
            {"candidate_id": candidate_id, "candidate_version": candidate_version},
        ) is None


def test_v2_selection_cannot_use_evaluation_outcomes(tmp_path):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(
        tmp_path, plan, reg_path, [("a", 1.0)],
        observation_updates={
            "a": {"rows": [{
                "event_id": "a-event",
                "signal_available_at": "2026-01-05T00:00:00Z",
                "outcome_available_at": "2026-01-05T01:00:00Z",
                "gross_return_bps": 1.0, "fee_bps": 0.0,
                "slippage_bps": 0.0, "funding_pnl_bps": 0.0,
                "net_bps": 1.0,
            }]},
        },
    )

    with pytest.raises(ValueError, match="evaluation/holdout"):
        gov.validate_report(report, tmp_path)


def test_v2_headline_ledger_and_pass_evidence_require_selected_trial(tmp_path):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    report = _report(tmp_path, plan, reg_path, [("a", 1.0), ("b", 2.0)])
    wrong_ledger = _write(tmp_path / "losing_ledger.json", {"trades": []})
    wrong = dict(report, artifacts={**report["artifacts"], "ledger": wrong_ledger})
    with pytest.raises(ValueError, match="headline ledger"):
        gov.validate_report(wrong, tmp_path)

    evidence_ref = _write(tmp_path / "wrong_trial_evidence.json", {
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "selected_trial_id": "a",
        "selected_receipt_hash": report["trials"][0]["receipt"]["receipt_hash"],
        "selected_result_sha256": report["trials"][0]["artifact"]["sha256"],
    })
    wrong_checks = dict(report["checks"])
    wrong_checks["minimum_closed_trades"] = {"status": "PASS", "evidence": evidence_ref}
    with pytest.raises(ValueError, match="selected trial"):
        gov.validate_report(dict(report, checks=wrong_checks), tmp_path)


def test_central_cli_claims_and_seals_v2_trials_before_validation(tmp_path, monkeypatch, capsys):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    request = {
        "registration": {"path": str(reg_path.relative_to(tmp_path)), "sha256": gov.file_hash(reg_path)},
        "trial_id": "cli-trial",
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "parameter_hash": plan["selection"]["parameter_hash"],
        "candidate_family": plan["candidate_family"],
        "evaluated_periods": plan["evaluated_periods"],
    }
    request_path = tmp_path / "claim_request.json"
    _write(request_path, request)
    monkeypatch.setattr(gov, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["research_governance", "claim", str(request_path)])
    gov.main()
    assert json.loads(capsys.readouterr().out)["trial_id"] == "cli-trial"

    monkeypatch.setattr(sys, "argv", ["research_governance", "seal", str(request_path)])
    with pytest.raises(SystemExit):
        gov.main()
    blocked = json.loads(capsys.readouterr().out)
    assert "without terminal outcomes" in blocked["error"]

    receipt = list_trial_receipts(tmp_path, gov.read(reg_path))[0]
    result_ref = _write(tmp_path / "cli_result.json", {
        "artifact_kind": "trial_result",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "status": "ERROR",
        "started_at": receipt["claimed_at"],
        "finished_at": None,
        "train_score": None,
        "reason": "synthetic interrupted execution",
        "score_window": "train_only",
    })
    record_trial_outcome(tmp_path, gov.read(reg_path), receipt, result_ref)
    gov.main()
    sealed = json.loads(capsys.readouterr().out)
    assert len(sealed["receipts"]) == 1
    assert sealed["receipts"][0]["trial_id"] == "cli-trial"
    assert sealed["terminal"] is True


def test_all_scientific_passes_do_not_override_missing_canonical_trace():
    run = ResearchRun(
        run_id="test", candidate_id="C", candidate_version="v2",
        blueprint_hash="a" * 64, code_revision=None, data_snapshot_id="data",
        context_snapshot_id=None, execution_profile_id="test_profile",
        parameter_hash="b" * 64, artifacts=(), scope="full", scenario="base",
        engine="canonical", generated_at="2026-01-01T00:00:00Z", as_of=None,
        governance_gates={"protocol_v2": {"status": "PASS"},
                          "canonical_decision_trace": {"status": "NOT_VALIDATED", "reason": "missing"}},
    )
    apparent_passes = {name: {"status": "PASS"} for name in gov.CHECKS}

    snapshot = build_validation_snapshot(
        run, {}, apparent_passes, contract_ok=True, safety_ok=True,
    )

    assert snapshot.shadow_observation_allowed is False
    assert snapshot.gates["canonical_decision_trace"]["status"] == "NOT_VALIDATED"

    # The returned snapshot must not share mutable nested gate values with
    # the registered run or caller input.
    snapshot.gates["canonical_decision_trace"]["status"] = "PASS"
    apparent_passes["causality"]["status"] = "FAIL"
    assert snapshot.gates["causality"]["status"] == "PASS"
    assert run.governance_gates["canonical_decision_trace"]["status"] == "NOT_VALIDATED"
    rebuilt = build_validation_snapshot(
        run, {}, {name: {"status": "PASS"} for name in gov.CHECKS},
        contract_ok=True, safety_ok=True,
    )
    assert rebuilt.shadow_observation_allowed is False
    assert rebuilt.gates["canonical_decision_trace"]["status"] == "NOT_VALIDATED"
