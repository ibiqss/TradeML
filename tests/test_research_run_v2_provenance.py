from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash, sha256_file
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.research_orchestrator import (
    build_research_run,
    build_shadow_bundle,
    build_validation_snapshot,
    write_run_outputs,
)
from analysis.strategy_factory.trial_receipts import STORE_PARTS
from live_trading.core.shadow_bundle import ShadowBundleError, load_shadow_bundle
from tests.test_research_governance_v2 import _plan, _report


def _write_json(path: Path, value: dict) -> dict[str, str]:
    path.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return {"path": path.name, "sha256": gov.file_hash(path)}


def _parameters() -> dict:
    return {
        "entry_policy": {"signal_source": "test", "entry_rule": "next_open", "timeframe": "1h"},
        "exit_policy": {
            "type": "fixed_plus_protection", "max_horizon_bars": 2,
            "stop_policy": "atr", "target_policy": "none", "stop_atr_mult": 2.0,
            "target_rr": 0.0, "time_stop_bars": 2,
            "same_bar_priority": "stop_before_target",
        },
        "risk_policy": {
            "sizing_mode": "fixed_notional", "leverage": 1,
            "max_loss_pct": 5, "max_symbol_exposure": 1,
            "max_sleeve_exposure": 1,
        },
        "portfolio_policy": {
            "max_positions_per_symbol": 1, "reentry_cooldown_bars": 1,
            "conflict_policy": "one_position_per_symbol",
        },
        "data_policy": {"required_context": ["ohlcv"], "stale_policy": "block", "gap_policy": "block"},
        "execution_policy": {
            "fee_bps_per_side": 5, "slippage_bps_per_side": 5,
            "scenario": "base", "live_execution_enabled": False,
        },
    }


def _fixture(root: Path):
    profile = ExecutionProfile(profile_id="test_profile", timeframe="1h", horizon_bars=2)
    parameters = _parameters()
    plan = _plan(root)
    profile_hash = canonical_hash(profile.to_dict())
    parameter_hash = canonical_hash(parameters)
    plan["execution"]["profile_hash"] = profile_hash
    plan["strategy_identity"]["execution_profile_hash"] = profile_hash
    plan["strategy_identity"]["parameter_hash"] = parameter_hash
    plan["selection"]["parameter_hash"] = parameter_hash
    identity = plan["strategy_identity"]
    identity["identity_hash"] = gov.digest(
        {key: value for key, value in identity.items() if key != "identity_hash"}
    )
    registration_path = gov.register(plan, root)
    ledger_path = root / "candidate_trades.csv"
    ledger_path.write_text(
        "trade_id,signal_time,entry_time,exit_time,outcome_available_at,net_bps\n",
        encoding="utf-8",
    )
    ledger_ref = {"path": ledger_path.name, "sha256": gov.file_hash(ledger_path)}
    report = _report(root, plan, registration_path, [("trial-a", 1.0)], ledger_ref=ledger_ref)

    protocol_path = root / "research_report_v2.json"
    _write_json(protocol_path, report)
    blueprint_path = root / plan["blueprint"]["path"]
    run, manifest = build_research_run(
        root=root,
        candidate_id=plan["candidate_id"],
        candidate_version=plan["candidate_version"],
        blueprint_path=blueprint_path,
        report_paths=[],
        ledger_paths=[ledger_path],
        data_snapshot_id="registered-data-snapshot",
        context_snapshot_id="registered-context-snapshot",
        execution_profile=profile,
        parameters=parameters,
        scope="holdout",
        protocol_report_path=protocol_path,
        strict_blueprint=True,
    )
    return plan, profile, parameters, registration_path, report, protocol_path, ledger_path, run, manifest


def test_v2_run_freezes_receipt_store_and_cannot_upgrade_report_gates(tmp_path):
    (
        plan, profile, parameters, registration_path, report, protocol_path,
        ledger_path, run, manifest,
    ) = _fixture(tmp_path)

    artifacts_by_kind = {item.kind: item for item in run.artifacts}
    receipt_root = tmp_path.joinpath(*STORE_PARTS, plan["experiment_id"])
    assert artifacts_by_kind["trial_receipt_manifest"].sha256 == sha256_file(receipt_root / "receipts.json")
    assert artifacts_by_kind["trial_execution_outcomes"].sha256 == sha256_file(receipt_root / "outcomes.json")
    assert artifacts_by_kind["trial_receipt_seal"].sha256 == sha256_file(receipt_root / "seal.json")
    with pytest.raises(TypeError, match="immutable JSON mapping"):
        run.governance_gates["data_coverage"]["status"] = "PASS"
    assert run.to_dict()["governance_gates"]["data_coverage"]["status"] == report["checks"]["data_coverage"]["status"]

    attempted_upgrade = {name: {"status": "PASS"} for name in gov.CHECKS}
    snapshot = build_validation_snapshot(
        run,
        {},
        attempted_upgrade,
        contract_ok=True,
        safety_ok=False,
    )
    for name in gov.CHECKS:
        assert snapshot.gates[name] == report["checks"][name]
    assert snapshot.gates["canonical_decision_trace"]["status"] == "NOT_VALIDATED"
    assert snapshot.gates["protocol_v2"]["status"] == "PASS"
    assert snapshot.shadow_observation_allowed is False

    bundle = build_shadow_bundle(
        run,
        snapshot,
        execution_profile=profile,
        symbols=["SOL"],
        sleeve="test",
        side="LONG",
        timeframe="1h",
        strategy_parameters=parameters,
    )
    assert bundle.status == "SHADOW_PAUSED"
    outputs = write_run_outputs(
        tmp_path,
        run,
        manifest,
        snapshot,
        bundle,
        update_latest_pointer=False,
    )
    frozen = gov.read(Path(outputs["manifest"]))["immutable_artifacts"]
    frozen_by_kind = {item["kind"]: item for item in frozen}
    for kind in ("trial_receipt_manifest", "trial_execution_outcomes", "trial_receipt_seal"):
        item = frozen_by_kind[kind]
        frozen_path = tmp_path / item["path"]
        assert frozen_path.is_file()
        assert sha256_file(frozen_path) == item["sha256"]

    # Publishing is idempotent only for a byte-identical retry. A conflicting
    # retry must not replace any already-published evidence.
    output_paths = [Path(outputs[key]) for key in ("manifest", "validation", "bundle")]
    original_bytes = {path: path.read_bytes() for path in output_paths}
    with pytest.raises(ValueError, match="conflicts with retry"):
        write_run_outputs(
            tmp_path,
            run,
            {**manifest, "unexpected_mutation": True},
            snapshot,
            bundle,
            update_latest_pointer=False,
        )
    assert {path: path.read_bytes() for path in output_paths} == original_bytes
    write_run_outputs(
        tmp_path,
        run,
        manifest,
        snapshot,
        bundle,
        update_latest_pointer=False,
    )

    snapshot_path = Path(outputs["validation"])
    bundle_path = Path(outputs["bundle"])
    snapshot_payload = gov.read(snapshot_path)
    snapshot_payload["gates"] = {
        key: {"status": "PASS"}
        for key in (*gov.CHECKS, "protocol_v2", "canonical_decision_trace", "contract_pass", "safety_pass")
    }
    snapshot_payload["shadow_observation_allowed"] = True
    snapshot_payload["validation_status"] = "PASS"
    snapshot_payload["pipeline_status"] = "RESEARCH_PRODUCED"
    snapshot_payload["snapshot_hash"] = canonical_hash(
        {key: value for key, value in snapshot_payload.items() if key != "snapshot_hash"}
    )
    snapshot_path.write_text(json.dumps(snapshot_payload), encoding="utf-8")
    bundle_payload = gov.read(bundle_path)
    bundle_payload["status"] = "SHADOW_OBSERVATION_ALLOWED"
    bundle_payload["validation_status"] = "PASS"
    bundle_payload["validation_snapshot_hash"] = canonical_hash(snapshot_payload)
    bundle_payload["bundle_hash"] = canonical_hash(
        {key: value for key, value in bundle_payload.items() if key != "bundle_hash"}
    )
    bundle_path.write_text(json.dumps(bundle_payload), encoding="utf-8")
    with pytest.raises(ShadowBundleError, match="differs from immutable run gate"):
        load_shadow_bundle(
            bundle_path,
            require_unfrozen=False,
            verify_manifest=True,
            root=tmp_path,
        )


def test_public_bundle_and_writer_apis_reject_forged_v2_pass_gates(tmp_path):
    from analysis.strategy_factory.research_governance import CHECKS

    _, profile, parameters, _, _, _, _, run, manifest = _fixture(tmp_path)
    forged_gates = {
        **{key: {"status": "PASS"} for key in CHECKS},
        "protocol_v2": {"status": "PASS"},
        "canonical_decision_trace": {"status": "PASS"},
    }
    forged_run = replace(run, governance_gates=forged_gates)
    forged_validation = build_validation_snapshot(
        forged_run, {}, forged_gates, contract_ok=True, safety_ok=True,
    )
    assert forged_validation.shadow_observation_allowed is True

    bundle_args = dict(
        root=tmp_path,
        execution_profile=profile,
        symbols=["SOL"],
        sleeve="test",
        side="LONG",
        timeframe="1h",
        strategy_parameters=parameters,
    )
    with pytest.raises(ValueError, match="research run gates differ from recomputed"):
        build_shadow_bundle(forged_run, forged_validation, **bundle_args)

    paused_validation = build_validation_snapshot(
        run, {}, {}, contract_ok=True, safety_ok=False,
    )
    paused_bundle = build_shadow_bundle(
        run,
        paused_validation,
        execution_profile=profile,
        symbols=["SOL"],
        sleeve="test",
        side="LONG",
        timeframe="1h",
        strategy_parameters=parameters,
    )
    forged_bundle = replace(
        paused_bundle,
        status="SHADOW_OBSERVATION_ALLOWED",
        validation_status="PASS",
        validation_snapshot_hash=canonical_hash(forged_validation.to_dict()),
        artifact_manifest_hash=canonical_hash({
            "run": forged_run.to_dict(),
            "artifacts": [item.to_dict() for item in forged_run.artifacts],
        }),
    )
    with pytest.raises(ValueError, match="research run gates differ from recomputed"):
        write_run_outputs(
            tmp_path,
            forged_run,
            manifest,
            forged_validation,
            forged_bundle,
            update_latest_pointer=False,
        )
    assert not (tmp_path / "analysis" / "runs" / run.run_id).exists()


def test_v2_run_rejects_tampered_sealed_receipt_store(tmp_path):
    (
        plan, profile, parameters, _, _, protocol_path,
        ledger_path, _, _,
    ) = _fixture(tmp_path)
    receipt_root = tmp_path.joinpath(*STORE_PARTS, plan["experiment_id"])
    seal_path = receipt_root / "seal.json"
    seal = gov.read(seal_path)
    seal["seal_hash"] = "0" * 64
    seal_path.write_text(json.dumps(seal), encoding="utf-8")

    with pytest.raises(ValueError, match="seal hash mismatch"):
        build_research_run(
            root=tmp_path,
            candidate_id=plan["candidate_id"],
            candidate_version=plan["candidate_version"],
            blueprint_path=tmp_path / plan["blueprint"]["path"],
            report_paths=[],
            ledger_paths=[ledger_path],
            data_snapshot_id="registered-data-snapshot",
            context_snapshot_id="registered-context-snapshot",
            execution_profile=profile,
            parameters=parameters,
            scope="holdout",
            protocol_report_path=protocol_path,
            strict_blueprint=True,
        )


@pytest.mark.parametrize("path_mode", ["absolute_external", "traversal", "symlink"])
def test_runtime_rejects_immutable_artifact_path_escape(tmp_path, path_mode):
    from tests.shadow_bundle_fixture import make_bundle

    path, _ = make_bundle(tmp_path / "bundle", f"PATH_ESCAPE_{path_mode}")
    manifest_path = path.parent / "artifact_manifest.json"
    manifest = gov.read(manifest_path)
    original = Path(manifest["immutable_artifacts"][0]["path"])
    outside = tmp_path.parent / f"{tmp_path.name}-external.json"
    outside.write_bytes(original.read_bytes())
    if path_mode == "absolute_external":
        replacement = str(outside)
    elif path_mode == "traversal":
        replacement = "../../" + outside.name
    else:
        alias = path.parent / "artifacts" / "external_alias.json"
        alias.symlink_to(outside)
        replacement = str(alias)
    manifest["immutable_artifacts"][0]["path"] = replacement
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="escapes its run"):
        load_shadow_bundle(
            path,
            require_unfrozen=False,
            verify_manifest=True,
            root=path.parent,
        )


@pytest.mark.parametrize("sibling_name", ["artifact_manifest.json", "validation_snapshot.json"])
def test_runtime_rejects_symlinked_manifest_siblings(tmp_path, sibling_name):
    from tests.shadow_bundle_fixture import make_bundle

    path, _ = make_bundle(tmp_path / "bundle", f"SIBLING_SYMLINK_{sibling_name}")
    sibling = path.parent / sibling_name
    outside = tmp_path.parent / f"{tmp_path.name}-{sibling_name}"
    outside.write_bytes(sibling.read_bytes())
    sibling.unlink()
    sibling.symlink_to(outside)

    with pytest.raises(ShadowBundleError, match="symlink/junction"):
        load_shadow_bundle(
            path,
            require_unfrozen=False,
            verify_manifest=True,
            root=path.parent,
        )


@pytest.mark.parametrize(
    "link_kind",
    ["artifact_directory", "artifact_file", "manifest_temp"],
)
def test_run_output_rejects_symlinked_destination_and_atomic_sidecar(tmp_path, link_kind):
    (
        plan, profile, parameters, _, _, _, _, run, manifest,
    ) = _fixture(tmp_path)
    snapshot = build_validation_snapshot(
        run,
        {},
        {},
        contract_ok=True,
        safety_ok=False,
    )
    bundle = build_shadow_bundle(
        run,
        snapshot,
        execution_profile=profile,
        symbols=["SOL"],
        sleeve="test",
        side="LONG",
        timeframe="1h",
        strategy_parameters=parameters,
    )
    run_dir = tmp_path / "analysis" / "runs" / run.run_id
    immutable_dir = run_dir / "artifacts"
    run_dir.mkdir(parents=True)
    outside = tmp_path.parent / f"{tmp_path.name}-external"
    outside.mkdir()
    if link_kind == "artifact_directory":
        link = immutable_dir
        link_target = outside
        link.symlink_to(link_target, target_is_directory=True)
    elif link_kind == "artifact_file":
        immutable_dir.mkdir()
        link = immutable_dir / Path(run.artifacts[0].path).name
        link_target = outside / link.name
        link_target.write_text("preserve", encoding="utf-8")
        link.symlink_to(link_target)
    else:
        link = run_dir / "artifact_manifest.json.tmp"
        link_target = outside / link.name
        link_target.write_text("preserve", encoding="utf-8")
        link.symlink_to(link_target)
    assert link.is_symlink()

    with pytest.raises(ValueError, match="symlink/junction"):
        write_run_outputs(
            tmp_path,
            run,
            manifest,
            snapshot,
            bundle,
            update_latest_pointer=False,
        )
    if link_target.is_file():
        assert link_target.read_text(encoding="utf-8") == "preserve"
