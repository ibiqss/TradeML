from __future__ import annotations

import json
import hashlib

import pytest

from analysis.strategy_factory.strategy_gate_audit import build_report
from tools.validation_environment import build_report as build_environment_report


def _write_json_ref(gate_audit, root, path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": gate_audit._sha256(path),
    }


def _write_registration(gate_audit, root, candidate_id, *, candidate_version="v1", experiment_id="gate_binding", complete=False, compact_scope=False):
    from analysis.pipeline_contracts import canonical_hash

    scope_start = "2023-12-31T00:00:00Z" if compact_scope else "2024-01-01T00:00:00Z"
    scope_end = "2024-01-01T01:00:00Z" if compact_scope else "2025-01-01T00:00:00Z"
    evaluation_start = "2024-01-01T00:00:00Z" if compact_scope else "2024-06-02T00:00:00Z"
    holdout_start = "2024-01-01T00:00:00Z" if compact_scope else "2024-10-01T00:00:00Z"
    if not complete:
        plan = {
            "experiment_id": experiment_id,
            "candidate_id": candidate_id,
            "candidate_version": candidate_version,
        }
    else:
        blueprint = root / "independent_blueprint.json"
        baseline = root / "independent_baseline.json"
        data = root / "independent_data.json"
        code = root / "independent_code.py"
        execution = root / "independent_execution.json"
        catalog = root / "independent_catalog.json"
        blueprint.write_text(json.dumps({
            key: "test" for key in (
                "market_mechanism", "setup", "trigger", "confirmation",
                "invalidation", "exit_model", "risk_model", "validation_gates",
            )
        }), encoding="utf-8")
        baseline.write_text("{}", encoding="utf-8")
        data.write_text("{}", encoding="utf-8")
        code.write_text("def generate_signal(frame):\n    return False\n", encoding="utf-8")
        execution.write_text("{}", encoding="utf-8")
        catalog.write_text("{}", encoding="utf-8")

        def ref(path, **extra):
            return {"path": path.relative_to(root).as_posix(), "sha256": gate_audit._sha256(path), **extra}

        plan = {
            "schema_version": "research_plan_v1",
            "experiment_id": experiment_id,
            "candidate_id": candidate_id,
            "candidate_version": candidate_version,
            "question": "test",
            "hypothesis": "test",
            "falsification": "test",
            "change_scope": ["validation"],
            "baseline": ref(baseline),
            "blueprint": ref(blueprint),
            "inputs": [
                ref(data, role="data"),
                ref(code, role="code"),
                ref(execution, role="execution"),
                ref(catalog, role="catalog"),
            ],
            "scope": {
                "start": scope_start, "end": scope_end,
                "symbols": ["BTC"], "regimes": ["TRANSITION"], "timeframe": "1h",
            },
            "split": {
                "train_end": "2024-01-01T00:00:00Z" if compact_scope else "2024-06-01T00:00:00Z", "evaluation_start": evaluation_start,
                "holdout_start": holdout_start, "purge_bars": 100,
                "embargo_bars": 1, "holdout_previously_seen": True,
            },
            "execution": {
                "profile_id": "test_profile", "profile_hash": "a" * 64,
                "max_label_horizon_bars": 2, "entry_latency_bars": 0,
                "fee_model": "test", "slippage_model": "test", "funding_model": "test",
                "return_basis": "unlevered_fixed_notional_bps",
            },
            "selection": {
                "objective": "test", "threshold_source": "train_only", "max_trials": 1,
                "parameter_hash": "b" * 64,
            },
            "seed": 1,
        }
    registration = {
        "schema_version": "research_registration_v1",
        "registered_at": "2026-01-01T00:00:00+00:00",
        "plan_hash": canonical_hash(plan),
        "plan": plan,
    }
    registration["registration_hash"] = canonical_hash(registration)
    path = root / "analysis" / "research_protocol" / "registrations" / experiment_id / "registration.json"
    ref = _write_json_ref(gate_audit, root, path, registration)
    return registration["registration_hash"], ref


def _write_independent_replay_fixture(
    gate_audit,
    root,
    candidate_id,
    *,
    implementation_updates=None,
    comparison_updates=None,
    evidence_updates=None,
    signal_updates=None,
    omit_artifact=None,
):
    from analysis.strategy_factory.research_governance import CHECKS

    candidate_version = "v1"
    registration_hash, registration_ref = _write_registration(
        gate_audit,
        root,
        candidate_id,
        candidate_version=candidate_version,
        experiment_id="independent_binding",
        complete=True,
        compact_scope=True,
    )
    replay_artifact = root / "raw_replay_report.json"
    replay_artifact.write_text(json.dumps({"candidate_id": candidate_id, "signals": []}), encoding="utf-8")
    source_artifact = root / "external_signal_adapter.py"
    source_artifact.write_text("def generate_signal(frame):\n    return False\n", encoding="utf-8")
    source_events = root / "source_events.json"
    source_events.write_text(json.dumps({"events": [{
        "symbol": "BTC", "signal_time": "2024-01-01T00:00:00Z",
        "entry_time": "2024-01-01T01:00:00Z", "outcome_available_at": "2024-01-01T02:00:00Z",
        "net_return_bps": 0.0,
    }]}), encoding="utf-8")
    generated_artifact = root / "generated_events.json"
    generated_artifact.write_text(json.dumps({"events": [{
        "symbol": "BTC", "signal_time": "2024-01-01T00:00:00Z",
        "entry_time": "2024-01-01T01:00:00Z", "outcome_available_at": "2024-01-01T02:00:00Z",
        "net_return_bps": 0.0,
    }]}), encoding="utf-8")

    identity = {
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "registration_hash": registration_hash,
    }
    implementation = {
        **identity,
        "implementation": "external.signal.adapter.v1",
        "source_read_guard": "PASS",
        "generated_event_count": 1,
        "implementation_source": {
            "path": source_artifact.relative_to(root).as_posix(),
            "sha256": gate_audit._sha256(source_artifact),
        },
    }
    implementation.update(implementation_updates or {})
    implementation_ref = _write_json_ref(root=root, gate_audit=gate_audit, path=root / "implementation.json", payload=implementation)
    comparison = {
        **identity,
        "status": "PASS",
        "expected_count": 1,
        "actual_count": 1,
        "mismatch_count": 0,
        "expected_net_bps": 0.0,
        "actual_net_bps": 0.0,
        "source_artifact": {
            "path": source_events.relative_to(root).as_posix(),
            "sha256": gate_audit._sha256(source_events),
        },
        "generated_artifact": {
            "path": generated_artifact.relative_to(root).as_posix(),
            "sha256": gate_audit._sha256(generated_artifact),
        },
    }
    comparison.update(comparison_updates or {})
    comparison_ref = _write_json_ref(root=root, gate_audit=gate_audit, path=root / "comparison.json", payload=comparison)
    decisions = [{"time": "2024-01-01T00:00:00Z", "signal": True}]
    snapshot_lines = "2024-01-01T00:00:00+00:00|1"
    snapshot = {
        "symbol": "BTC",
        "rows": 1,
        "scope_start": "2024-01-01T00:00:00Z",
        "scope_end": "2024-01-01T01:00:00Z",
        "sha256": hashlib.sha256(snapshot_lines.encode()).hexdigest(),
        "true_count": 1,
        "decisions": decisions,
    }
    evidence = {
        **identity,
        "check_id": "independent_signal",
        "method": CHECKS["independent_signal"],
        "status": "PASS",
        "implementation": implementation["implementation"],
        "source_read_guard": "PASS",
        "generated_event_count": 1,
        "parity_comparison": "PASS",
        "mask_scope": {
            "start": "2024-01-01T00:00:00Z",
            "end": "2024-01-01T01:00:00Z",
            "symbols": ["BTC"],
            "timeframe": "1h",
        },
        "implementation_artifact": implementation_ref,
        "comparison_artifact": comparison_ref,
        "signal_mask_comparison": {
            "status": "PASS",
            "mismatch_count": 0,
            "mask_scope": {
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-01T01:00:00Z",
                "symbols": ["BTC"],
                "timeframe": "1h",
            },
            "by_symbol": {"BTC": {"expected": snapshot, "actual": snapshot}},
        },
    }
    evidence.update(evidence_updates or {})
    if omit_artifact:
        evidence.pop(omit_artifact, None)
    evidence_ref = _write_json_ref(root=root, gate_audit=gate_audit, path=root / "independent_signal_evidence.json", payload=evidence)

    manifest = {
        "status": "PASS",
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "registration": registration_ref,
        "registration_hash": registration_hash,
        "evidence_kind": "separate_signal_implementation",
        "independent_signal_implementation": True,
        "evidence": evidence_ref,
        "artifact_path": replay_artifact.relative_to(root).as_posix(),
        "artifact_sha256": gate_audit._sha256(replay_artifact),
    }
    manifest.update(signal_updates or {})
    manifest_path = root / gate_audit.RAW_REPLAY_ARTIFACTS[candidate_id]
    _write_json_ref(root=root, gate_audit=gate_audit, path=manifest_path, payload=manifest)
    return {
        "manifest_path": manifest_path,
        "evidence_path": root / "independent_signal_evidence.json",
        "implementation_path": root / "implementation.json",
        "comparison_path": root / "comparison.json",
        "registration_hash": registration_hash,
        "registration_ref": registration_ref,
        "candidate_version": candidate_version,
    }


def test_strategy_gate_audit_recomputes_all_active_sources() -> None:
    report = build_report()
    assert report["summary"]["candidate_count"] == 5
    # The legacy core ledger has no exit prices, so price-based gross return
    # remains explicitly not recomputable.  Its reported winner/loser/PF
    # fields are nevertheless reconciled against the same net-return series.
    assert report["summary"]["arithmetic_recompute"] == "FAIL"
    # Historical report values are audited, but the legacy core's temporal
    # slices/IID resampling are explicitly diagnostic rather than scientific
    # WF/Monte Carlo evidence.  Missing timing/portfolio gates must remain
    # visible instead of being silently treated as PASS.
    assert report["summary"]["reported_research_gates"] == "MIXED_OR_MISSING"
    assert report["summary"]["full_strategy_gate"] == "BLOCKED"
    core = next(item for item in report["candidates"] if item["strategy_id"] == "LONG_FROZEN_CORE_69K")
    assert core["metric_recompute"]["status"] == "FAIL"
    assert core["metric_recompute"]["comparisons"]["gross_winner_bps"]["pass"] is True
    assert core["metric_recompute"]["comparisons"]["gross_loser_bps"]["pass"] is True
    assert core["metric_recompute"]["comparisons"]["profit_factor"]["pass"] is True
    assert core["metric_recompute"]["comparisons"]["gross_price_return_bps"]["status"] == "NOT_RECOMPUTABLE"
    assert core["research_gates"]["status"] == "RESEARCH_MORE"
    assert core["research_gates"]["checks"]["walk_forward"]["status"] == "NOT_VALIDATED"
    assert core["research_gates"]["checks"]["monte_carlo"]["status"] == "NOT_VALIDATED"
    assert core["research_gates"]["checks"]["timing_controls"]["status"] == "NOT_VALIDATED"
    assert core["research_gates"]["checks"]["portfolio_risk"]["status"] == "NOT_VALIDATED"
    assert core["research_gates"]["checks"]["stress_positive"]["status"] == "NOT_VALIDATED"
    assert core["external_signal_replay"]["status"] == "BLOCKED_NOT_INDEPENDENT"
    assert "independent_signal_implementation=true" in core["external_signal_replay"]["reason"]
    non_core = [item for item in report["candidates"] if item["strategy_id"] != "LONG_FROZEN_CORE_69K"]
    assert all(
        item["external_signal_replay"]["status"]
        in {"PASS", "BLOCKED_DEPENDENCY", "BLOCKED_NOT_RUN", "BLOCKED_INVALID_ARTIFACT", "BLOCKED_NOT_INDEPENDENT"}
        for item in non_core
    )


@pytest.mark.parametrize(
    ("independent_signal_implementation", "evidence_kind"),
    [
        (False, "same_implementation_reproducibility"),
        (None, "same_implementation_reproducibility"),
        (True, "same_implementation_reproducibility"),
    ],
)
def test_hash_valid_same_implementation_manifest_cannot_pass(
    monkeypatch,
    tmp_path,
    independent_signal_implementation,
    evidence_kind,
) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    candidate_id = "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER"
    artifact = tmp_path / "raw_replay_report.json"
    artifact.write_text(json.dumps({"candidate_id": candidate_id, "signals": []}), encoding="utf-8")
    manifest_path = tmp_path / gate_audit.RAW_REPLAY_ARTIFACTS[candidate_id]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "candidate_id": candidate_id,
                "evidence_kind": evidence_kind,
                "independent_signal_implementation": independent_signal_implementation,
                "artifact_path": artifact.relative_to(tmp_path).as_posix(),
                "artifact_sha256": gate_audit._sha256(artifact),
            }
        ),
        encoding="utf-8",
    )

    result = gate_audit._source_validation(
        candidate_id,
        {},
        {"packages": {"scikit_learn": {"import_ok": True}}},
    )

    assert result["status"] == "BLOCKED_NOT_INDEPENDENT"
    assert result["status"] != "PASS"
    assert "same_implementation_reproducibility" in result["reason"]


def test_core_replay_manifest_cannot_hash_artifact_outside_project(monkeypatch, tmp_path) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    outside = tmp_path.parent / "outside_core_replay.json"
    outside.write_text(json.dumps({"signals": [1]}), encoding="utf-8")
    manifest_path = tmp_path / "analysis/reports/long_69k_raw_strategy_manifest_20260904.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({
            "identity": {"strategy_id": "long_69k_parent_core_v1"},
            "independent_source_validation": {
                "signal_replay": {
                    "status": "PASS",
                    "evidence_kind": "separate_signal_implementation",
                    "independent_signal_implementation": True,
                    "artifact_path": str(outside),
                    "artifact_sha256": gate_audit._sha256(outside),
                }
            },
        }),
        encoding="utf-8",
    )

    result = gate_audit._source_validation("LONG_FROZEN_CORE_69K", {}, {})

    assert result["status"] == "BLOCKED_INVALID_ARTIFACT"
    assert result["replay_artifact_path"] is None


def test_manifest_requires_registered_identity_on_signal_event_rows(monkeypatch, tmp_path) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    candidate_id = "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER"
    _write_independent_replay_fixture(gate_audit, tmp_path, candidate_id)

    result = gate_audit._source_validation(
        candidate_id,
        {},
        {"packages": {"scikit_learn": {"import_ok": True}}},
    )

    assert result["status"] == "BLOCKED_NOT_INDEPENDENT"
    assert result["independent_signal_implementation"] is True
    assert "not bound to registered candidate_id" in result["reason"]


@pytest.mark.parametrize(
    ("implementation_updates", "signal_updates"),
    [
        ({"evidence_kind": "same_implementation_reproducibility"}, None),
        (None, {"evidence": None}),
    ],
)
def test_relabelled_same_implementation_requires_validated_provenance(
    monkeypatch,
    tmp_path,
    implementation_updates,
    signal_updates,
) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    candidate_id = "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER"
    _write_independent_replay_fixture(
        gate_audit,
        tmp_path,
        candidate_id,
        implementation_updates=implementation_updates,
        signal_updates=signal_updates,
    )

    result = gate_audit._source_validation(
        candidate_id,
        {},
        {"packages": {"scikit_learn": {"import_ok": True}}},
    )

    assert result["status"] == "BLOCKED_NOT_INDEPENDENT"
    assert result["status"] != "PASS"
    assert "provenance" in result["reason"]


@pytest.mark.parametrize("omit_artifact", ["implementation_artifact", "comparison_artifact"])
def test_independent_signal_requires_implementation_and_comparison_artifacts(monkeypatch, tmp_path, omit_artifact) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    candidate_id = "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER"
    _write_independent_replay_fixture(
        gate_audit,
        tmp_path,
        candidate_id,
        omit_artifact=omit_artifact,
    )

    result = gate_audit._source_validation(
        candidate_id,
        {},
        {"packages": {"scikit_learn": {"import_ok": True}}},
    )

    assert result["status"] == "BLOCKED_NOT_INDEPENDENT"
    assert "provenance" in result["reason"]


@pytest.mark.parametrize(
    "evidence_updates",
    [
        {"candidate_id": "OTHER_CANDIDATE"},
        {"registration_hash": "b" * 64},
    ],
)
def test_independent_signal_rejects_mismatched_candidate_or_registration(monkeypatch, tmp_path, evidence_updates) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    candidate_id = "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER"
    _write_independent_replay_fixture(
        gate_audit,
        tmp_path,
        candidate_id,
        evidence_updates=evidence_updates,
    )

    result = gate_audit._source_validation(
        candidate_id,
        {},
        {"packages": {"scikit_learn": {"import_ok": True}}},
    )

    assert result["status"] == "BLOCKED_NOT_INDEPENDENT"
    assert "provenance" in result["reason"]


@pytest.mark.parametrize("evidence_mode", ["missing", "zero"])
def test_full_pf_pass_requires_registered_measurement_and_artifact(monkeypatch, tmp_path, evidence_mode) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit
    from analysis.strategy_factory.research_governance import CHECKS

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    candidate_id = "CANDIDATE"
    registration_hash, registration_ref = _write_registration(
        gate_audit,
        tmp_path,
        candidate_id,
        experiment_id="full_pf_binding",
    )
    gate = {
        "status": "PASS",
        "method": CHECKS["full_pf"],
        "value": 0.0,
    }
    if evidence_mode == "zero":
        source_artifact = _write_json_ref(
            gate_audit,
            tmp_path,
            tmp_path / "full_pf_source.json",
            {"artifact_kind": "trade_ledger", "rows": 1},
        )
        artifact = _write_json_ref(
            gate_audit,
            tmp_path,
            tmp_path / "full_pf_rows.json",
            {
                "candidate_id": candidate_id,
                "candidate_version": "v1",
                "registration_hash": registration_hash,
                "rows": [{"net_bps": 0.0}],
            },
        )
        evidence = {
            "check_id": "full_pf",
            "method": CHECKS["full_pf"],
            "status": "PASS",
            "candidate_id": candidate_id,
            "candidate_version": "v1",
            "registration_hash": registration_hash,
            "profit_factor": 0.0,
            "threshold": 0.0,
            "performance_artifact": artifact,
            "source_artifact": source_artifact,
        }
        evidence_path = tmp_path / "full_pf_evidence.json"
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        gate["evidence"] = {
            "path": evidence_path.name,
            "sha256": gate_audit._sha256(evidence_path),
        }
    result = gate_audit._research_gates(
        {
            "candidate_version": "v1",
            "registration_hash": registration_hash,
            "experiment_id": "full_pf_binding",
            "registration": registration_ref,
            "gates": {"full_pf": gate},
        },
        candidate_id=candidate_id,
    )

    assert result["status"] == "RESEARCH_MORE"
    assert result["checks"]["full_pf"]["status"] == "REPORTED_ONLY"
    assert result["checks"]["full_pf"]["reason"]


def test_frozen_core_same_implementation_manifest_cannot_pass(monkeypatch, tmp_path) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    artifact = tmp_path / "core_replay_report.json"
    artifact.write_text(json.dumps({"candidate_id": "LONG_FROZEN_CORE_69K", "signals": []}), encoding="utf-8")
    manifest_path = tmp_path / "analysis/reports/long_69k_raw_strategy_manifest_20260904.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "identity": {"strategy_id": "long_69k_parent_core_v1"},
                "independent_source_validation": {
                    "signal_replay": {
                        "status": "PASS",
                        "evidence_kind": "same_implementation_reproducibility",
                        "independent_signal_implementation": False,
                        "artifact_path": artifact.relative_to(tmp_path).as_posix(),
                        "artifact_sha256": gate_audit._sha256(artifact),
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    result = gate_audit._source_validation("LONG_FROZEN_CORE_69K", {}, {})

    assert result["status"] == "BLOCKED_NOT_INDEPENDENT"
    assert result["status"] != "PASS"
    assert "same_implementation_reproducibility" in result["reason"]


def test_missing_external_engines_never_become_a_gate_pass(monkeypatch) -> None:
    """The fail-closed branch must hold even when validation engines are installed.

    The local developer environment may have VectorBT/Backtrader available, so
    asserting ``BLOCKED`` against the real environment would make this test
    depend on optional packages.  Replace only the environment gate and keep
    the candidate/raw-replay evidence real.
    """
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    original = build_environment_report()
    blocked = dict(original)
    blocked["external_engine_gate"] = "BLOCKED_DEPENDENCY"
    blocked["missing_external_engines"] = ["vectorbt", "backtrader"]
    monkeypatch.setattr(gate_audit, "build_environment_report", lambda: blocked)
    report = gate_audit.build_report()
    assert report["summary"]["external_validation"] == "BLOCKED"
    assert report["summary"]["full_strategy_gate"] == "BLOCKED"
    assert report["summary"]["live"] == "BLOCKED"
    assert all(item["risk_sized_replay"]["status"] == "NOT_REGISTERED" for item in report["candidates"])


def test_same_source_boolean_cannot_claim_independent_lineage(monkeypatch) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(
        gate_audit,
        "_ohlc_hash",
        lambda _path: {"status": "PASS", "ohlc_hash": "a" * 64},
    )
    result = gate_audit._data_lineage(
        {
            "lineage": {
                "input_by_symbol": {"BTC": {"ohlc_hash": "a" * 64}},
                "independent_data_lineage": True,
            }
        },
        symbols=["BTC"],
        cache={},
    )

    assert result["independent_data_lineage"] is False
    assert result["status"] == "PROVISIONAL"


def test_same_source_snapshot_wrapper_cannot_claim_independent_lineage(monkeypatch, tmp_path) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    monkeypatch.setattr(
        gate_audit,
        "_ohlc_hash",
        lambda _path: {"status": "PASS", "ohlc_hash": "a" * 64},
    )
    scope = {"symbols": ["BTC"], "timeframe": "1h", "start": "2026-01-01", "end": "2026-01-02"}
    result = gate_audit._data_lineage(
        {
            "lineage": {
                "scope": scope,
                "input_by_symbol": {"BTC": {"ohlc_hash": "a" * 64}},
                "independent_data_lineage": True,
                "independent_snapshot": {
                    "path": "data/historical/BTCUSDT_1h.parquet",
                    "sha256": "a" * 64,
                    "snapshot_id": "wrapped-local-source",
                    "scope": scope,
                },
            }
        },
        symbols=["BTC"],
        cache={},
    )

    assert result["independent_data_lineage"] is False
    assert result["status"] == "PROVISIONAL"


def test_independent_lineage_requires_valid_scope_and_data_artifact(monkeypatch, tmp_path) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    monkeypatch.setattr(
        gate_audit,
        "_ohlc_hash",
        lambda _path: {"status": "PASS", "ohlc_hash": "a" * 64},
    )
    external = tmp_path / "external_snapshot.parquet"
    external.write_bytes(b"external snapshot")
    valid_scope = {"symbols": ["BTC"], "timeframe": "1h", "start": "2026-01-01", "end": "2026-01-02"}

    def check(scope, snapshot_scope, snapshot_path=external):
        return gate_audit._data_lineage(
            {
                "lineage": {
                    "scope": scope,
                    "input_by_symbol": {"BTC": {"ohlc_hash": "a" * 64}},
                    "independent_data_lineage": True,
                    "independent_snapshot": {
                        "path": str(snapshot_path.relative_to(tmp_path)).replace("\\", "/"),
                        "sha256": gate_audit._sha256(snapshot_path),
                        "snapshot_id": "external-001",
                        "kind": "data_snapshot",
                        "source": "external_provider",
                        "scope": snapshot_scope,
                    },
                }
            },
            symbols=["BTC"],
            cache={},
        )

    assert check({}, {})["independent_data_lineage"] is False
    wrong_symbols = {**valid_scope, "symbols": ["ETH"]}
    assert check(wrong_symbols, wrong_symbols)["independent_data_lineage"] is False
    non_data = tmp_path / "research_governance.py"
    non_data.write_text("not a data snapshot", encoding="utf-8")
    assert check(valid_scope, valid_scope, non_data)["independent_data_lineage"] is False


def test_independent_lineage_pass_requires_actual_symbol_covered_ohlc(monkeypatch, tmp_path) -> None:
    import pandas as pd
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    monkeypatch.setattr(
        gate_audit,
        "_ohlc_hash",
        lambda _path: {"status": "PASS", "ohlc_hash": "a" * 64},
    )
    scope = {"symbols": ["BTC", "ETH"], "timeframe": "1h", "start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z"}
    data = tmp_path / "external_snapshot.parquet"
    pd.DataFrame(
        [
            {"symbol": symbol, "timestamp": stamp, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}
            for symbol in ("BTC", "ETH")
            for stamp in pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
        ]
    ).to_parquet(data, index=False)
    result = gate_audit._data_lineage(
        {
            "lineage": {
                "scope": scope,
                "input_by_symbol": {symbol: {"ohlc_hash": "a" * 64} for symbol in ("BTC", "ETH")},
                "independent_data_lineage": True,
                "independent_snapshot": {
                    "path": "external_snapshot.parquet",
                    "sha256": gate_audit._sha256(data),
                    "snapshot_id": "external-001",
                    "kind": "data_snapshot",
                    "source": "external_provider",
                    "scope": scope,
                },
            }
        },
        symbols=["BTC", "ETH"],
        cache={},
    )

    assert result["independent_data_lineage"] is True
    assert result["status"] == "PASS"


def test_independent_lineage_rejects_endpoint_only_snapshot_and_invalid_ohlc(monkeypatch, tmp_path) -> None:
    import pandas as pd
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    monkeypatch.setattr(
        gate_audit,
        "_ohlc_hash",
        lambda _path: {"status": "PASS", "ohlc_hash": "a" * 64},
    )
    scope = {"symbols": ["BTC"], "timeframe": "1h", "start": "2026-01-01T00:00:00Z", "end": "2026-01-01T03:00:00Z"}
    data = tmp_path / "external_snapshot.parquet"
    # Endpoints are present, but the middle bar is missing.
    pd.DataFrame([
        {"symbol": "BTC", "timestamp": "2026-01-01T00:00:00Z", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5},
        {"symbol": "BTC", "timestamp": "2026-01-01T03:00:00Z", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5},
    ]).to_parquet(data, index=False)

    def lineage():
        return gate_audit._data_lineage({
            "lineage": {
                "scope": scope,
                "input_by_symbol": {"BTC": {"ohlc_hash": "a" * 64}},
                "independent_data_lineage": True,
                "independent_snapshot": {
                    "path": "external_snapshot.parquet",
                    "sha256": gate_audit._sha256(data),
                    "snapshot_id": "external-001",
                    "kind": "data_snapshot",
                    "source": "external_provider",
                    "scope": scope,
                },
            }
        }, symbols=["BTC"], cache={})

    assert lineage()["independent_data_lineage"] is False

    valid_rows = [
        {"symbol": "BTC", "timestamp": stamp, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}
        for stamp in pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    ]
    valid_rows[1]["high"] = 99.0
    pd.DataFrame(valid_rows).to_parquet(data, index=False)
    assert lineage()["independent_data_lineage"] is False


def test_legacy_core_descriptive_thresholds_are_not_reported_as_gate_pass() -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    result = gate_audit._core_research_gates()

    for key in ("minimum_closed_trades", "full_pf", "recent_positive", "holdout_positive"):
        assert result["checks"][key]["status"] == "REPORTED_ONLY"


def test_saved_gate_pass_requires_registered_method() -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    result = gate_audit._research_gates(
        {
            "gates": {
                "walk_forward": {"status": "PASS", "method": "legacy"},
                "monte_carlo": {"status": "PASS", "method": "legacy"},
                "timing_controls": {"status": "PASS", "method": "legacy"},
                "portfolio_risk": {"status": "PASS", "method": "legacy"},
            }
        }
    )

    assert result["status"] == "RESEARCH_MORE"
    assert result["checks"]["walk_forward"]["status"] == "REPORTED_ONLY"


def test_saved_gate_pass_requires_evidence_reference_even_with_exact_method() -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit
    from analysis.strategy_factory.research_governance import CHECKS

    result = gate_audit._research_gates(
        {
            "gates": {
                "walk_forward": {"status": "PASS", "method": CHECKS["walk_forward"]},
                "monte_carlo": {"status": "PASS", "method": CHECKS["monte_carlo"]},
                "timing_controls": {"status": "PASS", "method": CHECKS["timing_controls"]},
                "portfolio_risk": {"status": "PASS", "method": CHECKS["portfolio_risk"]},
            }
        }
    )

    assert result["status"] == "RESEARCH_MORE"
    assert result["checks"]["walk_forward"]["status"] == "REPORTED_ONLY"


def test_saved_gate_pass_requires_candidate_version_and_registration_binding(monkeypatch, tmp_path) -> None:
    import json
    import analysis.strategy_factory.strategy_gate_audit as gate_audit
    from analysis.strategy_factory.research_governance import CHECKS

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    registration_hash, registration_ref = _write_registration(
        gate_audit,
        tmp_path,
        "CANDIDATE",
        experiment_id="gate_binding",
        complete=True,
    )
    fold_result_ref = _write_json_ref(
        gate_audit,
        tmp_path,
        tmp_path / "walk_forward_fold.json",
        {
            "status": "PASS",
            "candidate_id": "CANDIDATE",
            "candidate_version": "v1",
            "registration_hash": registration_hash,
            "train_rows": 10,
            "trades": 2,
            "rows": [
                {"timestamp": "2025-06-02T00:00:00Z", "net_bps": 1.0},
                {"timestamp": "2025-06-03T00:00:00Z", "net_bps": -0.5},
            ],
            "net_bps": 0.5,
        },
    )
    refit_ref = _write_json_ref(
        gate_audit,
        tmp_path,
        tmp_path / "walk_forward_refit.json",
        {
            "status": "PASS",
            "candidate_id": "CANDIDATE",
            "candidate_version": "v1",
            "registration_hash": registration_hash,
            "model_hash": "gate-binding-model-1",
            "train_rows": 10,
            "test_rows": 2,
            "train_features_hash": "a" * 64,
            "train_targets_hash": "b" * 64,
            "max_training_outcome": "2025-06-01T00:00:00Z",
            "prediction_count": 2,
            "prediction_hash": hashlib.sha256(
                "2025-06-02T00:00:00+00:00|1\n2025-06-03T00:00:00+00:00|-0.5".encode()
            ).hexdigest(),
            "prediction_rows": [
                {"timestamp": "2025-06-02T00:00:00Z", "prediction": 1.0},
                {"timestamp": "2025-06-03T00:00:00Z", "prediction": -0.5},
            ],
        },
    )
    evidence_path = tmp_path / "walk_forward.json"
    evidence_path.write_text(
        json.dumps({
            "check_id": "walk_forward",
            "method": CHECKS["walk_forward"],
            "status": "PASS",
            "candidate_id": "CANDIDATE",
            "candidate_version": "v1",
            "registration_hash": registration_hash,
            "folds": [{
                "symbol": "BTC",
                "fold_index": 0,
                "train_start": "2025-01-01T00:00:00Z",
                "train_end": "2025-06-01T00:00:00Z",
                "test_start": "2025-06-02T00:00:00Z",
                "test_end": "2025-07-01T00:00:00Z",
                "train_rows": 10,
                "trades": 2,
                "result_artifact": fold_result_ref,
                "refit": {"status": "PASS", "model_hash": "gate-binding-model-1", "artifact": refit_ref},
            }],
            "purge_bars": 10,
            "embargo_bars": 1,
            "label_horizon_bars": 2,
        }),
        encoding="utf-8",
    )
    result = gate_audit._research_gates(
        {
            "candidate_version": "v1",
            "registration_hash": registration_hash,
            "experiment_id": "gate_binding",
            "registration": registration_ref,
            "gates": {
                "walk_forward": {
                    "status": "PASS",
                    "method": CHECKS["walk_forward"],
                    "evidence": {"path": evidence_path.name, "sha256": gate_audit._sha256(evidence_path)},
                }
            },
        },
        candidate_id="CANDIDATE",
    )
    assert result["checks"]["walk_forward"]["status"] == "REPORTED_ONLY"

    evidence_path.write_text(evidence_path.read_text(encoding="utf-8").replace('"v1"', '"v0"'), encoding="utf-8")
    result = gate_audit._research_gates(
        {
            "candidate_version": "v1",
            "registration_hash": registration_hash,
            "experiment_id": "gate_binding",
            "registration": registration_ref,
            "gates": {
                "walk_forward": {
                    "status": "PASS",
                    "method": CHECKS["walk_forward"],
                    "evidence": {"path": evidence_path.name, "sha256": gate_audit._sha256(evidence_path)},
                }
            },
        },
        candidate_id="CANDIDATE",
    )
    assert result["checks"]["walk_forward"]["status"] == "REPORTED_ONLY"

    result = gate_audit._research_gates(
        {
            "candidate_version": "v1",
            "registration_hash": registration_hash,
            "experiment_id": "gate_binding",
            "registration": {"path": "missing_registration.json", "sha256": "b" * 64},
            "gates": {
                "walk_forward": {
                    "status": "PASS",
                    "method": CHECKS["walk_forward"],
                    "evidence": {"path": evidence_path.name, "sha256": gate_audit._sha256(evidence_path)},
                }
            },
        },
        candidate_id="CANDIDATE",
    )
    assert result["checks"]["walk_forward"]["status"] == "REPORTED_ONLY"


def test_registration_experiment_id_traversal_cannot_be_canonical(monkeypatch, tmp_path) -> None:
    import analysis.strategy_factory.strategy_gate_audit as gate_audit

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    assert gate_audit._registered_identity(
        {"experiment_id": "../outside"},
        candidate_id="CANDIDATE",
        candidate_version="v1",
        registration_ref={"path": "registration.json", "sha256": "a" * 64},
    ) is None


def test_saved_gate_pass_rejects_unrelated_hashed_file(monkeypatch, tmp_path) -> None:
    import json
    import analysis.strategy_factory.strategy_gate_audit as gate_audit
    from analysis.strategy_factory.research_governance import CHECKS

    monkeypatch.setattr(gate_audit, "ROOT", tmp_path)
    unrelated = tmp_path / "config" / "pipeline_freeze.json"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text(json.dumps({"status": "FROZEN"}), encoding="utf-8")

    result = gate_audit._research_gates(
        {
            "gates": {
                "walk_forward": {
                    "status": "PASS",
                    "method": CHECKS["walk_forward"],
                    "evidence": {
                        "path": "config/pipeline_freeze.json",
                        "sha256": gate_audit._sha256(unrelated),
                    },
                }
            }
        }
    )

    assert result["checks"]["walk_forward"]["status"] == "REPORTED_ONLY"


def test_validation_environment_is_read_only_and_explicit() -> None:
    report = build_environment_report()
    assert report["read_only"] is True
    assert set(report["required_external_engines"]) == {"vectorbt", "backtrader"}
    assert report["external_engine_gate"] in {"PASS", "BLOCKED_DEPENDENCY"}
    assert report["research_model_gate"] in {"PASS", "BLOCKED_DEPENDENCY"}
    assert set(report["missing_external_engines"]).issubset({"vectorbt", "backtrader"})
    assert set(report["missing_research_dependencies"]).issubset({"scikit_learn"})


def test_replay_runner_is_research_only_and_fails_closed_without_model_dependency() -> None:
    from tools.run_independent_signal_replays import RAW_REPLAY_ARTIFACTS, REPLAY_COMMANDS

    assert set(RAW_REPLAY_ARTIFACTS) == set(REPLAY_COMMANDS) - {"LONG_FROZEN_CORE_69K"}
    assert all("--live" not in command and "deploy" not in command for command in REPLAY_COMMANDS.values())


def test_empty_catalog_cannot_produce_vacuous_subsummary_pass(tmp_path) -> None:
    import json

    catalog = tmp_path / "empty_catalog.json"
    catalog.write_text(json.dumps({"strategies": []}), encoding="utf-8")

    report = build_report(catalog)

    assert report["summary"]["candidate_count"] == 0
    for key in (
        "arithmetic_recompute",
        "catalog_contract",
        "reported_research_gates",
        "external_validation",
        "data_lineage",
        "risk_sized_replay",
        "stress_replay",
        "pristine_lockbox",
        "full_strategy_gate",
    ):
        assert report["summary"][key] != "PASS"


def test_partial_or_malformed_legacy_catalog_cannot_be_a_valid_audit_scope(tmp_path) -> None:
    catalog = tmp_path / "partial_catalog.json"
    catalog.write_text(
        json.dumps({
            "catalog_id": "strategy_surface_20260903",
            "active_strategy_count": 5,
            "strategies": [{"strategy_id": "LONG_FROZEN_CORE_69K"}, "malformed"],
        }),
        encoding="utf-8",
    )

    report = build_report(catalog)

    assert report["summary"]["catalog_contract"] == "BLOCKED"
    assert report["decision"] == "LEGACY_CATALOG_CONTRACT_BLOCKED"
    assert report["summary"]["full_strategy_gate"] == "BLOCKED"
