from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import pandas as pd
import pytest

from analysis.strategy_factory import three_reference_forward_evidence as forward
from analysis.strategy_factory import research_governance as gov
from live_trading.core.reference_decision_evidence import encode as encode_feature_evidence


REPO_ROOT = Path(__file__).resolve().parents[1]


def _digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_source_contract(root: Path) -> None:
    relative = forward.SOURCE_CONTRACT_REL
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / relative, target)


def _floor_hour(value: datetime) -> datetime:
    return value.replace(minute=0, second=0, microsecond=0)


def _ceil_hour(value: datetime) -> datetime:
    floored = _floor_hour(value)
    return floored if value == floored else floored + timedelta(hours=1)


def _write_runtime_db(path: Path, *, start: datetime | None = None) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(
        """
        CREATE TABLE runtime_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE candle_input_snapshots (
            snapshot_id TEXT PRIMARY KEY, runtime_id TEXT NOT NULL, symbol TEXT NOT NULL,
            candle_time TEXT NOT NULL, input_hash TEXT NOT NULL, payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE runtime_events (
            event_id TEXT PRIMARY KEY, runtime_id TEXT NOT NULL, run_id TEXT,
            candidate_version TEXT, lifecycle_key TEXT, sleeve TEXT, symbol TEXT,
            signal_candle_time TEXT, event_type TEXT NOT NULL, event_time TEXT,
            ingested_at TEXT NOT NULL, monotonic_sequence INTEGER NOT NULL,
            payload_hash TEXT NOT NULL, payload_json TEXT NOT NULL, lifecycle_state_name TEXT
        );
        CREATE TABLE lifecycle_state (
            lifecycle_key TEXT PRIMARY KEY, runtime_id TEXT NOT NULL, run_id TEXT,
            candidate_version TEXT, sleeve TEXT NOT NULL, symbol TEXT NOT NULL,
            state TEXT NOT NULL, signal_candle_time TEXT, updated_at TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE parity_snapshots (
            parity_id TEXT PRIMARY KEY, runtime_id TEXT NOT NULL, run_id TEXT,
            candidate_version TEXT, scenario_id TEXT, signal_key TEXT, status TEXT NOT NULL,
            payload_json TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE recovery_checkpoints (
            checkpoint_key TEXT PRIMARY KEY, runtime_id TEXT NOT NULL, symbol TEXT NOT NULL,
            expected_next_candle TEXT, last_processed_candle TEXT, input_snapshot_hash TEXT,
            status TEXT NOT NULL, updated_at TEXT NOT NULL, payload_json TEXT NOT NULL
        );
        CREATE TABLE runtime_health (
            runtime_id TEXT PRIMARY KEY, status TEXT NOT NULL, reason TEXT,
            heartbeat_at TEXT, payload_json TEXT NOT NULL
        );
        CREATE TABLE runtime_locks (
            runtime_id TEXT PRIMARY KEY, owner_token TEXT NOT NULL, acquired_at TEXT NOT NULL,
            heartbeat_at TEXT NOT NULL
        );
        CREATE TABLE runtime_runs (
            runtime_id TEXT PRIMARY KEY, run_id TEXT, candidate_id TEXT,
            candidate_version TEXT, bundle_id TEXT, status TEXT NOT NULL,
            started_at TEXT NOT NULL, updated_at TEXT NOT NULL, payload_json TEXT NOT NULL
        );
        """
    )
    connection.execute(
        "INSERT INTO runtime_meta(key,value) VALUES('schema_version','runtime_store_v3')"
    )
    connection.commit()

    stamp = _floor_hour(start or (datetime.now(timezone.utc) - timedelta(days=3)))
    symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    for offset in (0, 1):
        candle = stamp + timedelta(hours=offset)
        candle_iso = candle.isoformat()
        received = (candle + timedelta(hours=1, seconds=5)).isoformat()
        input_hashes: dict[str, str] = {}
        for symbol_index, symbol in enumerate(symbols):
            frame = pd.DataFrame(
                {"close": [float(100 + offset * 10 + symbol_index)]},
                index=pd.DatetimeIndex([candle]),
            )
            snapshot_payload = encode_feature_evidence(frame)
            input_hash = snapshot_payload["sha256"]
            input_hashes[symbol] = input_hash
            connection.execute(
                "INSERT INTO candle_input_snapshots VALUES(?,?,?,?,?,?,?)",
                (
                    f"snap-{offset}-{symbol}",
                    "worker",
                    symbol,
                    candle_iso,
                    input_hash,
                    json.dumps(snapshot_payload, sort_keys=True),
                    received,
                ),
            )
        sequence = offset * 9
        for candidate in forward._CANDIDATES:
            for symbol in symbols:
                sequence += 1
                component = candidate["runtime_component"]
                event_payload = {
                    "candidate_id": candidate["candidate_id"],
                    "candidate_version": forward.EXPECTED_VERSION,
                    "component": component,
                    "symbol": symbol,
                    "signal_time": candle_iso,
                    "feature_snapshot_sha256": input_hashes[symbol],
                    "decision_available_at": (candle + timedelta(hours=1, seconds=5)).isoformat(),
                    "signal": None,
                    "reason": "setup_false",
                }
                event_payload_hash = hashlib.sha256(
                    json.dumps(
                        event_payload,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                connection.execute(
                    "INSERT INTO runtime_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        f"event-{offset}-{candidate['slug']}-{symbol}",
                        "worker",
                        f"run-{candidate['run_index']}",
                        forward.EXPECTED_VERSION,
                        None,
                        component,
                        symbol,
                        candle_iso,
                        "reference_setup_decision",
                        (candle + timedelta(hours=1, seconds=5)).isoformat(),
                        (candle + timedelta(hours=1, seconds=6)).isoformat(),
                        sequence,
                        event_payload_hash,
                        json.dumps(event_payload, sort_keys=True),
                        "decision",
                    ),
                )
    connection.commit()
    return connection


def _copy_project_inputs(root: Path) -> None:
    relatives = {
        forward.SOURCE_CONTRACT_REL,
        forward.PLAN_TEMPLATE_REL,
        forward.DEPLOYMENT_REL,
        forward.CATALOG_REL,
        *forward._CODE_INPUTS,
    }
    for candidate in forward._CANDIDATES:
        prep_dir = f"{forward.PREP_REL}/{candidate['slug']}"
        run_dir = f"{forward.RUNS_REL}/three_reference_shadow_20260913_v5_{candidate['run_index']}"
        relatives.update(
            {
                f"{prep_dir}/blueprint.json",
                f"{prep_dir}/execution_profile.json",
                f"{run_dir}/artifact_manifest.json",
                f"{run_dir}/shadow_bundle.json",
                f"{run_dir}/artifacts/registration.json",
                f"{run_dir}/artifacts/trades.parquet",
            }
        )
        manifest = json.loads((REPO_ROOT / run_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
        for item in manifest.get("immutable_artifacts", []):
            relative = item.get("path", "") if isinstance(item, dict) else ""
            if relative.endswith("/recipe.json") or "_production." in relative:
                relatives.add(relative)
        blueprint = json.loads((REPO_ROOT / prep_dir / "blueprint.json").read_text(encoding="utf-8"))
        relatives.add(blueprint["setup"]["recipe"]["path"])
    for relative in sorted(relatives):
        source = REPO_ROOT / relative
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def _capture_baseline(root: Path) -> tuple[Path, Path, sqlite3.Connection]:
    db = root / "analysis/input/runtime.sqlite3"
    writer = _write_runtime_db(db)
    manifest_path = forward.freeze_sqlite_snapshot(
        db,
        "analysis/input/frozen_baseline",
        root=root,
    )
    return db, manifest_path, writer


def test_freeze_uses_readonly_wal_safe_logical_backup_and_hashes(tmp_path: Path) -> None:
    _copy_source_contract(tmp_path)
    db = tmp_path / "analysis/input/runtime.sqlite3"
    writer = _write_runtime_db(db)
    try:
        wal_path = db.with_name(db.name + "-wal")
        assert wal_path.exists() and wal_path.stat().st_size > 0
        source_hash_before = _digest_file(db)
        wal_hash_before = _digest_file(wal_path)
        manifest_path = forward.freeze_sqlite_snapshot(
            db,
            "analysis/input/frozen_baseline",
            root=tmp_path,
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshot = tmp_path / manifest["snapshot"]["path"]
        assert _digest_file(db) == source_hash_before
        assert _digest_file(wal_path) == wal_hash_before
        assert manifest["source"]["connection_mode"] == "ro"
        assert manifest["source"]["query_only"] is True
        assert manifest["capture"]["method"] == "sqlite3.Connection.backup"
        assert manifest["snapshot"]["integrity_check"] == "PASS"
        assert manifest["snapshot"]["sha256"] == _digest_file(snapshot)
        assert manifest["snapshot"]["schema_sha256"]
        assert manifest["snapshot"]["table_row_counts"]["runtime_events"] == 18
        assert manifest["shared_fully_complete_cutoff"]["status"] == "VERIFIED"
        assert manifest["shared_fully_complete_cutoff"]["contiguous_complete_hourly_bars"] == 2
        assert manifest["shared_fully_complete_cutoff"]["required_candidate_symbol_decision_count"] == 9
        no_self_hash = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        assert manifest["manifest_sha256"] == hashlib.sha256(forward._canonical_bytes(no_self_hash)).hexdigest()

        readonly = forward.open_readonly_sqlite(snapshot)
        try:
            assert readonly.execute("PRAGMA query_only").fetchone()[0] == 1
            assert readonly.execute("SELECT COUNT(*) FROM runtime_events").fetchone()[0] == 18
            with pytest.raises(sqlite3.OperationalError):
                readonly.execute("INSERT INTO runtime_meta(key,value) VALUES('blocked','1')")
        finally:
            readonly.close()
    finally:
        writer.close()


def test_freeze_refuses_existing_output_without_changing_snapshot(tmp_path: Path) -> None:
    _copy_source_contract(tmp_path)
    db = tmp_path / "analysis/input/runtime.sqlite3"
    writer = _write_runtime_db(db)
    try:
        manifest_path = forward.freeze_sqlite_snapshot(db, "analysis/input/frozen", root=tmp_path)
        before = _digest_file(manifest_path.parent / "runtime.sqlite3")
        with pytest.raises(FileExistsError, match="unique snapshot output"):
            forward.freeze_sqlite_snapshot(db, "analysis/input/frozen", root=tmp_path)
        assert _digest_file(manifest_path.parent / "runtime.sqlite3") == before
        assert not manifest_path.parent.with_name(manifest_path.parent.name + ".inprogress").exists()
    finally:
        writer.close()


def test_register_requires_future_start_and_writes_nothing_on_failure(tmp_path: Path) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        start = _floor_hour(datetime.now(timezone.utc) - timedelta(hours=2))
        holdout = start + timedelta(days=30)
        end = start + timedelta(days=60)
        with pytest.raises(ValueError, match="strictly after registration time"):
            forward.register_forward_plans(
                start=start.isoformat(),
                end=end.isoformat(),
                holdout_start=holdout.isoformat(),
                snapshot_manifest_path=manifest_path,
                root=tmp_path,
            )
        assert not (tmp_path / gov.STORE).exists()
    finally:
        writer.close()


def test_register_creates_three_frozen_validation_only_plans_without_mutating_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        now = datetime.now(timezone.utc)
        start = _ceil_hour(now + timedelta(hours=2))
        holdout = start + timedelta(days=60)
        end = start + timedelta(days=120)
        input_hashes_before = {
            path.relative_to(tmp_path): _digest_file(path)
            for path in tmp_path.rglob("*")
            if path.is_file()
        }
        paths = forward.register_forward_plans(
            start=start.isoformat(),
            end=end.isoformat(),
            holdout_start=holdout.isoformat(),
            snapshot_manifest_path=manifest_path,
            root=tmp_path,
        )
        assert len(paths) == 3
        registrations = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        plans = [item["plan"] for item in registrations]
        assert {plan["candidate_id"] for plan in plans} == {
            "LONG_FROZEN_CORE_69K",
            "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
            "SHORT_CAUSAL_RANKER_TRANSITION_H96",
        }
        assert {plan["candidate_version"] for plan in plans} == {forward.EXPECTED_VERSION}
        assert len({plan["experiment_id"] for plan in plans}) == 3
        expected_source_paths = {
            "signal": "live_trading/strategies/three_reference.py",
            "entry": "live_trading/core/entry_schedule.py",
            "suppression": "live_trading/core/research_paper.py",
            "exit": "live_trading/core/reference_exit.py",
            "sizing": "live_trading/core/reference_portfolio.py",
            "risk": "live_trading/core/reference_portfolio.py",
        }
        for registration, plan in zip(registrations, plans, strict=True):
            assert registration["plan_hash"] == gov.digest(plan)
            assert registration["registration_hash"] == gov.digest(
                {key: value for key, value in registration.items() if key != "registration_hash"}
            )
            assert plan["change_scope"] == ["validation"]
            assert plan["schema_version"] == "research_plan_v2"
            assert plan["experiment_mode"] == "fixed_candidate_prospective_observation"
            assert plan["experiment_id"].endswith("_v2")
            assert plan["candidate_family"] == plan["candidate_id"]
            assert plan["evaluated_periods"] == [
                {
                    "period_id": "prospective_observation",
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "previously_seen": False,
                }
            ]
            assert "trial_specs" not in plan
            assert plan["selection"] == {
                "mode": "none",
                "objective": "fixed_candidate_observation",
                "threshold_source": "not_applicable",
                "max_trials": 1,
                "parameter_hash": plan["forward_observation_contract"]["deployed_recipe"]["sha256"],
            }
            assert plan["strategy_identity"]["candidate_id"] == plan["candidate_id"]
            assert plan["strategy_identity"]["candidate_version"] == plan["candidate_version"]
            assert plan["strategy_identity"]["parameter_hash"] == plan["selection"]["parameter_hash"]
            for role, expected_path in expected_source_paths.items():
                source_ref = plan["executable_source_artifacts"][role]
                assert source_ref == {
                    "path": expected_path,
                    "sha256": _digest_file(tmp_path / expected_path),
                }
                assert source_ref["sha256"] == plan["strategy_identity"]["executable_sources"][role]
                assert any(
                    item["role"] == "code"
                    and item["path"] == source_ref["path"]
                    and item["sha256"] == source_ref["sha256"]
                    for item in plan["inputs"]
                )
            assert plan["selection"]["max_trials"] == 1
            assert plan["split"]["holdout_previously_seen"] is False
            assert plan["split"]["evaluation_start"] == start.isoformat()
            assert plan["split"]["train_end"] == start.isoformat()
            assert plan["scope"]["start"] == (start - timedelta(hours=1)).isoformat()
            assert plan["split"]["purge_bars"] == plan["execution"]["max_label_horizon_bars"] + plan["execution"]["entry_latency_bars"]
            assert plan["forward_observation_contract"]["frozen_model_refit"] is False
            assert plan["forward_observation_contract"]["future_capture_hashes_in_registration"] is False
            assert plan["data_coverage_contract"]["status"] == "NOT_VALIDATED"
            assert plan["forward_observation_contract"]["pre_registration_snapshot_role"] == "baseline_context_only_not_prospective_evaluation_data"
            assert plan["forward_observation_contract"]["deployed_bundle"]["bundle_hash"]
            assert plan["forward_observation_contract"]["deployed_recipe"]["sha256"]
            input_paths = {item["path"] for item in plan["inputs"]}
            assert plan["forward_observation_contract"]["deployed_bundle"]["path"] in input_paths
            assert plan["forward_observation_contract"]["deployed_recipe"]["path"] in input_paths
            if plan["candidate_id"].startswith("SHORT_"):
                model_paths = {
                    path for path in input_paths
                    if path.endswith("_production.json") or path.endswith("_production.joblib")
                }
                assert len(model_paths) == 6
            assert plan["scope"]["regimes"]
            code_paths = {
                item["path"] for item in plan["inputs"] if item["role"] == "code"
            }
            assert "analysis/strategy_factory/three_reference_source_lineage.py" in code_paths
            assert "live_trading/core/reference_decision_evidence.py" in code_paths
            gov.validate_plan(plan, tmp_path)

        for relative, expected_hash in input_hashes_before.items():
            assert _digest_file(tmp_path / relative) == expected_hash

        # An exact retry remains idempotent even after observation has begun.
        monkeypatch.setattr(forward, "_utc_now", lambda: start + timedelta(hours=1))
        assert forward.register_forward_plans(
            start=start.isoformat(),
            end=end.isoformat(),
            holdout_start=holdout.isoformat(),
            snapshot_manifest_path=manifest_path,
            root=tmp_path,
        ) == paths
    finally:
        writer.close()


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown_mode", "previously_seen", "source_ref_mismatch", "train_score_fields",
        "trial_specs", "scope_end", "split_holdout", "change_scope", "refit_allowed",
        "strategy_rules_mutable",
    ],
)
def test_fixed_candidate_invalid_plan_is_rejected_before_any_registration_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        start = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
        original_builder = forward._forward_plan

        def mutated_builder(**kwargs):
            plan = original_builder(**kwargs)
            if kwargs["candidate"]["run_index"] == 1:
                if mutation == "unknown_mode":
                    plan["experiment_mode"] = "unsupported_mode"
                elif mutation == "previously_seen":
                    plan["evaluated_periods"][0]["previously_seen"] = True
                elif mutation == "source_ref_mismatch":
                    plan["executable_source_artifacts"]["signal"]["sha256"] = "0" * 64
                elif mutation == "train_score_fields":
                    plan["selection"]["metric"] = "train_score"
                elif mutation == "trial_specs":
                    plan["trial_specs"] = []
                elif mutation == "scope_end":
                    plan["scope"]["end"] = (kwargs["observation_end"] + timedelta(hours=1)).isoformat()
                elif mutation == "split_holdout":
                    plan["split"]["holdout_start"] = (
                        kwargs["holdout_start"] + timedelta(hours=1)
                    ).isoformat()
                elif mutation == "change_scope":
                    plan["change_scope"] = ["entry"]
                elif mutation == "refit_allowed":
                    plan["forward_observation_contract"]["frozen_model_refit"] = True
                elif mutation == "strategy_rules_mutable":
                    plan["forward_observation_contract"]["signal_entry_exit_risk_changes"] = True
            return plan

        monkeypatch.setattr(forward, "_forward_plan", mutated_builder)
        with pytest.raises(ValueError):
            forward.register_forward_plans(
                start=start.isoformat(),
                end=(start + timedelta(days=120)).isoformat(),
                holdout_start=(start + timedelta(days=60)).isoformat(),
                snapshot_manifest_path=manifest_path,
                root=tmp_path,
            )
        assert not (tmp_path / gov.STORE).exists()
    finally:
        writer.close()


def test_governance_register_rejects_expired_fixed_candidate_plan_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        start = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
        end = start + timedelta(days=120)
        holdout = start + timedelta(days=60)
        captured_plans: list[dict] = []
        original_builder = forward._forward_plan

        def capturing_builder(**kwargs):
            plan = original_builder(**kwargs)
            captured_plans.append(plan)
            return plan

        monkeypatch.setattr(forward, "_forward_plan", capturing_builder)
        forward.register_forward_plans(
            start=start.isoformat(),
            end=end.isoformat(),
            holdout_start=holdout.isoformat(),
            snapshot_manifest_path=manifest_path,
            root=tmp_path,
        )
        plan = json.loads(json.dumps(captured_plans[0]))
        plan["experiment_id"] = f"{plan['experiment_id']}_expired_test"
        expired_start = _floor_hour(datetime.now(timezone.utc) - timedelta(hours=2))
        expired_holdout = expired_start + timedelta(days=30)
        expired_end = expired_start + timedelta(days=60)
        iso = lambda stamp: stamp.isoformat().replace("+00:00", "Z")
        plan["scope"]["start"] = iso(expired_start - timedelta(hours=1))
        plan["scope"]["end"] = iso(expired_end)
        plan["split"]["train_end"] = iso(expired_start)
        plan["split"]["evaluation_start"] = iso(expired_start)
        plan["split"]["holdout_start"] = iso(expired_holdout)
        plan["evaluated_periods"][0]["start"] = iso(expired_start)
        plan["evaluated_periods"][0]["end"] = iso(expired_end)
        plan["forward_observation_contract"]["observation_start"] = iso(expired_start)
        plan["forward_observation_contract"]["observation_end_exclusive"] = iso(expired_end)
        plan["forward_observation_contract"]["prospective_holdout_start"] = iso(expired_holdout)

        gov.validate_plan(plan, tmp_path)
        registration_dir = tmp_path / gov.STORE / plan["experiment_id"]
        with pytest.raises(ValueError, match="strictly after registration time"):
            gov.register(plan, tmp_path)
        assert not registration_dir.exists()
    finally:
        writer.close()


def test_freeze_excludes_decision_not_bound_to_captured_feature_snapshot(tmp_path: Path) -> None:
    _copy_source_contract(tmp_path)
    start = _floor_hour(datetime.now(timezone.utc) - timedelta(days=3))
    db = tmp_path / "analysis/input/runtime.sqlite3"
    writer = _write_runtime_db(db, start=start)
    try:
        latest = (start + timedelta(hours=1)).isoformat()
        row = writer.execute(
            "SELECT event_id, payload_json FROM runtime_events "
            "WHERE signal_candle_time=? ORDER BY monotonic_sequence LIMIT 1",
            (latest,),
        ).fetchone()
        payload = json.loads(row[1])
        payload["feature_snapshot_sha256"] = "0" * 64
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        payload_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        writer.execute(
            "UPDATE runtime_events SET payload_json=?, payload_hash=? WHERE event_id=?",
            (serialized, payload_hash, row[0]),
        )
        writer.commit()

        manifest_path = forward.freeze_sqlite_snapshot(
            db, "analysis/input/frozen_feature_mismatch", root=tmp_path
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cutoff = manifest["shared_fully_complete_cutoff"]
        assert cutoff["status"] == "VERIFIED"
        assert cutoff["latest_shared_complete_candle_time"] == start.isoformat()
        assert cutoff["contiguous_complete_hourly_bars"] == 1
    finally:
        writer.close()


def test_freeze_excludes_corrupted_feature_snapshot_payload(tmp_path: Path) -> None:
    _copy_source_contract(tmp_path)
    start = _floor_hour(datetime.now(timezone.utc) - timedelta(days=3))
    db = tmp_path / "analysis/input/runtime.sqlite3"
    writer = _write_runtime_db(db, start=start)
    try:
        latest = (start + timedelta(hours=1)).isoformat()
        writer.execute(
            "UPDATE candle_input_snapshots SET payload_json='{}' "
            "WHERE candle_time=? AND symbol='BTCUSDT'",
            (latest,),
        )
        writer.commit()
        manifest_path = forward.freeze_sqlite_snapshot(
            db, "analysis/input/frozen_corrupt_snapshot", root=tmp_path
        )
        cutoff = json.loads(manifest_path.read_text(encoding="utf-8"))[
            "shared_fully_complete_cutoff"
        ]
        assert cutoff["latest_shared_complete_candle_time"] == start.isoformat()
        assert cutoff["contiguous_complete_hourly_bars"] == 1
    finally:
        writer.close()


def test_freeze_excludes_decision_payload_hash_mismatch(tmp_path: Path) -> None:
    _copy_source_contract(tmp_path)
    start = _floor_hour(datetime.now(timezone.utc) - timedelta(days=3))
    db = tmp_path / "analysis/input/runtime.sqlite3"
    writer = _write_runtime_db(db, start=start)
    try:
        latest = (start + timedelta(hours=1)).isoformat()
        row = writer.execute(
            "SELECT event_id, payload_json FROM runtime_events "
            "WHERE signal_candle_time=? ORDER BY monotonic_sequence LIMIT 1",
            (latest,),
        ).fetchone()
        payload = json.loads(row[1])
        payload["tampered"] = True
        writer.execute(
            "UPDATE runtime_events SET payload_json=? WHERE event_id=?",
            (json.dumps(payload, sort_keys=True), row[0]),
        )
        writer.commit()
        manifest_path = forward.freeze_sqlite_snapshot(
            db, "analysis/input/frozen_event_hash_mismatch", root=tmp_path
        )
        cutoff = json.loads(manifest_path.read_text(encoding="utf-8"))[
            "shared_fully_complete_cutoff"
        ]
        assert cutoff["latest_shared_complete_candle_time"] == start.isoformat()
        assert cutoff["contiguous_complete_hourly_bars"] == 1
    finally:
        writer.close()


def test_register_rejects_deployed_bundle_hash_drift(tmp_path: Path) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        candidate = forward._CANDIDATES[0]
        bundle_path = (
            tmp_path
            / forward.RUNS_REL
            / f"three_reference_shadow_20260913_v5_{candidate['run_index']}"
            / "shadow_bundle.json"
        )
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        bundle["side"] = "SHORT"
        bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
        start = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
        with pytest.raises(ValueError, match="deployed shadow bundle hash mismatch"):
            forward.register_forward_plans(
                start=start.isoformat(),
                end=(start + timedelta(days=120)).isoformat(),
                holdout_start=(start + timedelta(days=60)).isoformat(),
                snapshot_manifest_path=manifest_path,
                root=tmp_path,
            )
        assert not (tmp_path / gov.STORE).exists()
    finally:
        writer.close()


def test_register_rejects_missing_deployed_model_artifact(tmp_path: Path) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        model_path = (
            tmp_path
            / forward.RUNS_REL
            / "three_reference_shadow_20260913_v5_1"
            / "artifacts/BTC_production.joblib"
        )
        model_path.unlink()
        start = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
        with pytest.raises(ValueError, match="BTC model file missing or hash mismatch"):
            forward.register_forward_plans(
                start=start.isoformat(),
                end=(start + timedelta(days=120)).isoformat(),
                holdout_start=(start + timedelta(days=60)).isoformat(),
                snapshot_manifest_path=manifest_path,
                root=tmp_path,
            )
        assert not (tmp_path / gov.STORE).exists()
    finally:
        writer.close()


def test_register_idempotent_retry_rejects_corrupted_registration(tmp_path: Path) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        start = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
        kwargs = {
            "start": start.isoformat(),
            "end": (start + timedelta(days=120)).isoformat(),
            "holdout_start": (start + timedelta(days=60)).isoformat(),
            "snapshot_manifest_path": manifest_path,
            "root": tmp_path,
        }
        paths = forward.register_forward_plans(**kwargs)
        corrupted = json.loads(paths[0].read_text(encoding="utf-8"))
        corrupted["plan"]["question"] = "tampered"
        paths[0].write_text(json.dumps(corrupted), encoding="utf-8")
        with pytest.raises(ValueError, match="registration hash mismatch"):
            forward.register_forward_plans(**kwargs)
    finally:
        writer.close()


def test_register_idempotent_retry_rejects_late_but_rehashed_registration(tmp_path: Path) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        start = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
        kwargs = {
            "start": start.isoformat(),
            "end": (start + timedelta(days=120)).isoformat(),
            "holdout_start": (start + timedelta(days=60)).isoformat(),
            "snapshot_manifest_path": manifest_path,
            "root": tmp_path,
        }
        paths = forward.register_forward_plans(**kwargs)
        late = json.loads(paths[0].read_text(encoding="utf-8"))
        late["registered_at"] = start.isoformat()
        late["registration_hash"] = gov.digest(
            {key: value for key, value in late.items() if key != "registration_hash"}
        )
        paths[0].write_text(json.dumps(late), encoding="utf-8")
        with pytest.raises(ValueError, match="registration must precede"):
            forward.register_forward_plans(**kwargs)
    finally:
        writer.close()


@pytest.mark.parametrize(
    "changed_code_path",
    [
        "analysis/strategy_factory/three_reference_source_lineage.py",
        "live_trading/core/reference_decision_evidence.py",
        "analysis/strategy_factory/trial_receipts.py",
        "analysis/strategy_factory/decision_trace.py",
        "analysis/strategy_factory/research_orchestrator.py",
    ],
)
def test_registered_plan_pins_cutoff_decoder_code(
    tmp_path: Path, changed_code_path: str
) -> None:
    _copy_project_inputs(tmp_path)
    _db, manifest_path, writer = _capture_baseline(tmp_path)
    try:
        start = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
        paths = forward.register_forward_plans(
            start=start.isoformat(),
            end=(start + timedelta(days=120)).isoformat(),
            holdout_start=(start + timedelta(days=90)).isoformat(),
            snapshot_manifest_path=manifest_path,
            root=tmp_path,
        )
        registration = gov.registration(tmp_path, paths[0])
        pinned = {
            item["path"] for item in registration["plan"]["inputs"]
            if item["role"] == "code"
        }
        assert changed_code_path in pinned

        changed = tmp_path / changed_code_path
        changed.write_bytes(changed.read_bytes() + b"\n# integrity test mutation\n")
        with pytest.raises(ValueError, match="artifact missing or changed|SHA-256 mismatch"):
            gov.validate_plan(registration["plan"], tmp_path)
    finally:
        writer.close()


def test_register_rejects_snapshot_cutoff_at_or_after_prospective_start(tmp_path: Path) -> None:
    _copy_project_inputs(tmp_path)
    base = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
    db = tmp_path / "analysis/input/runtime.sqlite3"
    writer = _write_runtime_db(db, start=base - timedelta(hours=1))
    try:
        manifest_path = forward.freeze_sqlite_snapshot(db, "analysis/input/frozen", root=tmp_path)
        start = base
        with pytest.raises(ValueError, match="baseline cutoff must precede prospective start"):
            forward.register_forward_plans(
                start=start.isoformat(),
                end=(start + timedelta(days=60)).isoformat(),
                holdout_start=(start + timedelta(days=30)).isoformat(),
                snapshot_manifest_path=manifest_path,
                root=tmp_path,
            )
        assert not (tmp_path / gov.STORE).exists()
    finally:
        writer.close()


def _registered_forward_claim(tmp_path: Path) -> tuple[dict, Path, datetime, datetime, sqlite3.Connection]:
    _copy_project_inputs(tmp_path)
    _baseline_db, baseline_manifest, baseline_writer = _capture_baseline(tmp_path)
    start = _ceil_hour(datetime.now(timezone.utc) + timedelta(hours=2))
    end = start + timedelta(hours=2)
    paths = forward.register_forward_plans(
        start=start.isoformat(),
        end=end.isoformat(),
        holdout_start=(start + timedelta(hours=1)).isoformat(),
        snapshot_manifest_path=baseline_manifest,
        root=tmp_path,
    )
    registration_path = paths[0]
    registration = gov.registration(tmp_path, registration_path)
    plan = registration["plan"]
    from analysis.strategy_factory.trial_receipts import claim_trial

    claim_trial(
        tmp_path,
        registration,
        "forward-capture-001",
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        parameter_hash=plan["selection"]["parameter_hash"],
        candidate_family=plan["candidate_family"],
        evaluated_periods=plan["evaluated_periods"],
    )
    post_db = tmp_path / "analysis/input/runtime_after_window.sqlite3"
    writer = _write_runtime_db(post_db, start=start)
    baseline_writer.close()
    return registration, registration_path, start, end, writer


def _freeze_forward_snapshot(tmp_path, monkeypatch, start, end, *, folder="frozen_after_window"):
    post_db = tmp_path / "analysis/input/runtime_after_window.sqlite3"
    manifest_path = forward.freeze_sqlite_snapshot(
        post_db,
        f"analysis/input/{folder}",
        root=tmp_path,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    future_capture_time = end + timedelta(minutes=5)
    manifest["capture"]["completed_at"] = future_capture_time.isoformat()
    manifest["manifest_sha256"] = hashlib.sha256(
        forward._canonical_bytes({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    monkeypatch.setattr(forward, "_utc_now", lambda: future_capture_time)
    return manifest_path


def _freeze_and_build_forward_capture(tmp_path, monkeypatch, registration, registration_path, start, end):
    manifest_path = _freeze_forward_snapshot(tmp_path, monkeypatch, start, end)
    return forward.build_forward_capture_artifacts(
        tmp_path,
        {
            "path": registration_path.relative_to(tmp_path).as_posix(),
            "sha256": _digest_file(registration_path),
        },
        {
            "path": manifest_path.relative_to(tmp_path).as_posix(),
            "sha256": _digest_file(manifest_path),
        },
        output_dir=f"analysis/reports/forward_capture_test/{registration['plan']['experiment_id']}",
    )


def test_forward_capture_binds_complete_window_decisions_and_runtime_ledger(tmp_path, monkeypatch):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    try:
        evidence = _freeze_and_build_forward_capture(
            tmp_path, monkeypatch, registration, registration_path, start, end
        )

        assert evidence["summary"]["status"] == "FORWARD_CAPTURE_CONTENT_PASS"
        assert evidence["summary"]["complete_bars"] == 2
        assert evidence["summary"]["decision_rows"] == 6
        ledger = gov.read(tmp_path / evidence["ledger"]["path"])
        assert ledger["coverage"]["first_candle_time"] == start.isoformat()
        assert ledger["coverage"]["last_candle_time"] == (end - timedelta(hours=1)).isoformat()
        assert len(ledger["decision_rows"]) == 6
        assert ledger["lifecycle_rows"] == []
    finally:
        writer.close()


def test_forward_capture_pairs_a_trade_that_exits_after_observation_window(
    tmp_path, monkeypatch
):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    try:
        candidate = forward._CANDIDATES[0]
        symbol = "BTCUSDT"
        component = candidate["runtime_component"]
        lifecycle_key = f"{symbol}::{component}"
        signal_time = (start - timedelta(hours=1)).isoformat()
        entry_time = (start + timedelta(seconds=30)).isoformat()
        exit_time = (end + timedelta(seconds=30)).isoformat()

        for ordinal, (event_type, clock_field, event_time, state) in enumerate((
            ("research_paper_entry", "entry_time", entry_time, "OPEN"),
            ("research_paper_exit", "exit_time", exit_time, "FLAT"),
        ), start=19):
            payload = {
                "run_id": "run-0",
                "candidate_id": candidate["candidate_id"],
                "candidate_version": forward.EXPECTED_VERSION,
                "component": component,
                "symbol": symbol,
                "signal_time": signal_time,
                "entry_price": 100.0,
                "side": "LONG",
                clock_field: event_time,
            }
            persisted_payload = {
                "pending": None,
                "open": payload.copy() if state == "OPEN" else None,
                "event": payload,
            }
            writer.execute(
                "INSERT INTO runtime_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    f"lifecycle-{event_type}", "worker", "run-0",
                    forward.EXPECTED_VERSION, lifecycle_key, component, symbol,
                    signal_time, event_type, event_time,
                    (datetime.fromisoformat(event_time) + timedelta(seconds=5)).isoformat(),
                    ordinal, forward._sha256_bytes(forward._canonical_bytes(persisted_payload)),
                    json.dumps(persisted_payload, sort_keys=True), state,
                ),
            )
        writer.execute(
            "INSERT INTO lifecycle_state VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                lifecycle_key, "worker", "run-0", forward.EXPECTED_VERSION,
                component, symbol, "FLAT", signal_time,
                (datetime.fromisoformat(exit_time) + timedelta(seconds=5)).isoformat(),
                json.dumps({"pending": None, "open": None, "event": payload}, sort_keys=True),
            ),
        )
        writer.commit()

        evidence = _freeze_and_build_forward_capture(
            tmp_path, monkeypatch, registration, registration_path, start, end
        )
        ledger = gov.read(tmp_path / evidence["ledger"]["path"])
        lifecycle = ledger["lifecycle_rows"]
        assert [row["event_type"] for row in lifecycle] == [
            "research_paper_entry", "research_paper_exit"
        ]
        assert lifecycle[1]["event_time"] == exit_time
        assert lifecycle[0]["payload"]["entry_time"] == entry_time
        assert lifecycle[1]["payload"]["exit_time"] == exit_time
        assert datetime.fromisoformat(exit_time) > end
    finally:
        writer.close()


def test_forward_capture_includes_trade_spanning_entire_observation_window(
    tmp_path, monkeypatch
):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    try:
        candidate = forward._CANDIDATES[0]
        symbol = "BTCUSDT"
        component = candidate["runtime_component"]
        lifecycle_key = f"{symbol}::{component}"
        signal_time = (start - timedelta(hours=2)).isoformat()
        entry_time = (start - timedelta(hours=1)).isoformat()
        exit_time = (end + timedelta(seconds=30)).isoformat()
        for ordinal, (event_type, time_field, event_time, state) in enumerate((
            ("research_paper_entry", "entry_time", entry_time, "OPEN"),
            ("research_paper_exit", "exit_time", exit_time, "FLAT"),
        ), start=19):
            payload = {
                "run_id": "run-0",
                "candidate_id": candidate["candidate_id"],
                "candidate_version": forward.EXPECTED_VERSION,
                "component": component,
                "symbol": symbol,
                "signal_time": signal_time,
                "entry_price": 100.0,
                "side": "LONG",
                time_field: event_time,
            }
            persisted_payload = {
                "pending": None,
                "open": payload.copy() if state == "OPEN" else None,
                "event": payload,
            }
            writer.execute(
                "INSERT INTO runtime_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    f"spanning-{event_type}", "worker", "run-0",
                    forward.EXPECTED_VERSION, lifecycle_key, component, symbol,
                    signal_time, event_type, event_time,
                    (datetime.fromisoformat(event_time) + timedelta(seconds=5)).isoformat(),
                    ordinal, forward._sha256_bytes(forward._canonical_bytes(persisted_payload)),
                    json.dumps(persisted_payload, sort_keys=True), state,
                ),
            )
        writer.execute(
            "INSERT INTO lifecycle_state VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                lifecycle_key, "worker", "run-0", forward.EXPECTED_VERSION,
                component, symbol, "FLAT", signal_time,
                (datetime.fromisoformat(exit_time) + timedelta(seconds=5)).isoformat(),
                json.dumps({"pending": None, "open": None, "event": payload}, sort_keys=True),
            ),
        )
        writer.commit()

        evidence = _freeze_and_build_forward_capture(
            tmp_path, monkeypatch, registration, registration_path, start, end
        )
        ledger = gov.read(tmp_path / evidence["ledger"]["path"])
        assert [row["event_type"] for row in ledger["lifecycle_rows"]] == [
            "research_paper_entry", "research_paper_exit"
        ]
        assert datetime.fromisoformat(ledger["lifecycle_rows"][0]["event_time"]) < start
        assert datetime.fromisoformat(ledger["lifecycle_rows"][1]["event_time"]) > end
    finally:
        writer.close()


@pytest.mark.parametrize(
    "corruption",
    [
        None,
        "candidate_id",
        "symbol",
        "entry_time",
        "stale_updated_at",
        "state_signal_time",
        "entry_price",
        "envelope_open_symbol",
        "envelope_open_side",
        "envelope_open_entry_price",
        "missing_entry",
        "already_exited_open",
        "malformed_event_envelope",
        "mismatched_event_envelope_state",
        "duplicate_entry",
    ],
)
def test_forward_capture_requires_open_state_identity_and_clock_to_match_entry(
    tmp_path, monkeypatch, corruption
):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    try:
        candidate = forward._CANDIDATES[0]
        symbol = "BTCUSDT"
        component = candidate["runtime_component"]
        lifecycle_key = f"{symbol}::{component}"
        signal_time = start.isoformat()
        entry_time = (start + timedelta(seconds=30)).isoformat()
        ingested_at = (start + timedelta(seconds=35)).isoformat()
        updated_at = ingested_at
        state_signal_time = signal_time
        position = {
            "run_id": "run-0",
            "candidate_id": candidate["candidate_id"],
            "candidate_version": forward.EXPECTED_VERSION,
            "component": component,
            "symbol": symbol,
            "signal_time": signal_time,
            "entry_time": entry_time,
            "entry_price": 100.0,
            "side": "LONG",
        }
        if corruption == "candidate_id":
            position["candidate_id"] = "OTHER_CANDIDATE"
        elif corruption == "symbol":
            position["symbol"] = "ETHUSDT"
        elif corruption == "entry_time":
            position["entry_time"] = (start + timedelta(minutes=2)).isoformat()
        elif corruption == "entry_price":
            position["entry_price"] = 999.0
        elif corruption == "stale_updated_at":
            updated_at = (start + timedelta(seconds=34)).isoformat()
        elif corruption == "state_signal_time":
            state_signal_time = (start + timedelta(hours=1)).isoformat()
        event_payload = {
            "run_id": "run-0",
            "candidate_id": candidate["candidate_id"],
            "candidate_version": forward.EXPECTED_VERSION,
            "component": component,
            "symbol": symbol,
            "signal_time": signal_time,
            "entry_time": entry_time,
            "entry_price": 100.0,
            "side": "LONG",
        }
        event_envelope = {"pending": None, "open": position, "event": event_payload}
        if corruption == "malformed_event_envelope":
            event_envelope.pop("event")
        elif corruption == "mismatched_event_envelope_state":
            event_envelope["open"] = None
        elif corruption == "envelope_open_symbol":
            event_envelope["open"] = {**position, "symbol": "ETHUSDT"}
        elif corruption == "envelope_open_side":
            event_envelope["open"] = {**position, "side": "SHORT"}
        elif corruption == "envelope_open_entry_price":
            event_envelope["open"] = {**position, "entry_price": 101.0}
        if corruption != "missing_entry":
            writer.execute(
                "INSERT INTO runtime_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "open-position-entry", "worker", "run-0", forward.EXPECTED_VERSION,
                    lifecycle_key, component, symbol, signal_time, "research_paper_entry",
                    entry_time, ingested_at, 19,
                    forward._sha256_bytes(forward._canonical_bytes(event_envelope)),
                    json.dumps(event_envelope, sort_keys=True), "OPEN",
                ),
            )
        if corruption == "duplicate_entry":
            writer.execute(
                "INSERT INTO runtime_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "duplicate-open-position-entry", "worker", "run-0", forward.EXPECTED_VERSION,
                    lifecycle_key, component, symbol, signal_time, "research_paper_entry",
                    entry_time, ingested_at, 20,
                    forward._sha256_bytes(forward._canonical_bytes(event_envelope)),
                    json.dumps(event_envelope, sort_keys=True), "OPEN",
                ),
            )
        if corruption == "already_exited_open":
            exit_time = (start + timedelta(hours=1, seconds=30)).isoformat()
            exit_payload = {
                "run_id": "run-0",
                "candidate_id": candidate["candidate_id"],
                "candidate_version": forward.EXPECTED_VERSION,
                "component": component,
                "symbol": symbol,
                "signal_time": signal_time,
                "entry_price": 100.0,
                "side": "LONG",
                "exit_time": exit_time,
            }
            exit_envelope = {"pending": None, "open": None, "event": exit_payload}
            writer.execute(
                "INSERT INTO runtime_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "open-position-exit", "worker", "run-0", forward.EXPECTED_VERSION,
                    lifecycle_key, component, symbol, signal_time, "research_paper_exit",
                    exit_time, (start + timedelta(hours=1, seconds=35)).isoformat(), 20,
                    forward._sha256_bytes(forward._canonical_bytes(exit_envelope)),
                    json.dumps(exit_envelope, sort_keys=True), "FLAT",
                ),
            )
        writer.execute(
            "INSERT INTO lifecycle_state VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                lifecycle_key, "worker", "run-0", forward.EXPECTED_VERSION,
                component, symbol, "OPEN", state_signal_time, updated_at,
                json.dumps({"pending": None, "open": position, "event": event_payload}, sort_keys=True),
            ),
        )
        writer.commit()

        if corruption is None:
            evidence = _freeze_and_build_forward_capture(
                tmp_path, monkeypatch, registration, registration_path, start, end
            )
            assert evidence["summary"]["status"] == "FORWARD_CAPTURE_CONTENT_PASS"
            ledger = gov.read(tmp_path / evidence["ledger"]["path"])
            assert ledger["lifecycle_states"][0]["payload"]["open"] == position
            assert ledger["lifecycle_rows"][0]["payload"] == event_payload
        else:
            manifest_path = _freeze_forward_snapshot(
                tmp_path, monkeypatch, start, end, folder=f"frozen_open_state_{corruption}"
            )
            with pytest.raises(
                ValueError,
                match="lifecycle event envelope|lifecycle state identity|neither a matching exit|entry event|immutable entry",
            ):
                forward.build_forward_capture_artifacts(
                    tmp_path,
                    {
                        "path": registration_path.relative_to(tmp_path).as_posix(),
                        "sha256": _digest_file(registration_path),
                    },
                    {
                        "path": manifest_path.relative_to(tmp_path).as_posix(),
                        "sha256": _digest_file(manifest_path),
                    },
                    output_dir=f"analysis/reports/forward_capture_test/open_{corruption}",
                )
    finally:
        writer.close()


@pytest.mark.parametrize("corruption", ["missing_open_snapshot", "mismatched_signal_time"])
def test_lifecycle_entry_envelope_requires_open_snapshot_and_matching_signal_time(corruption):
    signal_time = "2026-09-01T00:00:00+00:00"
    entry_time = "2026-09-01T00:00:30+00:00"
    event = {
        "candidate_id": "candidate-a",
        "candidate_version": "v1",
        "component": "reference",
        "symbol": "BTCUSDT",
        "side": "LONG",
        "signal_time": signal_time,
        "entry_time": entry_time,
        "entry_price": 100.0,
    }
    position = dict(event)
    envelope = {"pending": None, "open": position, "event": event}
    lifecycle_state = "OPEN"
    if corruption == "missing_open_snapshot":
        envelope["open"] = None
        lifecycle_state = "FLAT"
    else:
        envelope["open"] = {**position, "signal_time": "2026-09-01T01:00:00+00:00"}

    with pytest.raises(ValueError, match="entry event lacks|envelope disagrees with entry"):
        forward._lifecycle_event_payload(envelope, lifecycle_state, "research_paper_entry")


def test_finalize_fixed_candidate_observation_seals_trial_and_retries_immutably(
    tmp_path, monkeypatch, capsys
):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    try:
        evidence = _freeze_and_build_forward_capture(
            tmp_path, monkeypatch, registration, registration_path, start, end
        )
        finished_at = datetime.fromisoformat(evidence["summary"]["captured_at"].replace("Z", "+00:00"))

        from analysis.strategy_factory import trial_receipts

        class ObservationClock(datetime):
            @classmethod
            def now(cls, tz=None):
                value = finished_at + timedelta(minutes=1)
                return value if tz is not None else value.replace(tzinfo=None)

        monkeypatch.setattr(trial_receipts, "datetime", ObservationClock)
        registration_ref = {
            "path": registration_path.relative_to(tmp_path).as_posix(),
            "sha256": _digest_file(registration_path),
        }
        manifest_path = tmp_path / evidence["snapshot_manifest"]["path"]
        manifest_ref = {
            "path": evidence["snapshot_manifest"]["path"],
            "sha256": _digest_file(manifest_path),
        }
        output_dir = f"analysis/reports/forward_capture_test/{registration['plan']['experiment_id']}"

        finalized = forward.finalize_fixed_candidate_observation(
            tmp_path,
            registration_ref,
            manifest_ref,
            output_dir=output_dir,
        )
        assert finalized["status"] == "OBSERVATION_COMPLETE"
        assert finalized["summary"]["status"] == "FORWARD_CAPTURE_CONTENT_PASS"
        assert finalized["shadow_observation_allowed"] is False
        assert finalized["live_eligibility"] == "BLOCKED"
        assert finalized["report_validation"]["status"] == "REPORT_CONTRACT_PASS"
        assert finalized["report_validation"]["observation_status"] == "COMPLETE"
        assert finalized["report_validation"]["research_status"] == "RESEARCH_MORE"
        report_path = tmp_path / finalized["research_report"]["path"]
        assert _digest_file(report_path) == finalized["research_report"]["sha256"]
        generated_report = gov.read(report_path)
        assert generated_report["forward_observation"]["forward_capture_evidence_artifact"] == finalized["capture"]
        assert gov.validate_report(generated_report, tmp_path) == finalized["report_validation"]
        result = gov.read(tmp_path / finalized["result"]["path"])
        assert result["status"] == "OBSERVATION_COMPLETE"
        assert result["forward_capture_evidence_artifact"] == finalized["capture"]
        assert "train_score" not in result
        assert "train_observations_artifact" not in result

        state = trial_receipts.get_trial_execution_state(tmp_path, registration)
        assert state["seal_status"] == "SEALED"
        assert len(state["claims"]) == len(state["outcomes"]) == 1
        assert state["outcomes"][0]["status"] == "OBSERVATION_COMPLETE"
        assert trial_receipts.get_sealed_trial_receipts(tmp_path, registration)["terminal"] is True

        plan = registration["plan"]
        receipt = state["claims"][0]
        report_finished = (finished_at + timedelta(minutes=2)).isoformat().replace("+00:00", "Z")
        artifact_dir = "analysis/reports/finalized_forward_report"
        baseline_ref = forward._write_capture_artifact(
            tmp_path, f"{artifact_dir}/baseline.json", {"comparison": "not_run"}
        )
        environment_ref = forward._write_capture_artifact(
            tmp_path, f"{artifact_dir}/environment.json", {"environment": "test"}
        )
        human_report_ref = forward._write_capture_artifact(
            tmp_path, f"{artifact_dir}/summary.json", {"summary": "prospective observation"}
        )
        blank_metrics = {
            "return_basis": "unlevered_fixed_notional_bps",
            "trade_count": 0,
            "net_bps": 0.0,
            "gross_winner_bps": 0.0,
            "gross_loser_bps": 0.0,
            "max_dd_bps": 0.0,
        }
        report = {
            "schema_version": "research_report_v2",
            "experiment_id": plan["experiment_id"],
            "candidate_id": plan["candidate_id"],
            "candidate_version": plan["candidate_version"],
            "registration": registration_ref,
            "trial_execution_seal_hash": state["seal_hash"],
            "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
            "candidate_family": plan["candidate_family"],
            "evaluated_periods": plan["evaluated_periods"],
            "started_at": registration["registered_at"],
            "finished_at": report_finished,
            "training_pnl_included_in_headline": False,
            "conclusion": "Forward observation capture is structurally complete; economics remain unresolved.",
            "forward_observation": {
                "status": "STRUCTURAL_CAPTURE_ONLY",
                "observation_start": plan["forward_observation_contract"]["observation_start"],
                "observation_end_exclusive": plan["forward_observation_contract"]["observation_end_exclusive"],
                "forward_capture_evidence_artifact": finalized["capture"],
                "ledger_artifact": finalized["ledger"],
            },
            "trials": [{
                "trial_id": receipt["trial_id"],
                "receipt": receipt,
                "status": "OBSERVATION_COMPLETE",
                "started_at": result["started_at"],
                "finished_at": result["finished_at"],
                "artifact": finalized["result"],
            }],
            "selected_trial_id": receipt["trial_id"],
            "artifacts": {
                "ledger": finalized["ledger"],
                "baseline_comparison": baseline_ref,
                "environment": environment_ref,
                "human_report": human_report_ref,
            },
            "metrics": {name: dict(blank_metrics) for name in ("evaluation", "holdout", "recent_120d")},
            "checks": {
                name: {"status": "NOT_VALIDATED", "reason": "historical research gate not run"}
                for name in gov.CHECKS
            },
        }
        report_result = gov.validate_report(report, tmp_path)
        assert report_result["status"] == "REPORT_CONTRACT_PASS"
        assert report_result["observation_status"] == "COMPLETE"
        assert report_result["research_status"] == "RESEARCH_MORE"
        assert report_result["shadow_observation_allowed"] is False
        assert report_result["live_eligibility"] == "BLOCKED"

        retry = forward.finalize_fixed_candidate_observation(
            tmp_path,
            registration_ref,
            manifest_ref,
            output_dir=output_dir,
        )
        assert retry["result"] == finalized["result"]
        assert retry["seal"]["seal_hash"] == finalized["seal"]["seal_hash"]
        assert retry["research_report"] == finalized["research_report"]
        assert retry["report_validation"] == finalized["report_validation"]

        monkeypatch.setattr(forward, "ROOT", tmp_path)
        exit_code = forward.main([
            "finalize",
            "--registration", registration_ref["path"],
            "--snapshot-manifest", manifest_ref["path"],
            "--output-dir", output_dir,
        ])
        assert exit_code == 0
        assert json.loads(capsys.readouterr().out)["status"] == "OBSERVATION_COMPLETE"
    finally:
        writer.close()


def test_finalize_recovers_after_capture_and_trial_result_publication_interruptions(
    tmp_path, monkeypatch
):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    try:
        manifest_path = _freeze_forward_snapshot(
            tmp_path, monkeypatch, start, end, folder="frozen_interrupted_publication"
        )
        registration_ref = {
            "path": registration_path.relative_to(tmp_path).as_posix(),
            "sha256": _digest_file(registration_path),
        }
        manifest_ref = {
            "path": manifest_path.relative_to(tmp_path).as_posix(),
            "sha256": _digest_file(manifest_path),
        }
        output_dir = f"analysis/reports/forward_capture_test/{registration['plan']['experiment_id']}"
        output_path = tmp_path / output_dir
        atomic_writer = forward._write_new_file_atomically

        def interrupt_capture(path, raw):
            if path.name == "capture.json":
                raise OSError("injected interruption before capture publication")
            return atomic_writer(path, raw)

        with monkeypatch.context() as patcher:
            patcher.setattr(forward, "_write_new_file_atomically", interrupt_capture)
            with pytest.raises(OSError, match="injected interruption"):
                forward.finalize_fixed_candidate_observation(
                    tmp_path, registration_ref, manifest_ref, output_dir=output_dir
                )
        assert not output_path.exists()

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        captured_at = datetime.fromisoformat(
            manifest["capture"]["completed_at"].replace("Z", "+00:00")
        )
        from analysis.strategy_factory import trial_receipts

        class ObservationClock(datetime):
            @classmethod
            def now(cls, tz=None):
                value = captured_at + timedelta(minutes=1)
                return value if tz is not None else value.replace(tzinfo=None)

        monkeypatch.setattr(trial_receipts, "datetime", ObservationClock)

        def interrupt_result(path, raw):
            if path.name == "trial_result.json":
                raise OSError("injected interruption before result publication")
            return atomic_writer(path, raw)

        with monkeypatch.context() as patcher:
            patcher.setattr(forward, "_write_new_file_atomically", interrupt_result)
            with pytest.raises(OSError, match="injected interruption"):
                forward.finalize_fixed_candidate_observation(
                    tmp_path, registration_ref, manifest_ref, output_dir=output_dir
                )
        assert (output_path / "ledger.json").is_file()
        assert (output_path / "capture.json").is_file()
        assert not (output_path / "trial_result.json").exists()
        assert trial_receipts.get_trial_execution_state(tmp_path, registration)["outcomes"] == []

        receipt_store = tmp_path.joinpath(
            *trial_receipts.STORE_PARTS, registration["plan"]["experiment_id"]
        )
        receipt_stage = receipt_store / ".outcomes.json.0123456789abcdef0123456789abcdef.tmp"
        receipt_stage.write_bytes(b"interrupted terminal outcome publication")

        def interrupt_research_report(path, raw):
            if path.name == "research_report.json":
                raise OSError("injected interruption before governance report publication")
            return atomic_writer(path, raw)

        with monkeypatch.context() as patcher:
            patcher.setattr(forward, "_write_new_file_atomically", interrupt_research_report)
            with pytest.raises(OSError, match="injected interruption before governance report"):
                forward.finalize_fixed_candidate_observation(
                    tmp_path, registration_ref, manifest_ref, output_dir=output_dir
                )
        assert trial_receipts.get_trial_execution_state(tmp_path, registration)["seal_status"] == "SEALED"
        assert not (output_path / "research_report.json").exists()

        recovered = forward.finalize_fixed_candidate_observation(
            tmp_path, registration_ref, manifest_ref, output_dir=output_dir
        )
        assert recovered["status"] == "OBSERVATION_COMPLETE"
        assert recovered["report_validation"]["status"] == "REPORT_CONTRACT_PASS"
        assert (output_path / "research_report.json").is_file()
        assert not receipt_stage.exists()
        assert trial_receipts.get_trial_execution_state(tmp_path, registration)["seal_status"] == "SEALED"
    finally:
        writer.close()


def test_forward_capture_rejects_missing_candidate_decision_before_publishing_artifacts(
    tmp_path, monkeypatch
):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    try:
        component = forward._CANDIDATES[0]["runtime_component"]
        writer.execute(
            "DELETE FROM runtime_events WHERE event_type='reference_setup_decision' "
            "AND candidate_version=? AND sleeve=? AND symbol='BTCUSDT' AND signal_candle_time=?",
            (forward.EXPECTED_VERSION, component, start.isoformat()),
        )
        writer.commit()
        post_db = tmp_path / "analysis/input/runtime_after_window.sqlite3"
        manifest_path = forward.freeze_sqlite_snapshot(
            post_db,
            "analysis/input/frozen_incomplete_window",
            root=tmp_path,
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        future_capture_time = end + timedelta(minutes=5)
        manifest["capture"]["completed_at"] = future_capture_time.isoformat()
        manifest["manifest_sha256"] = hashlib.sha256(
            forward._canonical_bytes({key: value for key, value in manifest.items() if key != "manifest_sha256"})
        ).hexdigest()
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(forward, "_utc_now", lambda: future_capture_time)

        with pytest.raises(ValueError, match="exact nine decisions"):
            forward.build_forward_capture_artifacts(
                tmp_path,
                {
                    "path": registration_path.relative_to(tmp_path).as_posix(),
                    "sha256": _digest_file(registration_path),
                },
                {
                    "path": manifest_path.relative_to(tmp_path).as_posix(),
                    "sha256": _digest_file(manifest_path),
                },
                output_dir="analysis/reports/forward_capture_test/incomplete",
            )
        assert not (tmp_path / "analysis/reports/forward_capture_test/incomplete").exists()
    finally:
        writer.close()


def test_forward_capture_rejects_rehashed_but_forged_ledger_content(tmp_path, monkeypatch):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    try:
        evidence = _freeze_and_build_forward_capture(
            tmp_path, monkeypatch, registration, registration_path, start, end
        )
        ledger_path = tmp_path / evidence["ledger"]["path"]
        ledger = gov.read(ledger_path)
        ledger["coverage"]["hourly_bars"] = 1
        ledger_path.write_text(json.dumps(ledger, sort_keys=True) + "\n", encoding="utf-8")
        ledger_ref = {"path": evidence["ledger"]["path"], "sha256": _digest_file(ledger_path)}

        capture_path = tmp_path / evidence["capture"]["path"]
        capture = gov.read(capture_path)
        capture["ledger_artifact"] = ledger_ref
        capture_path.write_text(json.dumps(capture, sort_keys=True) + "\n", encoding="utf-8")
        capture_ref = {"path": evidence["capture"]["path"], "sha256": _digest_file(capture_path)}

        with pytest.raises(ValueError, match="ledger content does not match"):
            forward.validate_forward_capture_evidence(
                tmp_path,
                capture_ref,
                registration=registration,
                ledger_ref=ledger_ref,
            )
    finally:
        writer.close()
