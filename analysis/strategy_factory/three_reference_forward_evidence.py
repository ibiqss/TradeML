"""Freeze a read-only shadow SQLite snapshot and pre-register forward checks.

This module does not execute a strategy or an experiment. A frozen SQLite
backup is a pre-registration baseline/context artifact only; captures made
after registration belong in future evidence and must never be added to the
immutable plan.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import sqlite3
import tempfile
from typing import Any
import uuid

from analysis.strategy_factory import research_governance as gov


ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONTRACT_REL = "analysis/strategy_factory/templates/three_reference_forward_source_contract.json"
PLAN_TEMPLATE_REL = "analysis/strategy_factory/templates/research_plan.template.json"
DEPLOYMENT_REL = "analysis/releases/three_reference_shadow_20260913_v5/deployment.json"
CATALOG_REL = "analysis/reports/strategy_surface_20260903.json"
PREP_REL = "analysis/reports/three_reference_runtime_prepare_20260908_v1"
RUNS_REL = "analysis/runs"
EXPECTED_VERSION = "three_reference_runtime_prepare_v1"
SNAPSHOT_SCHEMA_VERSION = "three_reference_forward_snapshot_v1"

_CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "slug": "long_frozen_core_69k",
        "runtime_component": "reference::long_frozen_core_69k::h48",
        "run_index": 0,
        "profile_index": 0,
        "profile_id": "three_reference_next_open_prepare_v1_0",
        "profile_horizon_bars": 48,
        "entry_latency_bars": 4,
        "max_label_horizon_bars": 96,
    },
    {
        "candidate_id": "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
        "slug": "short_causal_ranker_sideways_h96",
        "runtime_component": "reference::short_causal_ranker_sideways_h96::h96",
        "run_index": 1,
        "profile_index": 1,
        "profile_id": "three_reference_next_open_prepare_v1_1",
        "profile_horizon_bars": 96,
        "entry_latency_bars": 0,
        "max_label_horizon_bars": 96,
    },
    {
        "candidate_id": "SHORT_CAUSAL_RANKER_TRANSITION_H96",
        "slug": "short_causal_ranker_transition_h96",
        "runtime_component": "reference::short_causal_ranker_transition_h96::h96",
        "run_index": 2,
        "profile_index": 2,
        "profile_id": "three_reference_next_open_prepare_v1_2",
        "profile_horizon_bars": 96,
        "entry_latency_bars": 0,
        "max_label_horizon_bars": 96,
    },
)
_FORWARD_SLUGS = {
    "LONG_FROZEN_CORE_69K": "long",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": "sideways",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": "transition",
}


def _forward_experiment_id(candidate_id: str, observation_start: datetime) -> str:
    try:
        slug = _FORWARD_SLUGS[candidate_id]
    except KeyError as exc:
        raise ValueError(f"unsupported fixed candidate: {candidate_id}") from exc
    return (
        f"three_ref_fwd_{slug}_"
        f"{observation_start.strftime('%Y%m%dT%H%M%SZ').lower()}_v2"
    )

_CODE_INPUTS = (
    "analysis/strategy_factory/research_governance.py",
    "analysis/strategy_factory/trial_receipts.py",
    "analysis/strategy_factory/decision_trace.py",
    "analysis/strategy_factory/registered_trial_inputs.py",
    "analysis/strategy_factory/research_orchestrator.py",
    "analysis/strategy_factory/three_reference_forward_evidence.py",
    "analysis/strategy_factory/three_reference_source_lineage.py",
    "analysis/pipeline_contracts.py",
    "live_trading/core/frozen_model.py",
    "live_trading/core/reference_batch.py",
    "live_trading/core/reference_contract.py",
    "live_trading/core/reference_decision_evidence.py",
    "live_trading/core/entry_schedule.py",
    "live_trading/core/reference_exit.py",
    "live_trading/core/reference_features.py",
    "live_trading/core/reference_flow_stream.py",
    "live_trading/core/reference_live_sources.py",
    "live_trading/core/reference_observation_cycle.py",
    "live_trading/core/reference_quotes.py",
    "live_trading/core/reference_market_store.py",
    "live_trading/core/reference_portfolio.py",
    "live_trading/core/reference_sources.py",
    "live_trading/core/research_paper.py",
    "live_trading/core/runtime_store.py",
    "live_trading/core/sqlite_connection.py",
    "live_trading/strategies/three_reference.py",
)

_EXECUTABLE_SOURCE_PATHS = {
    "signal": "live_trading/strategies/three_reference.py",
    "entry": "live_trading/core/entry_schedule.py",
    "suppression": "live_trading/core/research_paper.py",
    "exit": "live_trading/core/reference_exit.py",
    "sizing": "live_trading/core/reference_portfolio.py",
    "risk": "live_trading/core/reference_portfolio.py",
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_utc(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO-8601 timestamp with timezone")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO-8601 timestamp with timezone") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable JSON artifact: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _resolve_under_root(root: Path, path_value: str | Path) -> Path:
    path = Path(path_value)
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("artifact/output must remain inside the project root")
    return resolved


def _relative(root: Path, path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("artifact must remain inside the project root")
    return resolved.relative_to(root.resolve()).as_posix()


def _file_ref(root: Path, rel: str, role: str) -> dict[str, str]:
    path = _resolve_under_root(root, rel)
    if not path.is_file():
        raise ValueError(f"required pinned artifact is missing: {rel}")
    return {"role": role, "path": _relative(root, path), "sha256": _sha256_file(path)}


def _verify_declared_file(root: Path, rel: str, declared_sha256: Any, label: str) -> dict[str, str]:
    if not isinstance(declared_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", declared_sha256):
        raise ValueError(f"{label} SHA-256 is missing or invalid")
    path = _resolve_under_root(root, rel)
    if not path.is_file() or _sha256_file(path) != declared_sha256:
        raise ValueError(f"{label} missing or hash mismatch: {rel}")
    return {"role": "execution", "path": _relative(root, path), "sha256": declared_sha256}


def _verify_deployed_bundle(
    root: Path,
    candidate: dict[str, Any],
    deployed: dict[str, Any],
    *,
    runtime_run_dir: str,
    profile: dict[str, Any],
    recipe_ref: dict[str, Any],
    recipe_path: Path,
    run_manifest_path: Path,
) -> tuple[Path, Path, list[dict[str, str]]]:
    expected_bundle_rel = f"{runtime_run_dir}/shadow_bundle.json"
    deployment_bundle_rel = expected_bundle_rel.removeprefix("analysis/")
    if deployed.get("bundle_path") != deployment_bundle_rel:
        raise ValueError(f"deployed bundle path mismatch: {candidate['candidate_id']}")
    bundle_path = _resolve_under_root(root, expected_bundle_rel)
    bundle = _json_read(bundle_path)
    bundle_hash = deployed.get("bundle_hash")
    if (
        not isinstance(bundle_hash, str)
        or not re.fullmatch(r"[0-9a-f]{64}", bundle_hash)
        or bundle.get("bundle_hash") != bundle_hash
        or gov.digest({key: value for key, value in bundle.items() if key != "bundle_hash"}) != bundle_hash
    ):
        raise ValueError(f"deployed shadow bundle hash mismatch: {candidate['candidate_id']}")
    if (
        bundle.get("candidate_id") != candidate["candidate_id"]
        or bundle.get("candidate_version") != EXPECTED_VERSION
        or bundle.get("component") != candidate["runtime_component"]
    ):
        raise ValueError(f"deployed shadow bundle identity/component mismatch: {candidate['candidate_id']}")
    if bundle.get("execution_profile") != profile or profile.get("profile_id") != candidate["profile_id"]:
        raise ValueError(f"deployed shadow bundle execution profile mismatch: {candidate['candidate_id']}")
    parameters = bundle.get("strategy_parameters")
    if not isinstance(parameters, dict):
        raise ValueError(f"deployed shadow bundle parameters missing: {candidate['candidate_id']}")
    execution_policy = parameters.get("execution_policy")
    if (
        bundle.get("live_execution_enabled") is not False
        or not isinstance(execution_policy, dict)
        or execution_policy.get("live_execution_enabled") is not False
    ):
        raise ValueError(f"live execution must remain disabled: {candidate['candidate_id']}")

    manifest = _json_read(run_manifest_path)
    run = manifest.get("run")
    if not isinstance(run, dict):
        raise ValueError(f"deployed artifact manifest run missing: {candidate['candidate_id']}")
    if (
        run.get("candidate_id") != candidate["candidate_id"]
        or run.get("candidate_version") != EXPECTED_VERSION
        or run.get("execution_profile_id") != candidate["profile_id"]
        or manifest.get("execution_profile") != profile
        or run.get("parameter_hash") != gov.digest(parameters)
        or bundle.get("artifact_manifest_hash")
        != gov.digest({"run": run, "artifacts": run.get("artifacts", [])})
    ):
        raise ValueError(f"deployed bundle/artifact manifest mismatch: {candidate['candidate_id']}")

    bundle_recipe = parameters.get("recipe_artifact")
    expected_recipe_rel = f"{runtime_run_dir}/artifacts/recipe.json"
    if (
        not isinstance(bundle_recipe, dict)
        or bundle_recipe.get("path") != "artifacts/recipe.json"
        or bundle_recipe.get("sha256") != recipe_ref.get("sha256")
    ):
        raise ValueError(f"deployed recipe reference mismatch: {candidate['candidate_id']}")
    deployed_recipe_path = _resolve_under_root(root, expected_recipe_rel)
    recipe_input = _verify_declared_file(root, expected_recipe_rel, bundle_recipe.get("sha256"), "deployed recipe")
    if _sha256_file(recipe_path) != recipe_ref.get("sha256"):
        raise ValueError(f"blueprint recipe hash mismatch: {candidate['candidate_id']}")

    immutable = manifest.get("immutable_artifacts")
    if not isinstance(immutable, list):
        raise ValueError(f"deployed artifact manifest immutable artifacts missing: {candidate['candidate_id']}")
    manifest_artifacts = {
        item.get("path"): item
        for item in immutable
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }

    def verify_manifest_artifact(rel: str, expected_hash: str, label: str) -> dict[str, str]:
        item = manifest_artifacts.get(rel)
        if not isinstance(item, dict) or item.get("sha256") != expected_hash:
            raise ValueError(f"{label} is missing or differs from artifact manifest: {rel}")
        return _verify_declared_file(root, rel, item.get("sha256"), label)

    artifacts = [
        _verify_declared_file(root, _relative(root, bundle_path), _sha256_file(bundle_path), "deployed bundle"),
        _verify_declared_file(root, _relative(root, recipe_path), recipe_ref.get("sha256"), "blueprint recipe"),
        recipe_input,
    ]
    model_artifacts = parameters.get("model_artifacts")
    expected_models: set[str] = set()
    if candidate["candidate_id"].startswith("SHORT_"):
        if not isinstance(model_artifacts, dict) or set(model_artifacts) != {"BTC", "ETH", "SOL"}:
            raise ValueError(f"deployed short model roster mismatch: {candidate['candidate_id']}")
        for symbol in ("BTC", "ETH", "SOL"):
            ref = model_artifacts[symbol]
            json_rel = f"{runtime_run_dir}/artifacts/{symbol}_production.json"
            joblib_rel = f"{runtime_run_dir}/artifacts/{symbol}_production.joblib"
            expected_models.update({json_rel, joblib_rel})
            if not isinstance(ref, dict) or ref.get("path") != f"artifacts/{symbol}_production.json":
                raise ValueError(f"deployed {symbol} model reference mismatch: {candidate['candidate_id']}")
            json_input = _verify_declared_file(root, json_rel, ref.get("sha256"), f"{symbol} production model")
            model = _json_read(_resolve_under_root(root, json_rel))
            if (
                model.get("candidate_id") != candidate["candidate_id"]
                or model.get("candidate_version") != EXPECTED_VERSION
                or model.get("symbol") != symbol
            ):
                raise ValueError(f"deployed {symbol} model identity mismatch: {candidate['candidate_id']}")
            model_file = model.get("model_artifact")
            if not isinstance(model_file, dict) or model_file.get("path") != f"{symbol}_production.joblib":
                raise ValueError(f"deployed {symbol} model file reference mismatch: {candidate['candidate_id']}")
            joblib_input = _verify_declared_file(root, joblib_rel, model_file.get("sha256"), f"{symbol} model file")
            verify_manifest_artifact(json_rel, ref["sha256"], f"{symbol} production model")
            verify_manifest_artifact(joblib_rel, model_file["sha256"], f"{symbol} model file")
            artifacts.extend((json_input, joblib_input))
    elif model_artifacts not in (None, {}):
        raise ValueError(f"unexpected model artifacts for non-model candidate: {candidate['candidate_id']}")

    model_manifest_paths = {
        path for path in manifest_artifacts
        if path.endswith("_production.json") or path.endswith("_production.joblib")
    }
    if model_manifest_paths != expected_models:
        raise ValueError(f"artifact manifest model roster mismatch: {candidate['candidate_id']}")
    verify_manifest_artifact(expected_recipe_rel, str(bundle_recipe["sha256"]), "deployed recipe")
    return bundle_path, deployed_recipe_path, artifacts


def _load_contract(root: Path) -> tuple[Path, dict[str, Any], str]:
    path = _resolve_under_root(root, SOURCE_CONTRACT_REL)
    payload = _json_read(path)
    if payload.get("schema_version") != "three_reference_forward_source_contract_v1":
        raise ValueError("unsupported three-reference source contract")
    if payload.get("candidate_version") != EXPECTED_VERSION:
        raise ValueError("source contract candidate version drift")
    candidates = payload.get("candidates")
    expected = {(item["candidate_id"], item["runtime_component"]) for item in _CANDIDATES}
    actual = {
        (item.get("candidate_id"), item.get("component"))
        for item in candidates or []
        if isinstance(item, dict)
    }
    if actual != expected or len(candidates or []) != len(expected):
        raise ValueError("source contract candidate roster/component mismatch")
    return path, payload, _sha256_file(path)


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_names(connection: sqlite3.Connection) -> list[str]:
    return [
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]


def _schema_fingerprint(connection: sqlite3.Connection) -> tuple[str, list[dict[str, Any]]]:
    rows = connection.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master "
        "WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
    ).fetchall()
    schema = [
        {"type": row[0], "name": row[1], "table": row[2], "sql": row[3]}
        for row in rows
    ]
    return _sha256_bytes(_canonical_bytes(schema)), schema


def _runtime_store_version(connection: sqlite3.Connection) -> str:
    row = connection.execute(
        "SELECT value FROM runtime_meta WHERE key='schema_version'"
    ).fetchone()
    if not row or not isinstance(row[0], str):
        raise ValueError("runtime_meta.schema_version is missing")
    return row[0]


def _check_runtime_schema(connection: sqlite3.Connection, contract: dict[str, Any]) -> None:
    sqlite_contract = contract["sqlite_source"]
    names = set(_table_names(connection))
    missing_tables = sorted(set(sqlite_contract["required_tables"]) - names)
    if missing_tables:
        raise ValueError("required runtime tables missing: " + ",".join(missing_tables))
    for table, required_columns in sqlite_contract["required_columns"].items():
        columns = {
            row[1]
            for row in connection.execute(f"PRAGMA table_info({_quote_identifier(table)})")
        }
        missing = sorted(set(required_columns) - columns)
        if missing:
            raise ValueError(f"runtime schema drift in {table}: {','.join(missing)}")
    version = _runtime_store_version(connection)
    if version != sqlite_contract["required_store_schema_version"]:
        raise ValueError(f"runtime store schema mismatch: {version}")


def _parse_bar_time(value: str) -> datetime | None:
    try:
        result = _parse_utc(value, "bar timestamp")
    except ValueError:
        return None
    if result.minute or result.second or result.microsecond:
        return None
    return result


def _source_watermarks(
    connection: sqlite3.Connection,
    contract: dict[str, Any],
    runtime_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize the frozen DB only; no source-side watermark can race the copy."""

    config = contract["shared_complete_cutoff"]
    candidate_version = contract["candidate_version"]
    candidate_by_component = {
        item["runtime_component"]: item["candidate_id"] for item in _CANDIDATES
    }
    symbol_names = sorted({
        symbol
        for item in contract["candidates"]
        for symbol in item["symbol_scope"]
    })
    required_keys = {
        (component, symbol)
        for component in candidate_by_component
        for symbol in symbol_names
    }

    table_counts = {
        name: int(connection.execute(f"SELECT COUNT(*) FROM {_quote_identifier(name)}").fetchone()[0])
        for name in _table_names(connection)
    }

    event_aggregate = connection.execute(
        "SELECT event_type, COUNT(*), MIN(event_time), MAX(event_time), "
        "MAX(ingested_at), MAX(monotonic_sequence) "
        "FROM runtime_events GROUP BY event_type ORDER BY event_type"
    ).fetchall()
    event_watermarks = [
        {
            "event_type": row[0],
            "count": int(row[1]),
            "first_event_time": row[2],
            "last_event_time": row[3],
            "last_ingested_at": row[4],
            "max_monotonic_sequence": int(row[5]) if row[5] is not None else None,
        }
        for row in event_aggregate
    ]
    overall = connection.execute(
        "SELECT COUNT(*), MIN(event_time), MAX(event_time), MAX(ingested_at), "
        "MIN(monotonic_sequence), MAX(monotonic_sequence) FROM runtime_events"
    ).fetchone()
    runtime_ids = [
        row[0]
        for row in connection.execute(
            "SELECT DISTINCT runtime_id FROM runtime_events ORDER BY runtime_id"
        )
    ]

    snapshot_rows = connection.execute(
        "SELECT candle_time, symbol, COUNT(*), COUNT(DISTINCT input_hash), "
        "MAX(input_hash), MAX(created_at), MAX(snapshot_id), MAX(payload_json) "
        "FROM candle_input_snapshots WHERE runtime_id=? GROUP BY candle_time, symbol",
        (runtime_id,),
    ).fetchall()
    snapshots_by_time: dict[datetime, dict[str, dict[str, Any]]] = {}
    latest_snapshot_by_symbol: dict[str, dict[str, Any] | None] = {s: None for s in symbol_names}
    from analysis.strategy_factory.three_reference_source_lineage import (
        SnapshotPayloadError,
        decode_snapshot_payload,
    )

    for stamp, symbol, count, hash_count, input_hash, receipt, snapshot_id, payload_json in snapshot_rows:
        parsed = _parse_bar_time(stamp)
        if parsed is None or symbol not in latest_snapshot_by_symbol:
            continue
        payload_verified = False
        if count == 1 and hash_count == 1 and input_hash and receipt:
            try:
                decode_snapshot_payload(
                    payload_json,
                    input_hash=input_hash,
                    snapshot_id=snapshot_id or "",
                    runtime_id=runtime_id,
                    symbol=symbol,
                    candle_time=stamp,
                    created_at=receipt,
                )
                payload_verified = True
            except (SnapshotPayloadError, TypeError, ValueError):
                payload_verified = False
        item = {
            "candle_time": stamp,
            "row_count": int(count),
            "distinct_input_hashes": int(hash_count),
            "input_hash": input_hash,
            "latest_received_at": receipt,
            "snapshot_id": snapshot_id,
            "payload_verified": payload_verified,
        }
        current = latest_snapshot_by_symbol[symbol]
        if current is None or parsed > _parse_bar_time(current["candle_time"]):
            latest_snapshot_by_symbol[symbol] = item
        if count == 1 and hash_count == 1 and input_hash and receipt and payload_verified:
            snapshots_by_time.setdefault(parsed, {})[symbol] = item

    decision_rows = connection.execute(
        "SELECT signal_candle_time, symbol, sleeve, COUNT(*), MIN(event_time), "
        "MAX(event_time), MAX(ingested_at), MAX(monotonic_sequence), MAX(payload_hash), MAX(payload_json) "
        "FROM runtime_events WHERE runtime_id=? AND event_type=? AND candidate_version=? "
        "GROUP BY signal_candle_time, symbol, sleeve",
        (runtime_id, config["decision_type"], candidate_version),
    ).fetchall()
    decisions_by_time: dict[datetime, dict[tuple[str, str], dict[str, Any]]] = {}
    latest_decision_by_pair: dict[str, dict[str, Any] | None] = {
        f"{candidate_id}:{symbol}": None
        for component, candidate_id in candidate_by_component.items()
        for symbol in symbol_names
    }
    for stamp, symbol, component, count, first_event, last_event, receipt, sequence, payload_hash, payload_json in decision_rows:
        parsed = _parse_bar_time(stamp or "")
        if parsed is None or symbol not in symbol_names or component not in candidate_by_component:
            continue
        pair_key = (component, symbol)
        candidate_id = candidate_by_component[component]
        try:
            raw_payload = json.loads(payload_json or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            raw_payload = {}
        payload_hash_verified = (
            isinstance(raw_payload, dict)
            and isinstance(payload_hash, str)
            and _sha256_bytes(_canonical_bytes(raw_payload)) == payload_hash
        )
        event_payload = raw_payload.get("event", raw_payload) if isinstance(raw_payload, dict) else {}
        payload_identity_ok = (
            isinstance(event_payload, dict)
            and event_payload.get("candidate_id") == candidate_id
            and event_payload.get("candidate_version") == candidate_version
            and event_payload.get("component") == component
            and event_payload.get("symbol") == symbol
            and event_payload.get("signal_time") == stamp
            and isinstance(event_payload.get("feature_snapshot_sha256"), str)
        )
        latest_key = f"{candidate_id}:{symbol}"
        item = {
            "signal_candle_time": stamp,
            "candidate_id": candidate_id,
            "candidate_version": candidate_version,
            "symbol": symbol,
            "component": component,
            "row_count": int(count),
            "first_event_time": first_event,
            "last_event_time": last_event,
            "latest_received_at": receipt,
            "max_monotonic_sequence": int(sequence) if sequence is not None else None,
            "payload_hash": payload_hash,
            "payload_hash_verified": payload_hash_verified,
            "feature_snapshot_sha256": event_payload.get("feature_snapshot_sha256") if payload_identity_ok else None,
            "payload_identity_verified": payload_identity_ok,
        }
        current = latest_decision_by_pair[latest_key]
        if current is None or parsed > _parse_bar_time(current["signal_candle_time"]):
            latest_decision_by_pair[latest_key] = item
        if (
            count == 1
            and first_event
            and last_event
            and receipt
            and sequence is not None
            and payload_hash_verified
            and payload_identity_ok
        ):
            decisions_by_time.setdefault(parsed, {})[pair_key] = item

    complete_times: list[datetime] = []
    cutoff_inputs: dict[str, Any] = {}
    for bar_time in sorted(set(snapshots_by_time) & set(decisions_by_time)):
        snaps = snapshots_by_time[bar_time]
        decisions = decisions_by_time[bar_time]
        if set(snaps) != set(symbol_names) or set(decisions) != required_keys:
            continue
        if any(
            decisions[(component, symbol)]["feature_snapshot_sha256"]
            != snaps[symbol]["input_hash"]
            for component, symbol in required_keys
        ):
            continue
        complete_times.append(bar_time)
    if complete_times:
        cutoff_time = complete_times[-1]
        contiguous = {cutoff_time}
        cursor = cutoff_time - timedelta(seconds=int(config["bar_seconds"]))
        complete_set = set(complete_times)
        while cursor in complete_set:
            contiguous.add(cursor)
            cursor -= timedelta(seconds=int(config["bar_seconds"]))
        cutoff_inputs = {
            "snapshots": {
                symbol: snapshots_by_time[cutoff_time][symbol]
                for symbol in symbol_names
            },
            "decisions": [
                decisions_by_time[cutoff_time][key]
                for key in sorted(required_keys)
            ],
        }
        cutoff = {
            "status": "VERIFIED",
            "latest_shared_complete_candle_time": _iso(cutoff_time),
            "contiguous_start_candle_time": _iso(min(contiguous)),
            "contiguous_complete_hourly_bars": len(contiguous),
            "required_symbol_snapshot_count": len(symbol_names),
            "observed_symbol_snapshot_count": len(snaps),
            "required_candidate_symbol_decision_count": len(required_keys),
            "observed_candidate_symbol_decision_count": len(decisions),
            "cutoff_input_hashes": cutoff_inputs,
        }
    else:
        cutoff = {
            "status": "NO_SHARED_COMPLETE_BOUNDARY",
            "latest_shared_complete_candle_time": None,
            "contiguous_start_candle_time": None,
            "contiguous_complete_hourly_bars": 0,
            "required_symbol_snapshot_count": len(symbol_names),
            "observed_symbol_snapshot_count": 0,
            "required_candidate_symbol_decision_count": len(required_keys),
            "observed_candidate_symbol_decision_count": 0,
            "cutoff_input_hashes": {},
        }

    latest_snapshot_times = [
        value["candle_time"] for value in latest_snapshot_by_symbol.values() if value
    ]
    latest_decision_times = [
        value["signal_candle_time"] for value in latest_decision_by_pair.values() if value
    ]
    watermarks = {
        "runtime_ids": runtime_ids,
        "runtime_id_captured": runtime_id,
        "runtime_event_count": int(overall[0] or 0),
        "first_event_time": overall[1],
        "last_event_time": overall[2],
        "last_ingested_at": overall[3],
        "min_monotonic_sequence": int(overall[4]) if overall[4] is not None else None,
        "max_monotonic_sequence": int(overall[5]) if overall[5] is not None else None,
        "event_types": event_watermarks,
        "latest_snapshot_by_symbol": latest_snapshot_by_symbol,
        "latest_decision_by_candidate_symbol": latest_decision_by_pair,
        "latest_any_snapshot_time": max(latest_snapshot_times) if latest_snapshot_times else None,
        "latest_any_decision_time": max(latest_decision_times) if latest_decision_times else None,
        "shared_complete_boundary_count": len(complete_times),
    }
    return watermarks, cutoff


def _capture_json_bytes(root: Path, reference: Any, label: str) -> tuple[Path, dict[str, Any]]:
    path, raw = gov._read_verified_bytes(root, reference, label)
    value = gov._parse_json_bytes(raw, label)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return path, value


def _canonical_runtime_symbol(value: Any) -> str:
    if not isinstance(value,str) or not value.strip():
        raise ValueError('semantic decision symbol is invalid')
    symbol=value.strip().upper().replace('/','').replace(':USDT','')
    return symbol if symbol.endswith('USDT') else symbol+'USDT'


_SUPPORTED_RUNTIME_SYMBOLS = frozenset({'BTCUSDT', 'ETHUSDT', 'SOLUSDT'})


def _registered_runtime_symbol(value: Any) -> str | None:
    try:
        symbol = _canonical_runtime_symbol(value)
    except ValueError:
        return None
    return symbol if symbol in _SUPPORTED_RUNTIME_SYMBOLS else None


def _semantic_decision_id(identity: Any, symbol: Any, signal_time: Any) -> str:
    allowed={'candidate_id','candidate_version','component','bundle_id','bundle_hash'}
    if (not isinstance(identity,dict) or not {'candidate_id','candidate_version','component'}.issubset(identity)
            or set(identity)-allowed or any(not isinstance(value,str) or not value for value in identity.values())):
        raise ValueError('semantic decision strategy identity is invalid')
    semantic={
        'schema_version':'reference_semantic_decision_v1',
        'strategy_identity':identity,
        'symbol':_canonical_runtime_symbol(symbol),
        'signal_candle_time':_iso(_parse_utc(signal_time,'semantic decision signal time')),
    }
    return _sha256_bytes(_canonical_bytes(semantic))


def _paper_intent_id(decision_id: Any) -> str:
    if not isinstance(decision_id,str) or not re.fullmatch(r'[0-9a-f]{64}',decision_id):
        raise ValueError('semantic decision id is invalid')
    return 'paper-intent-v1:'+_sha256_bytes(('paper-intent-v1:'+decision_id).encode('ascii'))


def _lifecycle_event_payload(
    payload: dict[str, Any], lifecycle_state_name: Any, event_type: str
) -> dict[str, Any]:
    """Unwrap runtime_store lifecycle snapshots while accepting older flat events."""

    envelope_fields = {"pending", "open", "event"}
    if not envelope_fields.intersection(payload):
        return payload
    if not envelope_fields.issubset(payload):
        raise ValueError("forward capture lifecycle event envelope is malformed")

    pending = payload["pending"]
    open_position = payload["open"]
    event = payload["event"]
    if (
        (pending is not None and not isinstance(pending, dict))
        or (open_position is not None and not isinstance(open_position, dict))
        or not isinstance(event, dict)
        or (pending is not None and open_position is not None)
    ):
        raise ValueError("forward capture lifecycle event envelope is malformed")
    expected_state = (
        "OPEN" if open_position is not None
        else "PENDING" if pending is not None
        else "FLAT"
    )
    if lifecycle_state_name != expected_state:
        raise ValueError("forward capture lifecycle event envelope state mismatch")
    if event_type == "research_paper_entry" and (
        lifecycle_state_name != "OPEN" or open_position is None or pending is not None
    ):
        raise ValueError("forward capture entry event lacks its OPEN lifecycle snapshot")
    if event_type == "research_paper_signal_queued" and (
        lifecycle_state_name != "PENDING" or pending is None or open_position is not None
    ):
        raise ValueError("forward capture queued signal lacks its PENDING lifecycle snapshot")
    if event_type == "research_paper_exit" and (
        lifecycle_state_name != "FLAT" or pending is not None or open_position is not None
    ):
        raise ValueError("forward capture exit event lacks its FLAT lifecycle snapshot")

    def same_text(field: str) -> bool:
        event_value = event.get(field)
        position_value = (open_position if open_position is not None else pending).get(field)
        return (
            isinstance(event_value, str)
            and bool(event_value.strip())
            and isinstance(position_value, str)
            and bool(position_value.strip())
            and event_value.strip() == position_value.strip()
        )

    def same_side() -> bool:
        event_side = event.get("side")
        position_side = (open_position if open_position is not None else pending).get("side")
        return (
            isinstance(event_side, str)
            and isinstance(position_side, str)
            and event_side.strip().upper() in {"LONG", "SHORT"}
            and event_side.strip().upper() == position_side.strip().upper()
        )

    def normalized_symbol(value: Any) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        normalized = value.strip().upper().replace("/", "").replace(":USDT", "")
        return normalized[:-4] if normalized.endswith("USDT") else normalized

    def normalized_time(value: Any) -> datetime | None:
        try:
            return _parse_utc(value, "lifecycle envelope timestamp")
        except ValueError:
            return None

    def normalized_price(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        price = float(value)
        return price if math.isfinite(price) and price > 0 else None

    if open_position is not None and event_type == "research_paper_entry":
        event_time = normalized_time(event.get("entry_time"))
        position_time = normalized_time(open_position.get("entry_time"))
        event_signal_time = normalized_time(event.get("signal_time"))
        position_signal_time = normalized_time(open_position.get("signal_time"))
        event_price = normalized_price(event.get("entry_price"))
        position_price = normalized_price(open_position.get("entry_price"))
        if (
            any(not same_text(field) for field in ("candidate_id", "candidate_version", "component"))
            or normalized_symbol(event.get("symbol")) is None
            or normalized_symbol(event.get("symbol")) != normalized_symbol(open_position.get("symbol"))
            or not same_side()
            or (event.get('decision_id') is not None and event.get('decision_id')!=open_position.get('decision_id'))
            or (event.get('paper_intent_id') is not None and event.get('paper_intent_id')!=open_position.get('paper_intent_id'))
            or (event.get('observed_entry_fill') is not None and event.get('observed_entry_fill')!=open_position.get('observed_entry_fill'))
            or event_time is None
            or event_time != position_time
            or event_signal_time is None
            or event_signal_time != position_signal_time
            or event_price is None
            or position_price is None
            or not math.isclose(event_price, position_price, rel_tol=0.0, abs_tol=1e-10)
        ):
            raise ValueError("forward capture lifecycle event envelope disagrees with entry")
    elif pending is not None and event_type == "research_paper_signal_queued":
        event_time = normalized_time(event.get("signal_time"))
        pending_time = normalized_time(pending.get("signal_time"))
        if (
            any(not same_text(field) for field in ("candidate_id", "candidate_version", "component"))
            or normalized_symbol(event.get("symbol")) is None
            or normalized_symbol(event.get("symbol")) != normalized_symbol(pending.get("symbol"))
            or not same_side()
            or (event.get('decision_id') is not None and event.get('decision_id')!=pending.get('decision_id'))
            or (event.get('paper_intent_id') is not None and event.get('paper_intent_id')!=pending.get('paper_intent_id'))
            or event_time is None
            or event_time != pending_time
        ):
            raise ValueError("forward capture lifecycle event envelope disagrees with queued signal")
    return event


def _event_payload_row(row: tuple[Any, ...], *, candidate: dict[str, Any]) -> dict[str, Any]:
    (
        event_id, run_id, candidate_version, lifecycle_key, sleeve, symbol,
        signal_candle_time, event_type, event_time, ingested_at, sequence,
        payload_hash, payload_json, lifecycle_state_name,
    ) = row
    try:
        payload = json.loads(payload_json)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("forward capture contains malformed runtime event JSON") from exc
    canonical_symbol = _registered_runtime_symbol(symbol)
    if not isinstance(payload, dict) or payload_hash != _sha256_bytes(_canonical_bytes(payload)):
        raise ValueError("forward capture runtime event payload hash mismatch")
    if (
        candidate_version != EXPECTED_VERSION
        or sleeve != candidate["runtime_component"]
        or canonical_symbol is None
        or not isinstance(run_id, str) or not run_id.strip()
    ):
        raise ValueError("forward capture runtime event identity mismatch")
    signal_at = _parse_utc(signal_candle_time, "runtime event signal_candle_time")
    event_at = _parse_utc(event_time, "runtime event event_time")
    ingested = _parse_utc(ingested_at, "runtime event ingested_at")
    if signal_at.minute or signal_at.second or signal_at.microsecond or not signal_at <= event_at <= ingested:
        raise ValueError("forward capture runtime event chronology is invalid")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise ValueError("forward capture runtime event sequence is invalid")
    if event_type == "reference_setup_decision":
        event_payload = payload
        expected = {
            "candidate_id": candidate["candidate_id"],
            "candidate_version": EXPECTED_VERSION,
            "component": candidate["runtime_component"],
            "signal_time": signal_candle_time,
        }
        if any(payload.get(key) != value for key, value in expected.items()):
            raise ValueError("forward capture decision payload identity mismatch")
        if _registered_runtime_symbol(payload.get("symbol")) != canonical_symbol:
            raise ValueError("forward capture decision payload symbol mismatch")
        if not isinstance(payload.get("feature_snapshot_sha256"), str):
            raise ValueError("forward capture decision lacks its feature snapshot hash")
        if payload.get("signal") not in (None, "LONG", "SHORT"):
            raise ValueError("forward capture decision has an unsupported signal")
        if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
            raise ValueError("forward capture decision lacks a reason")
        if 'decision_id' in payload:
            if payload.get('decision_id')!=_semantic_decision_id(
                    payload.get('strategy_identity'),symbol,signal_candle_time):
                raise ValueError('forward capture semantic decision id mismatch')
            if payload.get('strategy_identity',{}).get('candidate_id')!=candidate['candidate_id'] or payload.get('strategy_identity',{}).get('candidate_version')!=EXPECTED_VERSION or payload.get('strategy_identity',{}).get('component')!=candidate['runtime_component']:
                raise ValueError('forward capture decision strategy identity mismatch')
            expected_intent=(_paper_intent_id(payload['decision_id'])
                             if payload.get('signal') in {'LONG','SHORT'} else None)
            if payload.get('paper_intent_id')!=expected_intent:
                raise ValueError('forward capture decision paper intent mismatch')
        elif payload.get('paper_intent_id') is not None or payload.get('strategy_identity') is not None:
            raise ValueError('forward capture decision semantic identity is incomplete')
    else:
        event_payload = _lifecycle_event_payload(payload, lifecycle_state_name, event_type)
        if (
            event_payload.get("candidate_id") != candidate["candidate_id"]
            or event_payload.get("candidate_version") != EXPECTED_VERSION
            or event_payload.get("component") != candidate["runtime_component"]
            or event_payload.get("signal_time") != signal_candle_time
            or not isinstance(lifecycle_key, str)
            or not lifecycle_key.strip()
        ):
            raise ValueError("forward capture lifecycle payload identity mismatch")
        if _registered_runtime_symbol(event_payload.get("symbol")) != canonical_symbol:
            raise ValueError("forward capture lifecycle payload symbol mismatch")
        observed=(event_payload.get('execution_class')=='OBSERVED_QUOTE_PAPER'
                  or event_payload.get('observation_mode')=='RAW_FIXED_NOTIONAL'
                  or isinstance(event_payload.get('observed_entry_fill'),dict)
                  or isinstance(event_payload.get('observed_exit_fill'),dict))
        if observed:
            decision_id=event_payload.get('decision_id')
            intent_id=event_payload.get('paper_intent_id')
            if (not isinstance(decision_id,str) or not re.fullmatch(r'[0-9a-f]{64}',decision_id)
                    or intent_id!=_paper_intent_id(decision_id)
                    or event_payload.get('exchange_execution') is not False
                    or event_payload.get('live_eligible') is not False):
                raise ValueError('forward capture observed paper lifecycle identity/eligibility mismatch')
            for fill_name in ('observed_entry_fill','observed_exit_fill'):
                fill=event_payload.get(fill_name)
                if fill is None:
                    continue
                if (not isinstance(fill,dict) or fill.get('decision_id')!=decision_id
                        or fill.get('paper_intent_id')!=intent_id
                        or fill.get('exchange_execution') is not False):
                    raise ValueError('forward capture observed fill decision linkage mismatch')
                if fill.get('fill_type')=='OBSERVED_QUOTE_PAPER':
                    if (not isinstance(fill.get('source_quote_snapshot_id'),str)
                            or not re.fullmatch(r'[0-9a-f]{64}',str(fill.get('source_quote_sha256') or ''))):
                        raise ValueError('forward capture observed quote fill lacks source snapshot identity')
    return {
        "event_id": event_id,
        "run_id": run_id,
        "candidate_id": candidate["candidate_id"],
        "candidate_version": candidate_version,
        "lifecycle_key": lifecycle_key,
        "sleeve": sleeve,
        "component": candidate["runtime_component"],
        "symbol": canonical_symbol,
        "signal_candle_time": signal_candle_time,
        "event_type": event_type,
        "event_time": event_time,
        "ingested_at": ingested_at,
        "monotonic_sequence": int(sequence),
        "payload_hash": payload_hash,
        "payload": event_payload,
        "lifecycle_state_name": lifecycle_state_name,
    }


def _quote_source_snapshot(
    connection: sqlite3.Connection,
    *, runtime_id: str, snapshot_id: str, captured_at: datetime,
) -> dict[str, Any]:
    rows=connection.execute(
        'SELECT snapshot_id,runtime_id,symbol,candle_time,input_hash,payload_json,created_at '
        'FROM candle_input_snapshots WHERE runtime_id=? AND candle_time=?',
        (runtime_id,'quote-source:'+snapshot_id),
    ).fetchall()
    if len(rows)!=1:
        raise ValueError('forward capture observed fill source quote snapshot is missing or duplicated')
    row_id,row_runtime,symbol,candle_time,input_hash,payload_json,created_at=rows[0]
    try:
        payload=json.loads(payload_json)
    except (TypeError,ValueError,json.JSONDecodeError) as exc:
        raise ValueError('forward capture quote source snapshot JSON is invalid') from exc
    if (not isinstance(payload,dict) or payload.get('schema_version')!='observed_quote_source_snapshot_v1'
            or payload.get('snapshot_id')!=snapshot_id or row_id!=snapshot_id or row_runtime!=runtime_id
            or payload.get('symbol')!=symbol or _registered_runtime_symbol(symbol) is None
            or candle_time!='quote-source:'+snapshot_id or payload.get('observation_mode')!='OBSERVED_QUOTE_PAPER'
            or payload.get('exchange_execution') is not False
            or input_hash!=_sha256_bytes(_canonical_bytes(payload))):
        raise ValueError('forward capture quote source snapshot identity/hash mismatch')
    source=payload.get('source_payload')
    source_hash=payload.get('source_quote_sha256')
    if (not isinstance(source,dict) or not isinstance(source_hash,str)
            or not re.fullmatch(r'[0-9a-f]{64}',source_hash)
            or source_hash!=_sha256_bytes(_canonical_bytes(source))):
        raise ValueError('forward capture quote source payload hash mismatch')
    source_kind=payload.get('source_kind')
    if source_kind=='OBSERVED_QUOTE_INPUT':
        identity=_canonical_bytes({'schema_version':'observed_quote_source_v1',
            'symbol':_canonical_runtime_symbol(symbol),'payload_sha256':source_hash})
        expected_id='observed-quote-v1:'+_sha256_bytes(identity)
        if payload.get('source_type') is not None:
            raise ValueError('forward capture inline quote source type is invalid')
    elif source_kind=='REFERENCE_MARKET_STORE':
        source_type=payload.get('source_type')
        if source_type not in {'quote','depth'}:
            raise ValueError('forward capture market quote source type is invalid')
        identity=_canonical_bytes({'schema_version':'reference_market_quote_source_v1',
            'kind':source_type,'symbol':_canonical_runtime_symbol(symbol),'payload_sha256':source_hash})
        expected_id='reference-market-v1:'+_sha256_bytes(identity)
    else:
        raise ValueError('forward capture quote source kind is unsupported')
    if snapshot_id!=expected_id:
        raise ValueError('forward capture quote source snapshot id is not content-derived')
    event_at=_parse_utc(source.get('event_time'),'quote source event_time')
    received_at=_parse_utc(source.get('received_at'),'quote source received_at')
    if event_at>received_at or (received_at-event_at).total_seconds()>2:
        raise ValueError('forward capture quote source chronology is invalid')
    for side in ('bids','asks'):
        levels=source.get(side)
        if not isinstance(levels,list) or not levels:
            raise ValueError('forward capture quote source depth is empty')
        previous=None
        for level in levels:
            if not isinstance(level,list) or len(level)!=2:
                raise ValueError('forward capture quote source depth level is malformed')
            price,size=level
            if (isinstance(price,bool) or not isinstance(price,(int,float)) or not math.isfinite(float(price))
                    or float(price)<=0 or isinstance(size,bool) or not isinstance(size,(int,float))
                    or not math.isfinite(float(size)) or float(size)<0):
                raise ValueError('forward capture quote source depth value is invalid')
            if previous is not None and (float(price)>previous if side=='bids' else float(price)<previous):
                raise ValueError('forward capture quote source depth order is invalid')
            previous=float(price)
    _parse_utc(created_at,'quote snapshot created_at')
    if _parse_utc(created_at,'quote snapshot created_at')>captured_at:
        raise ValueError('forward capture quote source snapshot was written after capture')
    return {
        'snapshot_id':snapshot_id,'runtime_id':runtime_id,'symbol':_canonical_runtime_symbol(symbol),
        'source_quote_sha256':source_hash,'source_kind':source_kind,
        'source_type':payload.get('source_type'),'event_time':source['event_time'],
        'received_at':source['received_at'],'payload':payload,
    }


def _window_decision_rows(
    connection: sqlite3.Connection,
    *,
    runtime_id: str,
    candidate_version: str,
    component: str,
    start: datetime,
    end: datetime,
) -> list[tuple[Any, ...]]:
    return connection.execute(
        "SELECT event_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,"
        "signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,"
        "payload_hash,payload_json,lifecycle_state_name FROM runtime_events "
        "WHERE runtime_id=? AND candidate_version=? AND sleeve=? "
        "AND event_type='reference_setup_decision' "
        "AND signal_candle_time>=? AND signal_candle_time<? "
        "ORDER BY signal_candle_time,symbol,monotonic_sequence",
        (runtime_id, candidate_version, component, _iso(start), _iso(end)),
    ).fetchall()


def _validate_forward_window_coverage(
    connection: sqlite3.Connection,
    *,
    contract: dict[str, Any],
    runtime_id: str,
    start: datetime,
    end: datetime,
    captured_at: datetime,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    bar_seconds = int(contract["shared_complete_cutoff"]["bar_seconds"])
    if bar_seconds != 3600 or start.minute or start.second or start.microsecond or end.minute or end.second or end.microsecond:
        raise ValueError("forward capture requires a positive UTC hourly observation window")
    delta = timedelta(seconds=bar_seconds)
    expected_times = []
    cursor = start
    while cursor < end:
        expected_times.append(cursor)
        cursor += delta
    if cursor != end or not expected_times:
        raise ValueError("forward capture observation window is not an exact hourly grid")

    symbols = sorted({symbol for item in contract["candidates"] for symbol in item["symbol_scope"]})
    candidates = {item["runtime_component"]: item for item in _CANDIDATES}
    required_pairs = {(component, symbol) for component in candidates for symbol in symbols}
    snapshot_query = (
        "SELECT snapshot_id,symbol,candle_time,input_hash,payload_json,created_at "
        "FROM candle_input_snapshots WHERE runtime_id=? AND candle_time=? ORDER BY symbol,snapshot_id"
    )
    decision_rows: list[dict[str, Any]] = []
    for candle in expected_times:
        stamp = _iso(candle)
        snapshots = connection.execute(snapshot_query, (runtime_id, stamp)).fetchall()
        if len(snapshots) != len(symbols) or {row[1] for row in snapshots} != set(symbols):
            raise ValueError(f"forward capture is missing an exact shared input snapshot at {stamp}")
        input_hash_by_symbol: dict[str, str] = {}
        snapshot_created_by_symbol: dict[str, datetime] = {}
        from analysis.strategy_factory.three_reference_source_lineage import (
            SnapshotPayloadError,
            decode_snapshot_payload,
        )
        for snapshot_id, symbol, candle_time, input_hash, payload_json, created_at in snapshots:
            duplicates = connection.execute(
                "SELECT COUNT(*),COUNT(DISTINCT input_hash) FROM candle_input_snapshots "
                "WHERE runtime_id=? AND symbol=? AND candle_time=?",
                (runtime_id, symbol, candle_time),
            ).fetchone()
            if duplicates != (1, 1) or not isinstance(input_hash, str) or not isinstance(created_at, str):
                raise ValueError(f"forward capture has duplicate or malformed snapshot at {stamp}:{symbol}")
            snapshot_created = _parse_utc(created_at, "snapshot created_at")
            if not candle + delta <= snapshot_created <= candle + delta + timedelta(seconds=60):
                raise ValueError(f"forward capture snapshot time is outside the closed-bar window at {stamp}:{symbol}")
            if snapshot_created > captured_at:
                raise ValueError(f"forward capture snapshot was created after its manifest capture at {stamp}:{symbol}")
            try:
                decode_snapshot_payload(
                    payload_json,
                    input_hash=input_hash,
                    snapshot_id=snapshot_id,
                    runtime_id=runtime_id,
                    symbol=symbol,
                    candle_time=candle_time,
                    created_at=created_at,
                )
            except (SnapshotPayloadError, TypeError, ValueError) as exc:
                raise ValueError(f"forward capture snapshot payload is invalid at {stamp}:{symbol}") from exc
            input_hash_by_symbol[symbol] = input_hash
            snapshot_created_by_symbol[symbol] = snapshot_created

        seen_pairs: set[tuple[str, str]] = set()
        for component, candidate in candidates.items():
            rows = _window_decision_rows(
                connection,
                runtime_id=runtime_id,
                candidate_version=EXPECTED_VERSION,
                component=component,
                start=candle,
                end=candle + delta,
            )
            for row in rows:
                event = _event_payload_row(row, candidate=candidate)
                pair = (component, str(event["symbol"]))
                if pair in seen_pairs or pair not in required_pairs or event["signal_candle_time"] != stamp:
                    raise ValueError(f"forward capture has duplicate or extra candidate decision at {stamp}")
                seen_pairs.add(pair)
                available_at = _parse_utc(event["payload"].get("decision_available_at"), "decision_available_at")
                event_time = _parse_utc(event["event_time"], "decision event_time")
                ingested_at = _parse_utc(event["ingested_at"], "decision ingested_at")
                close = candle + delta
                if not (close <= available_at <= close + timedelta(seconds=60)):
                    raise ValueError(f"forward capture decision availability is outside the closed-bar window at {stamp}")
                if not (available_at <= event_time <= ingested_at <= captured_at):
                    raise ValueError(f"forward capture decision chronology is invalid at {stamp}")
                if snapshot_created_by_symbol[event["symbol"]] > available_at:
                    raise ValueError(f"forward capture decision predates its feature snapshot at {stamp}")
                if event["payload"].get("feature_snapshot_sha256") != input_hash_by_symbol[event["symbol"]]:
                    raise ValueError(f"forward capture decision references a different input snapshot at {stamp}")
                decision_rows.append(event)
        if seen_pairs != required_pairs:
            raise ValueError(f"forward capture does not contain the exact nine decisions at {stamp}")

    # Build the same all-candidate complete-boundary summary used by the
    # pre-registration snapshotter, then bind this exact window to it.
    watermarks, cutoff = _source_watermarks(connection, contract, runtime_id)
    if cutoff.get("status") != "VERIFIED":
        raise ValueError("forward capture has no verified shared complete cutoff")
    if _parse_utc(cutoff.get("latest_shared_complete_candle_time"), "latest shared cutoff") < expected_times[-1]:
        raise ValueError("forward capture shared complete cutoff ends before the observation window")
    return watermarks, cutoff, decision_rows


def _forward_ledger_payload(
    connection: sqlite3.Connection,
    *,
    plan: dict[str, Any],
    registration_hash: str,
    runtime_id: str,
    start: datetime,
    end: datetime,
    captured_at: datetime,
    decision_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    candidate = next((item for item in _CANDIDATES if item["candidate_id"] == plan["candidate_id"]), None)
    if candidate is None:
        raise ValueError("forward capture candidate is unsupported")
    lifecycle_raw = connection.execute(
        "SELECT event_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,"
        "signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,"
        "payload_hash,payload_json,lifecycle_state_name FROM runtime_events "
        "WHERE runtime_id=? AND candidate_version=? AND sleeve=? "
        "AND event_type!='reference_setup_decision' "
        "AND ((signal_candle_time>=? AND signal_candle_time<?) OR (event_time>=? AND event_time<?)) "
        "ORDER BY monotonic_sequence,event_id",
        (runtime_id, EXPECTED_VERSION, candidate["runtime_component"], _iso(start), _iso(end), _iso(start), _iso(end)),
    ).fetchall()
    lifecycle_by_id = {row[0]: row for row in lifecycle_raw}
    # Exits from trades opened before the observation window still need their
    # corresponding entry event; otherwise a report could present a dangling
    # closed trade as if its opening fill were irrelevant.
    for row in tuple(lifecycle_raw):
        if row[7] == "research_paper_exit":
            matching_entries = connection.execute(
                "SELECT event_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,"
                "signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,"
                "payload_hash,payload_json,lifecycle_state_name FROM runtime_events "
                "WHERE runtime_id=? AND candidate_version=? AND sleeve=? AND symbol=? "
                "AND lifecycle_key=? AND signal_candle_time=? AND run_id=? "
                "AND event_type='research_paper_entry'",
                (runtime_id, EXPECTED_VERSION, candidate["runtime_component"], row[5], row[3], row[6], row[1]),
            ).fetchall()
            if len(matching_entries) != 1:
                raise ValueError("forward capture exit has no unique matching entry event")
            lifecycle_by_id[matching_entries[0][0]] = matching_entries[0]
        elif row[7] == "research_paper_entry":
            # A capture may happen after the observation window closes. Include
            # a matching exit that was durably present by capture time, even if
            # the exit candle is outside the registered half-open window.
            matching_exits = connection.execute(
                "SELECT event_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,"
                "signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,"
                "payload_hash,payload_json,lifecycle_state_name FROM runtime_events "
                "WHERE runtime_id=? AND candidate_version=? AND sleeve=? AND symbol=? "
                "AND lifecycle_key=? AND signal_candle_time=? AND run_id=? "
                "AND event_type='research_paper_exit' "
                "AND event_time<=? AND ingested_at<=?",
                (
                    runtime_id, EXPECTED_VERSION, candidate["runtime_component"], row[5],
                    row[3], row[6], row[1], _iso(captured_at), _iso(captured_at),
                ),
            ).fetchall()
            lifecycle_by_id.update({matching[0]: matching for matching in matching_exits})
    # Also retain trades that were already open at observation_start and close
    # after the window (or remain open at capture). Neither endpoint alone is
    # inside the half-open observation interval, but their position path spans
    # it and must not disappear from the prospective lifecycle record.
    prior_entries = connection.execute(
        "SELECT event_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,"
        "signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,"
        "payload_hash,payload_json,lifecycle_state_name FROM runtime_events "
        "WHERE runtime_id=? AND candidate_version=? AND sleeve=? "
        "AND event_type='research_paper_entry' AND event_time<? AND ingested_at<=? "
        "ORDER BY monotonic_sequence,event_id",
        (runtime_id, EXPECTED_VERSION, candidate["runtime_component"], _iso(end), _iso(captured_at)),
    ).fetchall()
    for entry_row in prior_entries:
        entry_at = _parse_utc(entry_row[8], "prior lifecycle entry event_time")
        if entry_at >= start or entry_row[0] in lifecycle_by_id:
            continue
        prior_exit_rows = connection.execute(
            "SELECT event_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,"
            "signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,"
            "payload_hash,payload_json,lifecycle_state_name FROM runtime_events "
            "WHERE runtime_id=? AND candidate_version=? AND sleeve=? AND symbol=? "
            "AND lifecycle_key=? AND signal_candle_time=? AND run_id=? "
            "AND event_type='research_paper_exit' "
            "AND event_time<=? AND ingested_at<=? "
            "ORDER BY monotonic_sequence,event_id",
            (
                runtime_id, EXPECTED_VERSION, candidate["runtime_component"], entry_row[5],
                entry_row[3], entry_row[6], entry_row[1], _iso(captured_at), _iso(captured_at),
            ),
        ).fetchall()
        if len(prior_exit_rows) > 1:
            raise ValueError("forward capture prior lifecycle entry has duplicate exits")
        if prior_exit_rows and _parse_utc(prior_exit_rows[0][8], "prior lifecycle exit event_time") <= start:
            continue
        lifecycle_by_id[entry_row[0]] = entry_row
        if prior_exit_rows:
            lifecycle_by_id[prior_exit_rows[0][0]] = prior_exit_rows[0]
    lifecycle_rows = [
        _event_payload_row(row, candidate=candidate)
        for row in sorted(lifecycle_by_id.values(), key=lambda item: (int(item[10]), str(item[0])))
    ]
    if any(_parse_utc(row["ingested_at"], "lifecycle ingested_at") > captured_at for row in lifecycle_rows):
        raise ValueError("forward capture contains a lifecycle event ingested after capture time")

    linked_decisions: dict[str,dict[str,Any]] = {}
    quote_evidence: dict[str,dict[str,Any]] = {}
    for lifecycle in lifecycle_rows:
        event_payload=lifecycle['payload']
        is_observed=(event_payload.get('execution_class')=='OBSERVED_QUOTE_PAPER'
                     or event_payload.get('observation_mode')=='RAW_FIXED_NOTIONAL'
                     or isinstance(event_payload.get('observed_entry_fill'),dict)
                     or isinstance(event_payload.get('observed_exit_fill'),dict))
        if not is_observed:
            continue
        decision_id=event_payload.get('decision_id')
        intent_id=event_payload.get('paper_intent_id')
        decision_matches=connection.execute(
            'SELECT event_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,'
            'signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,'
            'payload_hash,payload_json,lifecycle_state_name FROM runtime_events '
            "WHERE runtime_id=? AND run_id=? AND candidate_version=? AND sleeve=? "
            "AND signal_candle_time=? AND event_type='reference_setup_decision'",
            (runtime_id,lifecycle['run_id'],EXPECTED_VERSION,candidate['runtime_component'],
             lifecycle['signal_candle_time']),
        ).fetchall()
        decision_matches = [
            row for row in decision_matches
            if _registered_runtime_symbol(row[5]) == lifecycle['symbol']
        ]
        if len(decision_matches)!=1:
            raise ValueError('forward capture observed paper lifecycle has no unique setup decision')
        decision_event=_event_payload_row(decision_matches[0],candidate=candidate)
        decision_payload=decision_event['payload']
        if (decision_payload.get('decision_id')!=decision_id
                or decision_payload.get('paper_intent_id')!=intent_id
                or decision_payload.get('signal')!=event_payload.get('side')
                or _paper_intent_id(decision_id)!=intent_id):
            raise ValueError('forward capture observed paper decision/intent linkage mismatch')
        previous=linked_decisions.get(decision_id)
        if previous is not None and previous['event_id']!=decision_event['event_id']:
            raise ValueError('forward capture contains duplicate semantic decision events')
        linked_decisions[decision_id]=decision_event

        for fill_name in ('observed_entry_fill','observed_exit_fill'):
            fill=event_payload.get(fill_name)
            if not isinstance(fill,dict) or fill.get('fill_type')!='OBSERVED_QUOTE_PAPER':
                continue
            if (fill.get('decision_id')!=decision_id or fill.get('paper_intent_id')!=intent_id
                    or fill.get('exchange_execution') is not False):
                raise ValueError('forward capture quote fill decision/intent linkage mismatch')
            snapshot_id=fill.get('source_quote_snapshot_id')
            snapshot_hash=fill.get('source_quote_sha256')
            if not isinstance(snapshot_id,str) or not isinstance(snapshot_hash,str):
                raise ValueError('forward capture quote fill source evidence reference is incomplete')
            snapshot=quote_evidence.get(snapshot_id)
            if snapshot is None:
                snapshot=_quote_source_snapshot(connection,runtime_id=runtime_id,
                    snapshot_id=snapshot_id,captured_at=captured_at)
                quote_evidence[snapshot_id]=snapshot
            if (snapshot['source_quote_sha256']!=snapshot_hash
                    or _registered_runtime_symbol(snapshot['symbol'])!=lifecycle['symbol']
                    or _parse_utc(fill.get('fill_time'),'observed quote fill time')
                    !=_parse_utc(snapshot['received_at'],'quote snapshot receipt time')
                    or _parse_utc(fill.get('event_time'),'observed quote event time')
                    !=_parse_utc(snapshot['event_time'],'quote snapshot event time')):
                raise ValueError('forward capture quote fill/source snapshot linkage mismatch')

    lifecycle_state_raw = connection.execute(
        "SELECT lifecycle_key,run_id,candidate_version,sleeve,symbol,state,signal_candle_time,updated_at,payload_json "
        "FROM lifecycle_state WHERE runtime_id=? AND candidate_version=? AND sleeve=? "
        "ORDER BY lifecycle_key",
        (runtime_id, EXPECTED_VERSION, candidate["runtime_component"]),
    ).fetchall()
    lifecycle_states = []
    for lifecycle_key, run_id, candidate_version, sleeve, symbol, state, signal_time, updated_at, payload_json in lifecycle_state_raw:
        try:
            payload = json.loads(payload_json)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("forward capture contains malformed lifecycle state JSON") from exc
        canonical_symbol = _registered_runtime_symbol(symbol)
        state_positions = [position for position in (payload.get("open"), payload.get("pending")) if isinstance(position, dict)] if isinstance(payload, dict) else []
        if (
            not isinstance(payload, dict)
            or not isinstance(run_id, str) or not run_id.strip()
            or candidate_version != EXPECTED_VERSION
            or sleeve != candidate["runtime_component"]
            or canonical_symbol is None
            or state not in {"OPEN", "PENDING", "FLAT"}
            or not isinstance(lifecycle_key, str) or not lifecycle_key.strip()
            or not isinstance(signal_time, str)
            or _parse_utc(signal_time, "lifecycle state signal_candle_time").minute
            or _parse_utc(signal_time, "lifecycle state signal_candle_time").second
            or _parse_utc(signal_time, "lifecycle state signal_candle_time").microsecond
            or _parse_utc(updated_at, "lifecycle updated_at") > captured_at
            or not isinstance(payload.get("open"), (dict, type(None)))
            or not isinstance(payload.get("pending"), (dict, type(None)))
            or (state == "OPEN") != isinstance(payload.get("open"), dict)
            or (state == "PENDING") != isinstance(payload.get("pending"), dict)
            or (state == "FLAT" and (payload.get("open") is not None or payload.get("pending") is not None))
            or any(_registered_runtime_symbol(position.get("symbol")) != canonical_symbol for position in state_positions)
        ):
            raise ValueError("forward capture lifecycle state identity or time is invalid")
        lifecycle_states.append({
            "lifecycle_key": lifecycle_key,
            "run_id": run_id,
            "candidate_version": candidate_version,
            "sleeve": sleeve,
            "symbol": canonical_symbol,
            "state": state,
            "signal_candle_time": signal_time,
            "updated_at": updated_at,
            "payload": payload,
        })

    entries: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    exits: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for event in lifecycle_rows:
        key = (
            str(event.get("symbol")),
            str(event.get("lifecycle_key")),
            str(event.get("signal_candle_time")),
        )
        if event["event_type"] == "research_paper_entry":
            entries.setdefault(key, []).append(event)
            if event["payload"].get("entry_time") != event["event_time"]:
                raise ValueError("forward capture entry fill clock disagrees with its event")
        elif event["event_type"] == "research_paper_exit":
            exits.setdefault(key, []).append(event)
            if event["payload"].get("exit_time") != event["event_time"]:
                raise ValueError("forward capture exit fill clock disagrees with its event")
    for key, exit_events in exits.items():
        entry_events = entries.get(key, [])
        if len(exit_events) != 1 or len(entry_events) != 1:
            raise ValueError("forward capture trade lifecycle is not a unique entry/exit pair")
        if exit_events[0]["run_id"] != entry_events[0]["run_id"]:
            raise ValueError("forward capture entry and exit run identities differ")
        for identity_field in ('decision_id','paper_intent_id'):
            entry_identity=entry_events[0]['payload'].get(identity_field)
            exit_identity=exit_events[0]['payload'].get(identity_field)
            if entry_identity is not None or exit_identity is not None:
                if not entry_identity or entry_identity!=exit_identity:
                    raise ValueError('forward capture entry/exit paper intent identity mismatch')
        entry_fill=entry_events[0]['payload'].get('observed_entry_fill')
        exit_entry_fill=exit_events[0]['payload'].get('observed_entry_fill')
        if entry_fill is not None and exit_entry_fill!=entry_fill:
            raise ValueError('forward capture exit does not preserve its exact observed entry fill')
        if _parse_utc(entry_events[0]["event_time"], "entry event_time") >= _parse_utc(
            exit_events[0]["event_time"], "exit event_time"
        ):
            raise ValueError("forward capture exit does not follow its entry")
    states_by_identity = {
        (str(item["symbol"]), str(item["lifecycle_key"]), str(item["signal_candle_time"])): item
        for item in lifecycle_states
    }
    if len(states_by_identity) != len(lifecycle_states):
        raise ValueError("forward capture contains duplicate lifecycle state identities")
    for key, state_record in states_by_identity.items():
        if state_record["state"] != "OPEN":
            continue
        position = state_record["payload"]["open"]
        position_signal = position.get("signal_time")
        opened_at = _parse_utc(position.get("entry_time"), "open position entry_time")
        position_key = (key[0], key[1], position_signal)
        relevant_to_window = opened_at < end or start <= _parse_utc(
            position_signal, "open position signal_time"
        ) < end
        if not relevant_to_window:
            continue
        open_entries = entries.get(position_key, [])
        open_exits = exits.get(position_key, [])
        if len(open_entries) != 1 or open_exits:
            raise ValueError("persisted OPEN lifecycle state does not match one unmatched entry event")
        entry = open_entries[0]
        expected_position = {
            "candidate_id": candidate["candidate_id"],
            "candidate_version": EXPECTED_VERSION,
            "component": candidate["runtime_component"],
            "symbol": key[0],
            "signal_time": key[2],
        }
        event_entry_price = entry["payload"].get("entry_price")
        state_entry_price = position.get("entry_price")
        if (
            any(position.get(name) != expected for name, expected in expected_position.items())
            or position.get("entry_time") is None
            or _parse_utc(position.get("entry_time"), "open position entry_time")
            != _parse_utc(entry["event_time"], "entry event_time")
            or isinstance(event_entry_price, bool)
            or not isinstance(event_entry_price, (int, float))
            or not math.isfinite(float(event_entry_price))
            or float(event_entry_price) <= 0
            or isinstance(state_entry_price, bool)
            or not isinstance(state_entry_price, (int, float))
            or not math.isfinite(float(state_entry_price))
            or float(state_entry_price) <= 0
            or not math.isclose(float(state_entry_price), float(event_entry_price), rel_tol=0.0, abs_tol=1e-10)
            or position.get("side") != entry["payload"].get("side")
            or position.get("side") not in {"LONG", "SHORT"}
            or state_record["run_id"] != entry["run_id"]
            or position.get("run_id") != entry["run_id"]
            or _parse_utc(state_record["updated_at"], "lifecycle updated_at")
            < _parse_utc(entry["ingested_at"], "entry ingested_at")
        ):
            raise ValueError("persisted OPEN lifecycle state disagrees with its immutable entry event")
    for key, entry_events in entries.items():
        if len(entry_events) != 1:
            raise ValueError("forward capture contains duplicate entry events for one lifecycle")
        if key in exits:
            continue
        entry = entry_events[0]
        state_record = states_by_identity.get(key)
        position = state_record["payload"].get("open") if state_record else None
        expected_position = {
            "candidate_id": candidate["candidate_id"],
            "candidate_version": EXPECTED_VERSION,
            "component": candidate["runtime_component"],
            "symbol": key[0],
            "signal_time": key[2],
        }
        if (
            state_record is None
            or state_record["state"] != "OPEN"
            or state_record["run_id"] != entry["run_id"]
            or state_record["payload"].get("pending") is not None
            or not isinstance(position, dict)
            or any(position.get(name) != expected for name, expected in expected_position.items())
            or position.get("entry_time") != entry["event_time"]
            or _parse_utc(state_record["signal_candle_time"], "lifecycle state signal_candle_time")
            != _parse_utc(entry["signal_candle_time"], "entry signal_candle_time")
            or _parse_utc(state_record["updated_at"], "lifecycle updated_at")
            < _parse_utc(entry["ingested_at"], "entry ingested_at")
        ):
            raise ValueError("forward capture entry has neither a matching exit nor a persisted open position")
    return {
        "schema_version": "three_reference_forward_ledger_v1",
        "artifact_kind": "three_reference_forward_ledger",
        "experiment_id": plan["experiment_id"],
        "registration_hash": registration_hash,
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "runtime_id": runtime_id,
        "observation_start": plan["forward_observation_contract"]["observation_start"],
        "observation_end_exclusive": plan["forward_observation_contract"]["observation_end_exclusive"],
        "decision_rows": [row for row in decision_rows if row["candidate_id"] == plan["candidate_id"]],
        "lifecycle_decisions": sorted(linked_decisions.values(),key=lambda row:(row['signal_candle_time'],row['symbol'],row['event_id'])),
        "quote_evidence": sorted(quote_evidence.values(),key=lambda row:row['snapshot_id']),
        "lifecycle_rows": lifecycle_rows,
        "lifecycle_states": lifecycle_states,
        "coverage": {
            "first_candle_time": _iso(start),
            "last_candle_time": _iso(end - timedelta(hours=1)),
            "hourly_bars": int((end - start).total_seconds() // 3600),
            "shared_candidate_symbol_decisions_per_bar": 9,
        },
    }


def _capture_artifact_ref(root: Path, path: Path) -> dict[str, str]:
    return {
        "path": _relative(root, path),
        "sha256": _sha256_file(path),
    }


def _json_artifact_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"


def _write_new_file_atomically(path: Path, raw: bytes) -> None:
    """Publish one complete file without replacing an existing artifact."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    descriptor = os.open(
        temporary,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        # A hard-link publish is atomic and fails rather than replacing an
        # existing immutable artifact on both Windows and POSIX filesystems.
        os.link(temporary, path)
    except FileExistsError as exc:
        raise FileExistsError(f"refusing to overwrite forward evidence artifact: {path}") from exc
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            # A crash-safe stale temp is harmless: it is never used as evidence.
            pass


def _write_capture_artifact(root: Path, relative: str | Path, payload: dict[str, Any]) -> dict[str, str]:
    path = _resolve_under_root(root, relative)
    _write_new_file_atomically(path, _json_artifact_bytes(payload))
    return _capture_artifact_ref(root, path)


def build_forward_capture_artifacts(
    root: Path,
    registration_ref: dict[str, Any],
    snapshot_manifest_ref: dict[str, Any],
    *,
    output_dir: str | Path,
    runtime_id: str = "worker",
) -> dict[str, Any]:
    """Build hash-bound, content-derived ledger/capture artifacts after a window.

    The caller must have claimed the sole trial before the registered start.
    This function does not execute a strategy and does not infer economic PASS.
    """

    root = Path(root).resolve()
    registration_path, registration_value = _capture_json_bytes(root, registration_ref, "forward registration")
    registration = gov.registration(root, registration_path, verified_value=registration_value)
    plan = registration["plan"]
    if plan.get("experiment_mode") != "fixed_candidate_prospective_observation":
        raise ValueError("forward capture requires a fixed-candidate prospective plan")
    from analysis.strategy_factory.trial_receipts import recover_trial_execution_state

    state = recover_trial_execution_state(root, registration)
    if state["seal_status"] != "UNSEALED" or state["outcomes"]:
        raise ValueError("forward observation trial is already completed or sealed")
    if len(state["claims"]) != 1:
        raise ValueError("forward observation requires exactly one durable pre-window claim")
    receipt = state["claims"][0]
    observation = plan["forward_observation_contract"]
    start = _parse_utc(observation["observation_start"], "observation_start")
    end = _parse_utc(observation["observation_end_exclusive"], "observation_end_exclusive")
    if _parse_utc(receipt["claimed_at"], "trial claimed_at") >= start:
        raise ValueError("forward observation trial must be claimed strictly before its window")
    manifest_path, manifest = _capture_json_bytes(root, snapshot_manifest_ref, "forward snapshot manifest")
    manifest_digest = manifest.get("manifest_sha256")
    if manifest_digest != _sha256_bytes(_canonical_bytes({key: value for key, value in manifest.items() if key != "manifest_sha256"})):
        raise ValueError("forward snapshot manifest hash mismatch")
    if manifest.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise ValueError("unsupported forward snapshot manifest")
    capture_info = manifest.get("capture")
    source_info = manifest.get("source")
    if not isinstance(capture_info, dict) or not isinstance(source_info, dict):
        raise ValueError("forward snapshot capture/source metadata is malformed")
    captured_at = _parse_utc(capture_info.get("completed_at"), "forward capture completed_at")
    if captured_at < end:
        raise ValueError("forward snapshot capture is before the observation window end")
    if source_info.get("runtime_id") != runtime_id:
        raise ValueError("forward snapshot runtime_id mismatch")
    contract = _json_read(_resolve_under_root(root, SOURCE_CONTRACT_REL))
    contract_inputs = [item for item in plan["inputs"] if item.get("role") == "data" and item.get("path") == SOURCE_CONTRACT_REL]
    if (
        len(contract_inputs) != 1
        or _sha256_file(_resolve_under_root(root, SOURCE_CONTRACT_REL)) != contract_inputs[0]["sha256"]
        or manifest.get("source_contract") != {
            "path": SOURCE_CONTRACT_REL,
            "sha256": contract_inputs[0]["sha256"],
            "contract_id": contract["contract_id"],
        }
    ):
        raise ValueError("forward snapshot source contract is not the exact registered contract")
    if runtime_id != contract["shared_complete_cutoff"]["runtime_id"]:
        raise ValueError("runtime_id differs from the registered forward source contract")
    snapshot_info = manifest.get("snapshot", {})
    if (
        not isinstance(snapshot_info, dict)
        or snapshot_info.get("integrity_check") != "PASS"
        or snapshot_info.get("store_schema_version") != "runtime_store_v3"
        or manifest.get("source", {}).get("connection_mode") != "ro"
        or manifest.get("source", {}).get("query_only") is not True
        or manifest.get("source", {}).get("store_schema_version") != "runtime_store_v3"
        or manifest.get("capture", {}).get("method") != "sqlite3.Connection.backup"
    ):
        raise ValueError("forward snapshot was not captured through the registered read-only SQLite method")
    snapshot_path = _resolve_under_root(root, snapshot_info.get("path", ""))
    if not snapshot_path.is_file() or _sha256_file(snapshot_path) != snapshot_info.get("sha256"):
        raise ValueError("forward SQLite snapshot missing or hash mismatch")
    connection = open_readonly_sqlite(snapshot_path)
    try:
        _check_runtime_schema(connection, contract)
        if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("forward SQLite snapshot fails integrity_check")
        watermarks, cutoff, decisions = _validate_forward_window_coverage(
            connection,
            contract=contract,
            runtime_id=runtime_id,
            start=start,
            end=end,
            captured_at=captured_at,
        )
        if manifest.get("watermarks") != watermarks or manifest.get("shared_fully_complete_cutoff") != cutoff:
            raise ValueError("forward snapshot summaries disagree with the immutable SQLite contents")
        ledger_payload = _forward_ledger_payload(
            connection,
            plan=plan,
            registration_hash=registration["registration_hash"],
            runtime_id=runtime_id,
            start=start,
            end=end,
            captured_at=captured_at,
            decision_rows=decisions,
        )
    finally:
        connection.close()

    output = _resolve_under_root(root, output_dir)
    if output == root:
        raise ValueError("forward evidence output directory must be root-relative")
    if output.exists():
        raise FileExistsError(f"refusing non-unique forward evidence output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.staging-{uuid.uuid4().hex}")
    staging.mkdir(exist_ok=False)
    ledger_bytes = _json_artifact_bytes(ledger_payload)
    _write_new_file_atomically(staging / "ledger.json", ledger_bytes)
    ledger_ref = {
        "path": _relative(root, output / "ledger.json"),
        "sha256": _sha256_bytes(ledger_bytes),
    }
    capture_payload = {
        "schema_version": "three_reference_forward_capture_v1",
        "artifact_kind": "three_reference_forward_capture",
        "experiment_id": plan["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "observation_start": observation["observation_start"],
        "observation_end_exclusive": observation["observation_end_exclusive"],
        "runtime_id": runtime_id,
        "snapshot_manifest": _capture_artifact_ref(root, manifest_path),
        "ledger_artifact": ledger_ref,
    }
    capture_bytes = _json_artifact_bytes(capture_payload)
    _write_new_file_atomically(staging / "capture.json", capture_bytes)
    try:
        _publish_directory(staging, output)
    except FileExistsError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise FileExistsError(f"refusing non-unique forward evidence output: {output}") from exc
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    capture_ref = {
        "path": _relative(root, output / "capture.json"),
        "sha256": _sha256_bytes(capture_bytes),
    }
    summary = validate_forward_capture_evidence(
        root,
        capture_ref,
        registration=registration,
        ledger_ref=ledger_ref,
    )
    return {
        "registration": _capture_artifact_ref(root, registration_path),
        "receipt": receipt,
        "snapshot_manifest": _capture_artifact_ref(root, manifest_path),
        "capture": capture_ref,
        "ledger": ledger_ref,
        "summary": summary,
    }


def validate_forward_capture_evidence(
    root: Path,
    capture_ref: dict[str, Any],
    *,
    registration: dict[str, Any],
    ledger_ref: dict[str, Any],
) -> dict[str, Any]:
    """Verify forward SQLite coverage and the ledger projection from its rows.

    A valid result proves capture/identity/coverage integrity only. It does not
    validate historical economics, grant shadow permission, or authorize live.
    """

    root = Path(root).resolve()
    if not isinstance(registration, dict) or registration.get("schema_version") != "research_registration_v2":
        raise ValueError("forward capture requires a v2 registration")
    plan = registration.get("plan")
    if not isinstance(plan, dict) or plan.get("experiment_mode") != "fixed_candidate_prospective_observation":
        raise ValueError("forward capture requires a fixed-candidate prospective plan")
    capture_path, capture = _capture_json_bytes(root, capture_ref, "forward observation capture")
    expected_capture_fields = {
        "schema_version", "artifact_kind", "experiment_id", "registration_hash",
        "strategy_identity_hash", "candidate_id", "candidate_version",
        "observation_start", "observation_end_exclusive", "runtime_id",
        "snapshot_manifest", "ledger_artifact",
    }
    if set(capture) != expected_capture_fields:
        raise ValueError("forward observation capture fields are invalid")
    if capture.get("schema_version") != "three_reference_forward_capture_v1" or capture.get("artifact_kind") != "three_reference_forward_capture":
        raise ValueError("unsupported forward observation capture")
    identity = plan["strategy_identity"]
    observation = plan["forward_observation_contract"]
    expected_identity = {
        "experiment_id": plan["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": identity["identity_hash"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "observation_start": observation["observation_start"],
        "observation_end_exclusive": observation["observation_end_exclusive"],
    }
    if any(capture.get(key) != value for key, value in expected_identity.items()):
        raise ValueError("forward observation capture does not match the registered plan")
    if not isinstance(capture.get("runtime_id"), str) or not capture["runtime_id"].strip():
        raise ValueError("forward observation capture runtime_id is required")
    if capture.get("ledger_artifact") != ledger_ref:
        raise ValueError("forward observation capture ledger reference mismatch")

    manifest_path, manifest = _capture_json_bytes(root, capture.get("snapshot_manifest"), "forward snapshot manifest")
    manifest_hash = manifest.get("manifest_sha256")
    manifest_payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("schema_version") != SNAPSHOT_SCHEMA_VERSION or manifest_hash != _sha256_bytes(_canonical_bytes(manifest_payload)):
        raise ValueError("forward snapshot manifest schema/hash mismatch")
    capture_info = manifest.get("capture")
    source_info = manifest.get("source")
    if not isinstance(capture_info, dict) or not isinstance(source_info, dict):
        raise ValueError("forward snapshot capture/source metadata is malformed")
    captured_at = _parse_utc(capture_info.get("completed_at"), "forward capture completed_at")
    window_start = _parse_utc(observation["observation_start"], "observation_start")
    window_end = _parse_utc(observation["observation_end_exclusive"], "observation_end_exclusive")
    if captured_at < window_end:
        raise ValueError("forward snapshot was captured before the observation window ended")
    runtime_id = capture["runtime_id"]
    if source_info.get("runtime_id") != runtime_id:
        raise ValueError("forward snapshot runtime_id mismatch")
    declared_contract = manifest.get("source_contract")
    source_contract_inputs = [ref for ref in plan["inputs"] if ref.get("role") == "data" and ref.get("path") == SOURCE_CONTRACT_REL]
    if (
        len(source_contract_inputs) != 1
        or declared_contract != {
            "path": SOURCE_CONTRACT_REL,
            "sha256": source_contract_inputs[0]["sha256"],
            "contract_id": "three_reference_runtime_sqlite_forward_v1",
        }
    ):
        raise ValueError("forward snapshot source contract is not the exact registered contract")
    contract_path = _resolve_under_root(root, SOURCE_CONTRACT_REL)
    contract = _json_read(contract_path)
    if _sha256_file(contract_path) != source_contract_inputs[0]["sha256"]:
        raise ValueError("registered forward source contract changed")
    if runtime_id != contract.get("shared_complete_cutoff", {}).get("runtime_id"):
        raise ValueError("forward capture runtime_id differs from the registered source contract")
    if (
        source_info.get("connection_mode") != "ro"
        or source_info.get("query_only") is not True
        or source_info.get("store_schema_version") != "runtime_store_v3"
        or capture_info.get("method") != "sqlite3.Connection.backup"
    ):
        raise ValueError("forward snapshot was not captured through the registered read-only SQLite method")

    snapshot_info = manifest.get("snapshot")
    if (
        not isinstance(snapshot_info, dict)
        or snapshot_info.get("integrity_check") != "PASS"
        or snapshot_info.get("store_schema_version") != "runtime_store_v3"
    ):
        raise ValueError("forward SQLite snapshot integrity evidence is missing")
    snapshot_path = _resolve_under_root(root, snapshot_info.get("path", ""))
    if not snapshot_path.is_file() or _sha256_file(snapshot_path) != snapshot_info.get("sha256"):
        raise ValueError("forward SQLite snapshot missing or hash mismatch")
    connection = open_readonly_sqlite(snapshot_path)
    try:
        _check_runtime_schema(connection, contract)
        if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("forward SQLite snapshot fails integrity_check")
        watermarks, recomputed_cutoff, decision_rows = _validate_forward_window_coverage(
            connection,
            contract=contract,
            runtime_id=runtime_id,
            start=window_start,
            end=window_end,
            captured_at=captured_at,
        )
        if manifest.get("watermarks") != watermarks:
            raise ValueError("forward snapshot watermarks disagree with the immutable SQLite contents")
        if manifest.get("shared_fully_complete_cutoff") != recomputed_cutoff:
            raise ValueError("forward snapshot complete cutoff disagrees with the immutable SQLite contents")
        expected_ledger = _forward_ledger_payload(
            connection,
            plan=plan,
            registration_hash=registration["registration_hash"],
            runtime_id=runtime_id,
            start=window_start,
            end=window_end,
            captured_at=captured_at,
            decision_rows=decision_rows,
        )
        ledger_path, ledger = _capture_json_bytes(root, ledger_ref, "forward observation ledger")
        if ledger != expected_ledger:
            raise ValueError("forward ledger content does not match the immutable SQLite snapshot")
        return {
            "status": "FORWARD_CAPTURE_CONTENT_PASS",
            "capture_path": _relative(root, capture_path),
            "snapshot_manifest_path": _relative(root, manifest_path),
            "snapshot_path": _relative(root, snapshot_path),
            "ledger_path": _relative(root, ledger_path),
            "captured_at": _iso(captured_at),
            "complete_bars": expected_ledger["coverage"]["hourly_bars"],
            "decision_rows": len(expected_ledger["decision_rows"]),
            "lifecycle_rows": len(expected_ledger["lifecycle_rows"]),
            "runtime_event_count": watermarks["runtime_event_count"],
        }
    finally:
        connection.close()


def _write_or_verify_capture_artifact(
    root: Path,
    relative: str | Path,
    payload: dict[str, Any],
) -> dict[str, str]:
    """Publish an immutable JSON artifact, or accept an exact retry of it."""

    path = _resolve_under_root(root, relative)
    raw = _json_artifact_bytes(payload)
    if path.is_symlink():
        raise ValueError(f"refusing symlinked forward report artifact: {path}")
    if path.exists():
        if not path.is_file() or path.read_bytes() != raw:
            raise ValueError(f"existing forward report artifact differs from deterministic retry: {path}")
        return _capture_artifact_ref(root, path)
    try:
        _write_new_file_atomically(path, raw)
    except FileExistsError:
        # A concurrent finalizer may have won the atomic publish. Accept only
        # byte-identical content; changed or partial content remains fatal.
        if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
            raise ValueError(f"concurrent forward report artifact differs from deterministic retry: {path}")
    return _capture_artifact_ref(root, path)


def _assemble_forward_research_report(
    root: Path,
    *,
    registration_path: Path,
    registration: dict[str, Any],
    receipt: dict[str, Any],
    result_ref: dict[str, Any],
    result: dict[str, Any],
    seal: dict[str, Any],
    ledger_ref: dict[str, Any],
    capture_ref: dict[str, Any],
    summary: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Create and validate the immutable governance-v2 observation report.

    This report accounts for the prospective observation only. Its historical
    metrics are explicit placeholders and every research gate remains
    NOT_VALIDATED; passing the report contract cannot permit shadow or live.
    """

    plan = registration["plan"]
    identity_hash = plan["strategy_identity"]["identity_hash"]
    sealed_receipts = seal.get("receipts")
    sealed_outcomes = seal.get("outcomes")
    if (
        result.get("status") != "OBSERVATION_COMPLETE"
        or result.get("trial_id") != receipt.get("trial_id")
        or result.get("receipt_hash") != receipt.get("receipt_hash")
        or result.get("ledger_artifact") != ledger_ref
        or result.get("forward_capture_evidence_artifact") != capture_ref
        or receipt.get("experiment_id") != plan.get("experiment_id")
        or receipt.get("registration_hash") != registration.get("registration_hash")
        or seal.get("terminal") is not True
        or not isinstance(seal.get("seal_hash"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", seal["seal_hash"])
        or not isinstance(sealed_receipts, list)
        or sealed_receipts != [receipt]
        or not isinstance(sealed_outcomes, list)
        or len(sealed_outcomes) != 1
        or not isinstance(sealed_outcomes[0], dict)
        or sealed_outcomes[0].get("trial_id") != receipt.get("trial_id")
        or sealed_outcomes[0].get("receipt_hash") != receipt.get("receipt_hash")
        or sealed_outcomes[0].get("status") != "OBSERVATION_COMPLETE"
        or sealed_outcomes[0].get("result_artifact") != result_ref
    ):
        raise ValueError("forward report inputs are not bound to one terminal registered observation")
    if summary.get("status") != "FORWARD_CAPTURE_CONTENT_PASS":
        raise ValueError("forward report requires content-validated capture evidence")
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise ValueError("forward report output must be an existing, non-symlink directory")

    experiment_id = plan["experiment_id"]
    observation = plan["forward_observation_contract"]
    report_evidence_dir = output_dir
    baseline_ref = _write_or_verify_capture_artifact(
        root,
        report_evidence_dir / "baseline_comparison.json",
        {
            "schema_version": "forward_baseline_comparison_v1",
            "artifact_kind": "forward_baseline_comparison",
            "status": "NOT_VALIDATED",
            "reason": "No preregistered comparator was executed by forward capture finalization.",
            "experiment_id": experiment_id,
            "registration_hash": registration["registration_hash"],
            "strategy_identity_hash": identity_hash,
        },
    )
    environment_ref = _write_or_verify_capture_artifact(
        root,
        report_evidence_dir / "capture_environment.json",
        {
            "schema_version": "forward_capture_environment_v1",
            "artifact_kind": "forward_capture_environment",
            "status": "CAPTURED_NOT_ASSESSED",
            "experiment_id": experiment_id,
            "registration_hash": registration["registration_hash"],
            "strategy_identity_hash": identity_hash,
            "runtime_id": capture_summary_runtime_id(root, capture_ref),
            "captured_at": summary["captured_at"],
            "snapshot_manifest": _capture_json_bytes(
                root,
                _capture_json_bytes(root, capture_ref, "forward capture")[1]["snapshot_manifest"],
                "forward snapshot manifest",
            )[0].relative_to(root).as_posix(),
            "forward_capture_evidence_artifact": capture_ref,
        },
    )
    human_report_ref = _write_or_verify_capture_artifact(
        root,
        report_evidence_dir / "forward_observation_summary.json",
        {
            "schema_version": "forward_observation_summary_v1",
            "artifact_kind": "forward_observation_summary",
            "format": "text/markdown",
            "status": "STRUCTURAL_CAPTURE_ONLY",
            "content": (
                f"# Forward observation: {plan['candidate_id']}\n\n"
                f"Registered window: {observation['observation_start']} to "
                f"{observation['observation_end_exclusive']} (exclusive).\n\n"
                f"The immutable runtime snapshot and its decision/lifecycle projection "
                f"passed structural content validation ({summary['complete_bars']} hourly bars, "
                f"{summary['decision_rows']} decision rows, {summary['lifecycle_rows']} lifecycle rows). "
                "Historical research gates and economic evaluation remain NOT_VALIDATED. "
                "This artifact does not grant shadow permission or live eligibility."
            ),
            "experiment_id": experiment_id,
            "strategy_identity_hash": identity_hash,
            "forward_capture_evidence_artifact": capture_ref,
            "ledger_artifact": ledger_ref,
        },
    )

    metric_placeholder = {
        "return_basis": "unlevered_fixed_notional_bps",
        "trade_count": 0,
        "net_bps": 0.0,
        "gross_winner_bps": 0.0,
        "gross_loser_bps": 0.0,
        "max_dd_bps": 0.0,
        "status": "NOT_VALIDATED",
        "reason": "No historical metric window was computed by prospective capture finalization.",
    }
    registration_ref = _capture_artifact_ref(root, registration_path)
    report = {
        "schema_version": "research_report_v2",
        "experiment_id": experiment_id,
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "registration": registration_ref,
        "trial_execution_seal_hash": seal["seal_hash"],
        "strategy_identity_hash": identity_hash,
        "candidate_family": plan["candidate_family"],
        "evaluated_periods": plan["evaluated_periods"],
        "started_at": registration["registered_at"],
        "finished_at": result["finished_at"],
        "training_pnl_included_in_headline": False,
        "metrics_status": "NOT_VALIDATED",
        "metrics_are_placeholders": True,
        "conclusion": (
            "Forward observation capture is structurally content-validated. "
            "Historical research gates and economic metrics remain NOT_VALIDATED; "
            "shadow permission is false and live eligibility is blocked."
        ),
        "forward_observation": {
            "status": "STRUCTURAL_CAPTURE_ONLY",
            "observation_start": observation["observation_start"],
            "observation_end_exclusive": observation["observation_end_exclusive"],
            "captured_at": summary["captured_at"],
            "forward_capture_evidence_artifact": capture_ref,
            "ledger_artifact": ledger_ref,
        },
        "trials": [{
            "trial_id": receipt["trial_id"],
            "receipt": receipt,
            "status": "OBSERVATION_COMPLETE",
            "started_at": result["started_at"],
            "finished_at": result["finished_at"],
            "artifact": result_ref,
        }],
        "selected_trial_id": receipt["trial_id"],
        "artifacts": {
            "ledger": ledger_ref,
            "baseline_comparison": baseline_ref,
            "environment": environment_ref,
            "human_report": human_report_ref,
            "forward_capture": capture_ref,
        },
        "metrics": {
            name: dict(metric_placeholder)
            for name in ("evaluation", "holdout", "recent_120d")
        },
        "checks": {
            name: {
                "status": "NOT_VALIDATED",
                "reason": "Prospective capture finalization does not run this historical research gate.",
            }
            for name in gov.CHECKS
        },
    }
    validation = gov.validate_report(report, root)
    if (
        validation.get("status") != "REPORT_CONTRACT_PASS"
        or validation.get("observation_status") != "COMPLETE"
        or validation.get("research_status") != "RESEARCH_MORE"
        or validation.get("shadow_observation_allowed") is not False
        or validation.get("live_eligibility") != "BLOCKED"
    ):
        raise ValueError("governance did not preserve the fail-closed forward observation status")
    report_ref = _write_or_verify_capture_artifact(
        root,
        report_evidence_dir / "research_report.json",
        report,
    )
    # Re-read the published bytes, so a returned PASS is tied to the immutable
    # artifact actually written rather than only the in-memory report object.
    _, published_report = _capture_json_bytes(root, report_ref, "forward research report")
    published_validation = gov.validate_report(published_report, root)
    if published_validation != validation:
        raise ValueError("published governance report validation differs from the assembled report")
    return report_ref, published_validation


def _assemble_forward_pipeline_artifacts(
    root: Path,
    report_ref: dict[str, str],
    *,
    output_dir: Path,
) -> dict[str, dict[str, str]]:
    """Publish deterministic ResearchRun and ValidationSnapshot sidecars."""

    from analysis.strategy_factory.research_orchestrator import (
        build_fixed_candidate_forward_run,
    )

    run, _manifest, validation = build_fixed_candidate_forward_run(root, report_ref)
    run_ref = _write_or_verify_capture_artifact(
        root,
        output_dir / "research_run.json",
        run.to_dict(),
    )
    validation_ref = _write_or_verify_capture_artifact(
        root,
        output_dir / "validation_snapshot.json",
        validation.to_dict(),
    )
    return {"research_run": run_ref, "validation_snapshot": validation_ref}


def capture_summary_runtime_id(root: Path, capture_ref: dict[str, Any]) -> str:
    """Read runtime identity from the hash-verified immutable capture chain."""

    _capture_path, capture = _capture_json_bytes(root, capture_ref, "forward capture")
    runtime_id = capture.get("runtime_id")
    if not isinstance(runtime_id, str) or not runtime_id.strip():
        raise ValueError("forward capture runtime identity is missing")
    return runtime_id


def finalize_fixed_candidate_observation(
    root: Path,
    registration_ref: dict[str, Any],
    snapshot_manifest_ref: dict[str, Any],
    *,
    output_dir: str | Path,
    runtime_id: str = "worker",
) -> dict[str, Any]:
    """Persist a completed forward capture as the sole fixed-candidate outcome.

    The registration and its pre-window claim must already exist. Retries reuse
    exact immutable capture/result artifacts; changed output is rejected.
    This closes observation accounting only and never authorizes shadow/live.
    """

    root = Path(root).resolve()
    registration_path, registration_value = _capture_json_bytes(root, registration_ref, "forward registration")
    registration = gov.registration(root, registration_path, verified_value=registration_value)
    if registration["plan"].get("experiment_mode") != "fixed_candidate_prospective_observation":
        raise ValueError("forward finalization requires a fixed-candidate prospective plan")
    from analysis.strategy_factory.trial_receipts import (
        recover_trial_execution_state,
        record_trial_outcome,
        seal_trial_receipts,
    )

    state = recover_trial_execution_state(root, registration)
    if len(state["claims"]) != 1:
        raise ValueError("forward finalization requires exactly one durable pre-window claim")
    receipt = state["claims"][0]
    output = _resolve_under_root(root, output_dir)

    if state["outcomes"]:
        if len(state["outcomes"]) != 1 or state["outcomes"][0].get("status") != "OBSERVATION_COMPLETE":
            raise ValueError("fixed-candidate trial already has a different terminal outcome")
        outcome = state["outcomes"][0]
        result_ref = outcome["result_artifact"]
        result_path, result = _capture_json_bytes(root, result_ref, "forward trial result")
        capture_ref = result.get("forward_capture_evidence_artifact")
        ledger_ref = result.get("ledger_artifact")
        if not isinstance(capture_ref, dict) or not isinstance(ledger_ref, dict):
            raise ValueError("persisted observation result lacks capture or ledger evidence")
        capture_path, capture = _capture_json_bytes(root, capture_ref, "forward observation capture")
        if capture.get("snapshot_manifest") != snapshot_manifest_ref:
            raise ValueError("retry snapshot manifest differs from the persisted observation")
        summary = validate_forward_capture_evidence(
            root, capture_ref, registration=registration, ledger_ref=ledger_ref
        )
        if (
            result.get("artifact_kind") != "trial_result"
            or result.get("trial_id") != receipt["trial_id"]
            or result.get("receipt_hash") != receipt["receipt_hash"]
            or result.get("status") != "OBSERVATION_COMPLETE"
            or result.get("started_at") != outcome.get("started_at")
            or result.get("finished_at") != outcome.get("finished_at")
            or "train_score" in result
            or "train_observations_artifact" in result
        ):
            raise ValueError("persisted observation trial result is inconsistent")
        seal = seal_trial_receipts(root, registration)
        report_ref, report_validation = _assemble_forward_research_report(
            root,
            registration_path=registration_path,
            registration=registration,
            receipt=receipt,
            result_ref=result_ref,
            result=result,
            seal=seal,
            ledger_ref=ledger_ref,
            capture_ref=capture_ref,
            summary=summary,
            output_dir=output,
        )
        pipeline_artifacts = _assemble_forward_pipeline_artifacts(
            root, report_ref, output_dir=output
        )
        return {
            "status": "OBSERVATION_COMPLETE",
            "registration": _capture_artifact_ref(root, registration_path),
            "receipt": receipt,
            "capture": capture_ref,
            "capture_path": _relative(root, capture_path),
            "ledger": ledger_ref,
            "result": _capture_artifact_ref(root, result_path),
            "outcome": outcome,
            "seal": seal,
            "summary": summary,
            "research_report": report_ref,
            "report_validation": report_validation,
            **pipeline_artifacts,
            "shadow_observation_allowed": False,
            "live_eligibility": "BLOCKED",
        }

    if state["seal_status"] != "UNSEALED":
        raise ValueError("fixed-candidate receipt store is not an open terminal trial")
    start = _parse_utc(
        registration["plan"]["forward_observation_contract"]["observation_start"],
        "observation_start",
    )
    if _parse_utc(receipt["claimed_at"], "trial claimed_at") >= start:
        raise ValueError("forward observation trial must be claimed strictly before its window")

    ledger_path = output / "ledger.json"
    capture_path = output / "capture.json"
    if output.exists():
        if not output.is_dir() or output.is_symlink() or not ledger_path.is_file() or not capture_path.is_file():
            raise ValueError("partial or unsafe forward evidence output directory")
        ledger_ref = _capture_artifact_ref(root, ledger_path)
        capture_ref = _capture_artifact_ref(root, capture_path)
        _capture_path, capture = _capture_json_bytes(root, capture_ref, "forward observation capture")
        if capture.get("snapshot_manifest") != snapshot_manifest_ref:
            raise ValueError("retry snapshot manifest differs from existing forward evidence")
        summary = validate_forward_capture_evidence(
            root, capture_ref, registration=registration, ledger_ref=ledger_ref
        )
    else:
        built = build_forward_capture_artifacts(
            root,
            registration_ref,
            snapshot_manifest_ref,
            output_dir=output_dir,
            runtime_id=runtime_id,
        )
        ledger_ref = built["ledger"]
        capture_ref = built["capture"]
        summary = built["summary"]
        capture_path = root / capture_ref["path"]

    finished_at = summary["captured_at"]
    result_value = {
        "artifact_kind": "trial_result",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "status": "OBSERVATION_COMPLETE",
        "started_at": receipt["claimed_at"],
        "finished_at": finished_at,
        "ledger_artifact": ledger_ref,
        "forward_capture_evidence_artifact": capture_ref,
    }
    result_path = output / "trial_result.json"
    if result_path.exists():
        result_ref = _capture_artifact_ref(root, result_path)
        _, existing_result = _capture_json_bytes(root, result_ref, "forward trial result")
        if existing_result != result_value:
            raise ValueError("existing forward trial result differs from the immutable capture")
    else:
        result_ref = _write_capture_artifact(root, result_path, result_value)
    outcome = record_trial_outcome(root, registration, receipt, result_ref)
    seal = seal_trial_receipts(root, registration)
    report_ref, report_validation = _assemble_forward_research_report(
        root,
        registration_path=registration_path,
        registration=registration,
        receipt=receipt,
        result_ref=result_ref,
        result=result_value,
        seal=seal,
        ledger_ref=ledger_ref,
        capture_ref=capture_ref,
        summary=summary,
        output_dir=output,
    )
    pipeline_artifacts = _assemble_forward_pipeline_artifacts(
        root, report_ref, output_dir=output
    )
    return {
        "status": "OBSERVATION_COMPLETE",
        "registration": _capture_artifact_ref(root, registration_path),
        "receipt": receipt,
        "capture": capture_ref,
        "capture_path": _relative(root, capture_path),
        "ledger": ledger_ref,
        "result": result_ref,
        "outcome": outcome,
        "seal": seal,
        "summary": summary,
        "research_report": report_ref,
        "report_validation": report_validation,
        **pipeline_artifacts,
        "shadow_observation_allowed": False,
        "live_eligibility": "BLOCKED",
    }


def _readonly_uri(path: Path) -> str:
    return path.resolve().as_uri() + "?mode=ro"


def _publish_directory(staging: Path, target: Path, *, attempts: int = 20) -> None:
    """Atomic directory rename; on Windows retry while a scanner/indexer briefly holds a new file.

    A held handle makes the rename fail with PermissionError ("access denied") even though every
    writer closed its files. The target must still not exist: a concurrent publisher wins outright.
    """
    for attempt in range(attempts):
        if target.exists():
            raise FileExistsError(f"refusing non-unique output: {target}")
        try:
            os.rename(staging, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def open_readonly_sqlite(path: Path, *, timeout_seconds: float = 10.0) -> sqlite3.Connection:
    """Open SQLite in URI read-only mode and forbid accidental connection writes."""

    connection = sqlite3.connect(
        _readonly_uri(path),
        uri=True,
        timeout=timeout_seconds,
        isolation_level=None,
    )
    connection.execute("PRAGMA query_only=ON")
    if connection.execute("PRAGMA query_only").fetchone()[0] != 1:
        connection.close()
        raise RuntimeError("SQLite query_only could not be enabled")
    return connection


def freeze_sqlite_snapshot(
    source_db: str | Path,
    output_dir: str | Path,
    *,
    root: Path = ROOT,
    runtime_id: str = "worker",
) -> Path:
    """Publish a verified logical SQLite backup as one atomic immutable folder."""

    root = root.resolve()
    source = Path(source_db)
    source = source.resolve() if source.is_absolute() else (root / source).resolve()
    if not source.is_file():
        raise ValueError(f"SQLite source does not exist: {source}")
    target = _resolve_under_root(root, output_dir)
    if target == root or target.exists():
        raise FileExistsError(f"refusing non-unique snapshot output: {target}")
    if not isinstance(runtime_id, str) or not runtime_id.strip():
        raise ValueError("runtime_id must be non-empty")
    contract_path, contract, contract_hash = _load_contract(root)
    target.parent.mkdir(parents=True, exist_ok=True)

    # A sibling exclusive claim prevents concurrent freezes from replacing the
    # same output. The directory rename publishes DB and manifest together.
    claim = target.with_name(target.name + ".inprogress")
    try:
        claim_fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(f"snapshot output is already being produced: {target}") from exc
    os.close(claim_fd)
    staging: Path | None = None
    try:
        if target.exists():
            raise FileExistsError(f"refusing non-unique snapshot output: {target}")
        staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))
        backup_path = staging / "runtime.sqlite3"
        capture_started = _utc_now()
        source_stat = source.stat()
        source_connection = open_readonly_sqlite(source)
        source_opened = _utc_now()
        journal_mode = str(source_connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        source_data_version = int(source_connection.execute("PRAGMA data_version").fetchone()[0])
        try:
            destination = sqlite3.connect(backup_path, timeout=30.0)
            try:
                source_connection.backup(destination, pages=256, sleep=0.01)
                destination.commit()
            finally:
                destination.close()
        finally:
            source_connection.close()
        backup_completed = _utc_now()

        snapshot_connection = open_readonly_sqlite(backup_path)
        try:
            _check_runtime_schema(snapshot_connection, contract)
            integrity = [row[0] for row in snapshot_connection.execute("PRAGMA integrity_check")]
            if integrity != ["ok"]:
                raise ValueError("snapshot integrity_check failed: " + ";".join(map(str, integrity)))
            store_version = _runtime_store_version(snapshot_connection)
            schema_hash, schema_rows = _schema_fingerprint(snapshot_connection)
            table_counts = {
                name: int(snapshot_connection.execute(f"SELECT COUNT(*) FROM {_quote_identifier(name)}").fetchone()[0])
                for name in _table_names(snapshot_connection)
            }
            watermarks, cutoff = _source_watermarks(snapshot_connection, contract, runtime_id)
        finally:
            snapshot_connection.close()

        snapshot_hash = _sha256_file(backup_path)
        capture_completed = _utc_now()
        source_path_for_manifest = (
            _relative(root, source) if source.is_relative_to(root) else str(source)
        )
        manifest: dict[str, Any] = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "snapshot_id": str(uuid.uuid4()),
            "capture": {
                "started_at": _iso(capture_started),
                "source_opened_at": _iso(source_opened),
                "backup_completed_at": _iso(backup_completed),
                "completed_at": _iso(capture_completed),
                "method": "sqlite3.Connection.backup",
                "atomic_publication": "same-filesystem-directory-rename",
            },
            "source": {
                "path": source_path_for_manifest,
                "connection_mode": "ro",
                "query_only": True,
                "journal_mode_at_open": journal_mode,
                "data_version_at_open": source_data_version,
                "main_file_size_bytes_at_open": int(source_stat.st_size),
                "main_file_mtime_ns_at_open": int(source_stat.st_mtime_ns),
                "runtime_id": runtime_id,
                "store_schema_version": store_version,
            },
            "source_contract": {
                "path": _relative(root, contract_path),
                "sha256": contract_hash,
                "contract_id": contract["contract_id"],
            },
            "snapshot": {
                "path": _relative(root, target / backup_path.name),
                "sha256": snapshot_hash,
                "size_bytes": int(backup_path.stat().st_size),
                "integrity_check": "PASS",
                "schema_sha256": schema_hash,
                "schema_objects_sha256_input": schema_rows,
                "store_schema_version": store_version,
                "table_row_counts": table_counts,
            },
            "watermarks": watermarks,
            "shared_fully_complete_cutoff": cutoff,
        }
        manifest["manifest_sha256"] = _sha256_bytes(_canonical_bytes(manifest))
        manifest_path = staging / "manifest.json"
        with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists():
            raise FileExistsError(f"refusing non-unique snapshot output: {target}")
        _publish_directory(staging, target)
        return target / "manifest.json"
    except Exception:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        try:
            claim.unlink()
        except FileNotFoundError:
            pass


def _verified_snapshot_context(
    root: Path,
    manifest_path: str | Path,
    *,
    registration_time: datetime,
    prospective_start: datetime,
) -> tuple[Path, dict[str, Any], Path]:
    path = _resolve_under_root(root, manifest_path)
    manifest = _json_read(path)
    if manifest.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise ValueError("unsupported forward snapshot manifest")
    recorded_hash = manifest.get("manifest_sha256")
    hash_payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if recorded_hash != _sha256_bytes(_canonical_bytes(hash_payload)):
        raise ValueError("snapshot manifest hash mismatch")
    capture_completed = _parse_utc(manifest.get("capture", {}).get("completed_at"), "snapshot capture time")
    if capture_completed >= registration_time:
        raise ValueError("baseline snapshot must be captured before registration")
    if capture_completed >= prospective_start:
        raise ValueError("baseline snapshot capture cannot be after prospective start")
    cutoff = manifest.get("shared_fully_complete_cutoff", {})
    cutoff_time_raw = cutoff.get("latest_shared_complete_candle_time")
    if cutoff.get("status") != "VERIFIED" or not cutoff_time_raw:
        raise ValueError("baseline snapshot has no verified shared complete cutoff")
    cutoff_time = _parse_utc(cutoff_time_raw, "shared complete cutoff")
    if cutoff_time >= prospective_start:
        raise ValueError("baseline cutoff must precede prospective start")
    snapshot_info = manifest.get("snapshot", {})
    snapshot_path = _resolve_under_root(root, snapshot_info.get("path", ""))
    if not snapshot_path.is_file() or _sha256_file(snapshot_path) != snapshot_info.get("sha256"):
        raise ValueError("baseline SQLite snapshot missing or hash mismatch")
    return path, manifest, snapshot_path


def _verify_old_registration(
    root: Path,
    registration_path: Path,
    candidate_id: str,
) -> tuple[dict[str, Any], str]:
    payload = _json_read(registration_path)
    if payload.get("schema_version") != "research_registration_v1":
        raise ValueError(f"invalid frozen candidate registration: {registration_path}")
    plan = payload.get("plan")
    if not isinstance(plan, dict):
        raise ValueError(f"frozen candidate registration lacks plan: {registration_path}")
    if payload.get("plan_hash") != gov.digest(plan):
        raise ValueError(f"frozen candidate plan hash mismatch: {registration_path}")
    if payload.get("registration_hash") != gov.digest({k: v for k, v in payload.items() if k != "registration_hash"}):
        raise ValueError(f"frozen candidate registration hash mismatch: {registration_path}")
    if plan.get("candidate_id") != candidate_id or plan.get("candidate_version") != EXPECTED_VERSION:
        raise ValueError(f"frozen candidate identity/version mismatch: {registration_path}")
    if not isinstance(plan.get("scope"), dict) or not plan["scope"].get("regimes"):
        raise ValueError(f"frozen candidate regime scope is unavailable: {registration_path}")
    return plan, _sha256_file(registration_path)


def _assert_hour_boundary(value: datetime, label: str) -> None:
    if value.minute or value.second or value.microsecond:
        raise ValueError(f"{label} must be aligned to a UTC hourly boundary")


def _forward_plan(
    *,
    root: Path,
    candidate: dict[str, Any],
    observation_start: datetime,
    observation_end: datetime,
    holdout_start: datetime,
    snapshot_manifest_path: Path,
    snapshot_manifest: dict[str, Any],
    snapshot_db_path: Path,
) -> dict[str, Any]:
    candidate_id = candidate["candidate_id"]
    index = int(candidate["run_index"])
    prep_dir = f"{PREP_REL}/{candidate['slug']}"
    runtime_run_dir = f"{RUNS_REL}/three_reference_shadow_20260913_v5_{index}"
    blueprint_path = _resolve_under_root(root, f"{prep_dir}/blueprint.json")
    profile_path = _resolve_under_root(root, f"{prep_dir}/execution_profile.json")
    baseline_path = _resolve_under_root(root, f"{runtime_run_dir}/artifacts/trades.parquet")
    prior_registration_path = _resolve_under_root(root, f"{runtime_run_dir}/artifacts/registration.json")
    blueprint = _json_read(blueprint_path)
    if blueprint.get("candidate_id") != candidate_id:
        raise ValueError(f"runtime-prepare blueprint identity mismatch: {candidate_id}")
    if any(not blueprint.get(field) for field in gov.BLUEPRINT_FIELDS):
        raise ValueError(f"complete frozen blueprint required: {candidate_id}")
    recipe_ref = blueprint.get("setup", {}).get("recipe")
    if not isinstance(recipe_ref, dict):
        raise ValueError(f"frozen recipe reference missing: {candidate_id}")
    recipe_path = gov.reference(root, recipe_ref)
    profile = _json_read(profile_path)
    if profile.get("profile_id") != candidate["profile_id"]:
        raise ValueError(f"execution profile ID mismatch: {candidate_id}")
    if profile.get("timeframe") != "1h" or profile.get("horizon_bars") != candidate["profile_horizon_bars"]:
        raise ValueError(f"execution profile clock/horizon mismatch: {candidate_id}")
    if profile.get("entry_latency_bars") != candidate["entry_latency_bars"]:
        raise ValueError(f"execution profile latency mismatch: {candidate_id}")
    frozen_registration, _ = _verify_old_registration(root, prior_registration_path, candidate_id)
    old_execution = frozen_registration.get("execution", {})
    if old_execution.get("profile_id") != profile["profile_id"] or old_execution.get("profile_hash") != gov.digest(profile):
        raise ValueError(f"registered execution profile hash mismatch: {candidate_id}")
    if not baseline_path.is_file():
        raise ValueError(f"frozen baseline ledger missing: {candidate_id}")

    deployment_path = _resolve_under_root(root, DEPLOYMENT_REL)
    deployment = _json_read(deployment_path)
    if deployment.get("live_execution_enabled") is not False:
        raise ValueError("deployment live execution must remain disabled")
    deployed = [
        item for item in deployment.get("candidates", [])
        if isinstance(item, dict) and item.get("candidate_id") == candidate_id
    ]
    if len(deployed) != 1 or deployed[0].get("candidate_version") != EXPECTED_VERSION:
        raise ValueError(f"deployed candidate identity/version mismatch: {candidate_id}")
    if deployed[0].get("observation_eligibility") != "ALLOWED":
        raise ValueError(f"frozen shadow observation eligibility changed: {candidate_id}")

    start_iso, end_iso, holdout_iso = map(_iso, (observation_start, observation_end, holdout_start))
    observation_end_for_plan = observation_end
    scope_start = observation_start - timedelta(hours=1)
    train_end = observation_start
    blueprint_ref = {
        "path": _relative(root, blueprint_path),
        "sha256": _sha256_file(blueprint_path),
    }
    execution_profile_hash = gov.digest(profile)
    run_manifest_path = _resolve_under_root(root, f"{runtime_run_dir}/artifact_manifest.json")
    bundle_path, deployed_recipe_path, deployed_artifact_inputs = _verify_deployed_bundle(
        root,
        candidate,
        deployed[0],
        runtime_run_dir=runtime_run_dir,
        profile=profile,
        recipe_ref=recipe_ref,
        recipe_path=recipe_path,
        run_manifest_path=run_manifest_path,
    )
    parameter_hash = _sha256_file(deployed_recipe_path)

    inputs: list[dict[str, str]] = [
        _file_ref(root, SOURCE_CONTRACT_REL, "data"),
        _file_ref(root, PLAN_TEMPLATE_REL, "context"),
        _file_ref(root, _relative(root, prior_registration_path), "context"),
        _file_ref(root, _relative(root, run_manifest_path), "context"),
        _file_ref(root, DEPLOYMENT_REL, "context"),
        _file_ref(root, _relative(root, snapshot_manifest_path), "context"),
        _file_ref(root, _relative(root, snapshot_db_path), "context"),
        _file_ref(root, _relative(root, profile_path), "execution"),
        _file_ref(root, CATALOG_REL, "catalog"),
    ]
    inputs.extend(deployed_artifact_inputs)
    inputs.extend(_file_ref(root, path, "code") for path in _CODE_INPUTS)
    source_artifacts = {
        role: {
            "path": path,
            "sha256": next(
                item["sha256"]
                for item in inputs
                if item.get("role") == "code" and item.get("path") == path
            ),
        }
        for role, path in _EXECUTABLE_SOURCE_PATHS.items()
    }
    from analysis.pipeline_contracts import StrategyIdentity

    strategy_identity = StrategyIdentity(
        candidate_id=candidate_id,
        candidate_version=EXPECTED_VERSION,
        blueprint_hash=gov.digest(blueprint),
        execution_profile_hash=execution_profile_hash,
        parameter_hash=parameter_hash,
        executable_sources={
            role: ref["sha256"] for role, ref in source_artifacts.items()
        },
    ).to_dict()

    # This is a prospective frozen-observation contract, not a refit plan.
    # The one-hour pre-boundary is only the validator's warm-up sentinel; it
    # contributes no training rows, performance, or candidate selection.
    experiment_id = _forward_experiment_id(candidate_id, observation_start)
    plan = {
        "schema_version": "research_plan_v2",
        "experiment_mode": "fixed_candidate_prospective_observation",
        "experiment_id": experiment_id,
        "candidate_id": candidate_id,
        "candidate_version": EXPECTED_VERSION,
        "question": (
            "Can the unchanged frozen candidate's point-in-time inputs, hourly decisions, "
            "paper lifecycle and costs be observed and reconciled prospectively?"
        ),
        "hypothesis": (
            "The frozen runtime contract can emit complete, causal, restart-stable records "
            "for each prospective hour without refit or changes to the signal, entry, exit, or risk rules."
        ),
        "falsification": (
            "Any missing shared boundary, input/hash drift, decision identity mismatch, "
            "future/late-data contamination, lifecycle disagreement, or unreconciled ledger arithmetic "
            "falsifies the technical parity hypothesis; no economic PASS is inferred."
        ),
        "change_scope": ["validation"],
        "baseline": {
            "path": _relative(root, baseline_path),
            "sha256": _sha256_file(baseline_path),
        },
        "blueprint": blueprint_ref,
        "inputs": inputs,
        "strategy_identity": strategy_identity,
        "executable_source_artifacts": source_artifacts,
        "candidate_family": candidate_id,
        "evaluated_periods": [
            {
                "period_id": "prospective_observation",
                "start": start_iso,
                "end": end_iso,
                "previously_seen": False,
            }
        ],
        "scope": {
            "symbols": ["BTC", "ETH", "SOL"],
            "regimes": list(frozen_registration["scope"]["regimes"]),
            "timeframe": "1h",
            "start": _iso(scope_start),
            "end": _iso(observation_end_for_plan),
        },
        "split": {
            "train_end": _iso(train_end),
            "evaluation_start": start_iso,
            "holdout_start": holdout_iso,
            "purge_bars": int(candidate["max_label_horizon_bars"]) + int(candidate["entry_latency_bars"]),
            "embargo_bars": 1,
            "holdout_previously_seen": False,
        },
        "execution": {
            "profile_id": profile["profile_id"],
            "profile_hash": execution_profile_hash,
            "max_label_horizon_bars": int(candidate["max_label_horizon_bars"]),
            "entry_latency_bars": int(candidate["entry_latency_bars"]),
            "fee_model": f"frozen_profile_{profile['fee_bps_per_side']:g}bps_per_side_observed_fill_not_reapplied",
            "slippage_model": f"frozen_profile_{profile['slippage_bps_per_side']:g}bps_per_side_reference_only_observed_quote_separate",
            "funding_model": "observed_settlements_only_missing_remains_cost_incomplete",
            "return_basis": "unlevered_fixed_notional_bps",
        },
        "selection": {
            "mode": "none",
            "objective": "fixed_candidate_observation",
            "threshold_source": "not_applicable",
            "max_trials": 1,
            "parameter_hash": parameter_hash,
        },
        "seed": 20260919,
        "forward_observation_contract": {
            "observation_start": start_iso,
            "observation_end_exclusive": end_iso,
            "prospective_holdout_start": holdout_iso,
            "frozen_model_refit": False,
            "signal_entry_exit_risk_changes": False,
            "train_end_and_scope_warmup_semantics": "one_hour_warmup_sentinel_only_no_training_rows_or_metrics",
            "governance_purge_bars_semantics": "horizon_plus_entry_latency_contract_floor_not_historical_train_to_eval_purge_evidence",
            "pre_registration_snapshot_role": "baseline_context_only_not_prospective_evaluation_data",
            "baseline_snapshot_id": snapshot_manifest["snapshot_id"],
            "baseline_snapshot_manifest_sha256": snapshot_manifest["manifest_sha256"],
            "baseline_snapshot_sha256": snapshot_manifest["snapshot"]["sha256"],
            "baseline_shared_cutoff": snapshot_manifest["shared_fully_complete_cutoff"]["latest_shared_complete_candle_time"],
            "deployed_component": candidate["runtime_component"],
            "deployed_bundle": {
                "path": _relative(root, bundle_path),
                "file_sha256": _sha256_file(bundle_path),
                "bundle_hash": deployed[0]["bundle_hash"],
            },
            "deployed_recipe": {
                "path": _relative(root, deployed_recipe_path),
                "sha256": _sha256_file(deployed_recipe_path),
            },
            "future_capture_hashes_in_registration": False,
            "future_capture_hashes_policy": "post_registration_report_evidence_only_do_not_mutate_plan",
        },
        "data_coverage_contract": {
            "status": "NOT_VALIDATED",
            "reason": "Prospective window has not completed; later capture hashes are evidence, not plan inputs.",
        },
    }
    gov.validate_plan(plan, root)
    return plan


def register_forward_plans(
    *,
    start: str,
    end: str,
    holdout_start: str,
    snapshot_manifest_path: str | Path,
    root: Path = ROOT,
) -> list[Path]:
    """Pre-register one unchanged-candidate validation contract per candidate."""

    root = root.resolve()
    registration_time = _utc_now()
    observation_start = _parse_utc(start, "prospective start")
    observation_end = _parse_utc(end, "prospective end")
    holdout = _parse_utc(holdout_start, "prospective holdout start")
    for stamp, label in (
        (observation_start, "prospective start"),
        (observation_end, "prospective end"),
        (holdout, "prospective holdout start"),
    ):
        _assert_hour_boundary(stamp, label)
    if not (observation_start < holdout < observation_end):
        raise ValueError("require prospective start < holdout start < prospective end")

    expected_targets = [
        root / gov.STORE / _forward_experiment_id(candidate["candidate_id"], observation_start)
        / "registration.json"
        for candidate in _CANDIDATES
    ]
    preexisting = [target.exists() for target in expected_targets]
    if any(preexisting) and not all(preexisting):
        raise ValueError("partial three-candidate registration exists; refusing to extend it")
    if observation_start <= registration_time and not all(preexisting):
        raise ValueError("prospective start must be strictly after registration time")

    contract_path, contract, _contract_hash = _load_contract(root)
    _ = contract_path
    snapshot_manifest, snapshot_info, snapshot_db = _verified_snapshot_context(
        root,
        snapshot_manifest_path,
        registration_time=registration_time,
        prospective_start=observation_start,
    )
    plans = [
        _forward_plan(
            root=root,
            candidate=candidate,
            observation_start=observation_start,
            observation_end=observation_end,
            holdout_start=holdout,
            snapshot_manifest_path=snapshot_manifest,
            snapshot_manifest=snapshot_info,
            snapshot_db_path=snapshot_db,
        )
        for candidate in _CANDIDATES
    ]

    # Recheck the whole candidate group before any registration path is created.
    for plan in plans:
        gov.validate_plan(plan, root)

    # Validate all plans and inspect all target paths before sequential writes.
    # The three research_governance registrations are not one atomic transaction:
    # an I/O failure during registration can leave a partial group, which this
    # command deliberately detects and refuses to extend on retry.
    targets = [root / gov.STORE / plan["experiment_id"] / "registration.json" for plan in plans]
    existing = [target.exists() for target in targets]
    if any(existing) and not all(existing):
        raise ValueError("partial three-candidate registration exists; refusing to extend it")
    if all(existing):
        for target, plan in zip(targets, plans, strict=True):
            existing_payload = gov.registration(root, target)
            if (
                existing_payload.get("plan_hash") != gov.digest(plan)
                or existing_payload.get("plan") != plan
            ):
                raise ValueError("registered experiment is immutable; use a new prospective window")
            registered_at = _parse_utc(existing_payload.get("registered_at"), "registration time")
            if registered_at >= observation_start:
                raise ValueError("registration must precede prospective observation start")
        return targets

    if observation_start <= registration_time:
        raise ValueError("prospective start must be strictly after registration time")

    paths: list[Path] = []
    for plan in plans:
        if observation_start <= _utc_now():
            raise ValueError("prospective start ceased to be future before registration completed")
        # Confirm the pinned bytes still match after the plan was constructed.
        gov.validate_plan(plan, root)
        paths.append(gov.register(plan, root))
    return paths


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze_parser = subparsers.add_parser("freeze", help="read-only, WAL-safe logical SQLite snapshot")
    freeze_parser.add_argument("--source-db", required=True, type=Path)
    freeze_parser.add_argument("--output-dir", required=True, type=Path)
    freeze_parser.add_argument("--runtime-id", default="worker")

    register_parser = subparsers.add_parser("register", help="register three immutable prospective plans")
    register_parser.add_argument("--snapshot-manifest", required=True, type=Path)
    register_parser.add_argument("--start", required=True, help="prospective UTC hourly boundary, ISO-8601")
    register_parser.add_argument("--end", required=True, help="exclusive end UTC hourly boundary, ISO-8601")
    register_parser.add_argument("--holdout-start", required=True, help="prospective holdout UTC hourly boundary, ISO-8601")

    finalize_parser = subparsers.add_parser(
        "finalize",
        help="validate a completed fixed-candidate observation and seal its sole trial",
    )
    finalize_parser.add_argument("--registration", required=True, type=Path)
    finalize_parser.add_argument("--snapshot-manifest", required=True, type=Path)
    finalize_parser.add_argument("--output-dir", required=True, type=Path)
    finalize_parser.add_argument("--runtime-id", default="worker")

    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            manifest_path = freeze_sqlite_snapshot(
                args.source_db,
                args.output_dir,
                root=ROOT,
                runtime_id=args.runtime_id,
            )
            manifest = _json_read(manifest_path)
            _print_json({
                "status": "SNAPSHOT_FROZEN",
                "manifest_path": _relative(ROOT, manifest_path),
                "manifest_sha256": manifest["manifest_sha256"],
                "snapshot_path": manifest["snapshot"]["path"],
                "snapshot_sha256": manifest["snapshot"]["sha256"],
                "shared_fully_complete_cutoff": manifest["shared_fully_complete_cutoff"],
            })
        elif args.command == "register":
            paths = register_forward_plans(
                start=args.start,
                end=args.end,
                holdout_start=args.holdout_start,
                snapshot_manifest_path=args.snapshot_manifest,
                root=ROOT,
            )
            _print_json({
                "status": "THREE_VALIDATION_PLANS_REGISTERED",
                "registration_paths": [_relative(ROOT, path) for path in paths],
                "candidate_ids": [candidate["candidate_id"] for candidate in _CANDIDATES],
                "candidate_version": EXPECTED_VERSION,
                "data_coverage_status": "NOT_VALIDATED",
                "future_capture_hashes_in_plan": False,
                "experiment_executed": False,
                "live_execution_enabled": False,
            })
        else:
            registration_path = _resolve_under_root(ROOT, args.registration)
            manifest_path = _resolve_under_root(ROOT, args.snapshot_manifest)
            result = finalize_fixed_candidate_observation(
                ROOT,
                _capture_artifact_ref(ROOT, registration_path),
                _capture_artifact_ref(ROOT, manifest_path),
                output_dir=args.output_dir,
                runtime_id=args.runtime_id,
            )
            _print_json({
                **result,
                "experiment_executed": False,
                "shadow_observation_allowed": False,
                "live_execution_enabled": False,
            })
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        _print_json({"status": "BLOCKED", "error": str(exc), "experiment_executed": False})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
