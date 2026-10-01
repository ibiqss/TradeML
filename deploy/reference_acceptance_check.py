"""Read-only acceptance gate for the three-reference shadow runtime.

This intentionally checks the versioned reference services and localhost
dashboard.  It never starts/stops services, changes activation, or touches an
exchange client.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path


SERVICES = (
    "tradebot-reference-collector.service",
    "tradebot-reference-worker.service",
    "tradebot-reference-dashboard.service",
    "tradebot-reference-notifier.service",
)
ENDPOINTS = ("status", "api/trades", "api/decisions", "api/events", "api/notifications")
REFERENCE_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def _active(unit: str) -> str:
    try:
        result = subprocess.run(("systemctl", "is-active", unit), capture_output=True,
                                text=True, check=False, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        # Acceptance must return BLOCKED on a non-systemd host or a stuck
        # systemctl call; it must not turn an unavailable control plane into
        # an uncaught exception.
        return "unavailable"
    return result.stdout.strip() or result.stderr.strip() or "unknown"


def _get(url: str) -> object:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _release_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{label} path invalid")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"{label} path escapes release")
    return path


def _release_binding(root: Path) -> dict[str, str]:
    """Resolve the immutable release -> deployment -> activation chain."""

    release_path = root / "release_manifest.json"
    if not release_path.is_file():
        raise ValueError("RELEASE_MANIFEST_MISSING")
    release = json.loads(release_path.read_text(encoding="utf-8"))
    if not isinstance(release, dict) or release.get("schema_version") != "three_reference_release_v1":
        raise ValueError("RELEASE_MANIFEST_SCHEMA_INVALID")
    if release.get("live_execution_enabled") is not False:
        raise ValueError("RELEASE_LIVE_EXECUTION_NOT_FALSE")
    release_id = release.get("release_id")
    if not isinstance(release_id, str) or not release_id:
        raise ValueError("RELEASE_ID_MISSING")
    deployment_path = _release_path(root, release.get("deployment_manifest"), "deployment manifest")
    activation_path = _release_path(root, release.get("activation_path"), "activation")
    deployment_hash = _sha256(deployment_path)
    records = release.get("files")
    if not isinstance(records, list) or not records:
        raise ValueError("RELEASE_FILE_RECORDS_MISSING")
    declared: dict[str, str] = {}
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("RELEASE_FILE_RECORD_INVALID")
        relative = item.get("path")
        declared_hash = item.get("sha256")
        if not isinstance(relative, str) or not relative or not isinstance(declared_hash, str):
            raise ValueError("RELEASE_FILE_RECORD_INVALID")
        if relative in declared:
            raise ValueError(f"RELEASE_FILE_DUPLICATE:{relative}")
        file_path = _release_path(root, relative, "release file")
        if not file_path.is_file():
            raise ValueError(f"RELEASE_FILE_MISSING:{relative}")
        if _sha256(file_path) != declared_hash:
            raise ValueError(f"RELEASE_FILE_HASH_MISMATCH:{relative}")
        if "bytes" in item and (type(item["bytes"]) is not int or item["bytes"] < 0 or file_path.stat().st_size != item["bytes"]):
            raise ValueError(f"RELEASE_FILE_SIZE_MISMATCH:{relative}")
        declared[relative] = declared_hash
    seed_path = _release_path(root, release.get("seed_path"), "seed")
    seed_hash = release.get("seed_sha256")
    if not isinstance(seed_hash, str) or _sha256(seed_path) != seed_hash:
        raise ValueError("RELEASE_SEED_HASH_MISMATCH")
    deployment_rel = deployment_path.relative_to(root).as_posix()
    activation_rel = activation_path.relative_to(root).as_posix()
    if declared.get(deployment_rel) != deployment_hash:
        raise ValueError("DEPLOYMENT_MANIFEST_RELEASE_HASH_MISMATCH")
    if declared.get(activation_rel) != _sha256(activation_path):
        raise ValueError("ACTIVATION_RELEASE_HASH_MISMATCH")
    deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
    activation = json.loads(activation_path.read_text(encoding="utf-8"))
    if not isinstance(deployment, dict) or deployment.get("schema_version") != "three_reference_deployment_v1":
        raise ValueError("DEPLOYMENT_SCHEMA_INVALID")
    deployment_id = deployment.get("deployment_id")
    if deployment_id != release_id:
        raise ValueError("RELEASE_DEPLOYMENT_ID_MISMATCH")
    if deployment.get("live_execution_enabled") is not False:
        raise ValueError("DEPLOYMENT_LIVE_EXECUTION_NOT_FALSE")
    candidates = deployment.get("candidates")
    if not isinstance(candidates, list) or not candidates or any(
        not isinstance(item, dict)
        or not isinstance(item.get("candidate_id"), str)
        or not item["candidate_id"]
        or not isinstance(item.get("candidate_version"), str)
        or not item["candidate_version"].strip()
        or not _valid_sha256(item.get("bundle_hash"))
        for item in candidates
    ) or len({item["candidate_id"] for item in candidates}) != len(candidates):
        raise ValueError("DEPLOYMENT_CANDIDATE_ROSTER_INVALID")
    if not isinstance(activation, dict) or activation.get("deployment_id") != deployment_id:
        raise ValueError("ACTIVATION_DEPLOYMENT_ID_MISMATCH")
    if activation.get("deployment_manifest_sha256") != deployment_hash:
        raise ValueError("ACTIVATION_DEPLOYMENT_HASH_MISMATCH")
    if activation.get("live_execution_enabled") is not False:
        raise ValueError("ACTIVATION_LIVE_EXECUTION_NOT_FALSE")
    return {
        "release_id": release_id,
        "deployment_id": deployment_id,
        "deployment_manifest_sha256": deployment_hash,
        "release_manifest_sha256": _sha256(release_path),
        "candidate_ids": tuple(item["candidate_id"] for item in candidates),
        "candidate_versions": {item["candidate_id"]: item["candidate_version"] for item in candidates},
        "bundle_hashes": {item["candidate_id"]: item["bundle_hash"] for item in candidates},
    }


def _endpoint_shape_valid(endpoint: str, payload: object) -> bool:
    """Validate the minimum JSON shape served by each acceptance endpoint."""

    if endpoint == "api/trades":
        return (
            isinstance(payload, dict)
            and all(isinstance(payload.get(key), list) for key in ("open", "pending", "closed"))
        )
    if endpoint == "api/decisions":
        return (
            isinstance(payload, dict)
            and isinstance(payload.get("decisions"), list)
            and isinstance(payload.get("matrix"), list)
            and len(payload["matrix"]) == 9
            and isinstance(payload.get("candidates"), list)
            and isinstance(payload.get("symbols"), list)
        )
    if endpoint == "api/events":
        return isinstance(payload, dict) and isinstance(payload.get("events"), list)
    if endpoint == "api/notifications":
        return (
            isinstance(payload, dict)
            and isinstance(payload.get("counts"), dict)
            and isinstance(payload.get("items"), list)
        )
    return True


def check(*, root: Path, state_dir: Path, port: int = 8765) -> dict:
    failures = []
    service_status = {unit: _active(unit) for unit in SERVICES}
    failures.extend(f"SERVICE_NOT_ACTIVE:{unit}:{status}"
                    for unit, status in service_status.items() if status != "active")
    if not state_dir.is_dir():
        failures.append("REFERENCE_STATE_MISSING")
    binding = {}
    try:
        binding = _release_binding(root.resolve())
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        failures.append(str(error))
    base = f"http://127.0.0.1:{int(port)}/"
    payloads = {}
    for endpoint in ENDPOINTS:
        try:
            payloads[endpoint] = _get(base + endpoint)
        except (OSError, ValueError, TypeError, urllib.error.URLError) as error:
            failures.append(f"ENDPOINT_UNAVAILABLE:{endpoint}:{type(error).__name__}")
        else:
            if not _endpoint_shape_valid(endpoint, payloads[endpoint]):
                failures.append(f"ENDPOINT_SCHEMA_INVALID:{endpoint}")
    status = payloads.get("status")
    if not isinstance(status, dict):
        failures.append("STATUS_INVALID")
    else:
        if status.get("live_execution_enabled") is not False:
            failures.append("LIVE_EXECUTION_NOT_FALSE")
        if status.get("live_execution_state") not in {"DISABLED", "UNKNOWN"}:
            failures.append("LIVE_EXECUTION_STATE_INVALID")
        if not isinstance(status.get("entry_gate"), dict):
            failures.append("ENTRY_GATE_MISSING")
        if not isinstance(status.get("decision_matrix"), list) or len(status["decision_matrix"]) != 9:
            failures.append("DECISION_MATRIX_INCOMPLETE")
        worker = status.get("worker")
        if not isinstance(worker, dict) or worker.get("heartbeat_status") != "FRESH":
            failures.append("WORKER_HEARTBEAT_NOT_FRESH")
        notifier = status.get("notifier")
        if not isinstance(notifier, dict) or notifier.get("heartbeat_status") != "FRESH":
            failures.append("NOTIFIER_HEARTBEAT_NOT_FRESH")
        runtime_binding = {
            "release_id": binding.get("release_id"),
            "deployment_id": binding.get("deployment_id"),
            "manifest_sha256": binding.get("deployment_manifest_sha256"),
            "release_manifest_sha256": binding.get("release_manifest_sha256"),
            "candidate_versions": binding.get("candidate_versions"),
            "bundle_hashes": binding.get("bundle_hashes"),
        }
        for key, expected in runtime_binding.items():
            if not expected or not status.get(key) or status.get(key) != expected:
                failures.append(f"RUNTIME_RELEASE_BINDING_MISMATCH:{key}")
    decisions = payloads.get("api/decisions")
    if isinstance(decisions, dict):
        candidates = decisions.get("candidates")
        symbols = decisions.get("symbols")
        matrix = decisions.get("matrix")
        valid_candidates = isinstance(candidates, list) and all(
            isinstance(candidate, str) and bool(candidate.strip()) for candidate in candidates
        )
        valid_symbols = isinstance(symbols, list) and all(
            isinstance(symbol, str) and bool(symbol.strip()) for symbol in symbols
        )
        if not valid_candidates or list(candidates) != list(binding.get("candidate_ids", ())):
            failures.append("DECISION_CANDIDATE_ROSTER_MISMATCH")
        if not valid_symbols or set(symbols) != set(REFERENCE_SYMBOLS):
            failures.append("DECISION_SYMBOL_ROSTER_MISMATCH")
        valid_matrix = isinstance(matrix, list) and all(
            isinstance(item, dict)
            and isinstance(item.get("candidate_id"), str)
            and isinstance(item.get("symbol"), str)
            for item in matrix
        )
        if valid_candidates and valid_symbols and valid_matrix:
            expected_keys = {
                (candidate, symbol)
                for candidate in candidates
                for symbol in symbols
            }
            actual_keys = {
                (item["candidate_id"], item["symbol"])
                for item in matrix
            }
        else:
            expected_keys = actual_keys = None
        if (not valid_matrix or expected_keys is None
                or len(actual_keys) != len(matrix)
                or actual_keys != expected_keys):
            failures.append("DECISION_MATRIX_IDENTITY_INCOMPLETE")
    return {"status": "OK" if not failures else "BLOCKED",
            "services": service_status, "endpoints": sorted(payloads),
            "release_binding": binding,
            "failures": failures, "live_execution_enabled":
            status.get("live_execution_enabled") if isinstance(status, dict) else None}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/opt/tradebot/reference-current"))
    parser.add_argument("--state-dir", type=Path, default=Path("/var/lib/tradebot/reference-shadow"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    result = check(root=args.root.resolve(), state_dir=args.state_dir, port=args.port)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0 if result["status"] == "OK" else 2


if __name__ == "__main__":
    raise SystemExit(main())
