"""Deterministic evidence helpers shared by the equity research pipelines."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def stable_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(root: Path | None = None) -> dict[str, Any]:
    cwd = str(root or Path.cwd())
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()
        porcelain = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout
        return {
            "commit": commit,
            "dirty": bool(porcelain.strip()),
            "status_sha256": sha256_bytes(porcelain.encode("utf-8")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "status_sha256": None}


def artifact_metadata(
    *,
    schema_version: str,
    parameters: dict[str, Any],
    source_paths: list[Path] | tuple[Path, ...] = (),
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "source_hashes": {
            str(path): sha256_file(path) for path in source_paths if path.exists() and path.is_file()
        },
        "parameters": parameters,
        "promotion_allowed": False,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(payload, indent=2, sort_keys=True, default=str).encode("utf-8"))

