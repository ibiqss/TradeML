# -*- coding: utf-8 -*-
"""Evidence ledger helpers for reproducible research runs."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.feature_layer import build_feature_readiness_report
from data.futures_context import (
    LONG_HISTORY_CONTEXTS,
    context_file_candidates,
    coverage_report,
    read_context_table,
    validate_context_frame,
)
from data.historical_loader import resolve_historical_path, read_historical_table


SCHEMA_VERSION = "evidence_ledger_v1"
FEATURE_LAYER_VERSION = "feature_layer_v1"
HISTORICAL_SCHEMA_VERSION = "historical_schema_v1"
FUTURES_CONTEXT_SCHEMA_VERSION = "futures_context_v1"


def utc_run_id(label: str, symbol: str, timeframe: str = "1h") -> str:
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_label = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in label.lower())
    return f"{now}_{symbol.upper()}_{timeframe}_{safe_label}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def _git_status(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain=v1"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except Exception:
        return None
    return result.stdout


def _git_diff(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "diff", "--no-ext-diff"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except Exception:
        return None
    return result.stdout


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _path_sha256_if_exists(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    return file_sha256(path)


def dataset_evidence(symbol: str, data_dir: Path, timeframe: str = "1h") -> dict[str, Any]:
    path = resolve_historical_path(symbol, data_dir, timeframe)
    df = read_historical_table(path, strict=False)
    return {
        "path": str(path),
        "format": path.suffix.lower().lstrip("."),
        "rows": int(len(df)),
        "start": str(pd.Timestamp(df["timestamp"].iloc[0])) if not df.empty else None,
        "end": str(pd.Timestamp(df["timestamp"].iloc[-1])) if not df.empty else None,
        "schema_version": HISTORICAL_SCHEMA_VERSION,
        "sha256": file_sha256(path),
    }


def feature_evidence(symbol: str, data_dir: Path, timeframe: str = "1h") -> dict[str, Any]:
    path = resolve_historical_path(symbol, data_dir, timeframe)
    df = read_historical_table(path, strict=False)
    readiness = build_feature_readiness_report(df)
    stable_payload = {
        "feature_layer_version": FEATURE_LAYER_VERSION,
        "source_data_sha256": file_sha256(path),
        "readiness": readiness,
    }
    payload_json = json.dumps(stable_payload, sort_keys=True, default=str).encode("utf-8")
    return {
        "feature_layer_version": FEATURE_LAYER_VERSION,
        "readiness": readiness,
        "fingerprint": hashlib.sha256(payload_json).hexdigest(),
    }


def futures_context_evidence(
    symbol: str,
    context_dir: Path = Path("data/futures_context"),
    timeframe: str = "1h",
) -> dict[str, Any]:
    contexts: dict[str, Any] = {}
    context_names = list(LONG_HISTORY_CONTEXTS)
    for context in context_names:
        candidates = context_file_candidates(symbol, context, timeframe=timeframe, context_dir=context_dir)
        path = next((item for item in candidates if item.exists()), None)
        if path is None:
            contexts[context] = {
                "status": "MISSING",
                "schema_version": FUTURES_CONTEXT_SCHEMA_VERSION,
                "path": None,
            }
            continue
        normalized_context = context
        df = read_context_table(path, normalized_context, strict=False)
        validation_errors = validate_context_frame(
            df, normalized_context, expected_symbol=symbol
        )
        contexts[context] = {
            "status": "PASS" if not validation_errors else "FAIL",
            "schema_version": FUTURES_CONTEXT_SCHEMA_VERSION,
            "path": str(path),
            "format": path.suffix.lower().lstrip("."),
            "sha256": file_sha256(path),
            "validation_errors": validation_errors,
            "coverage": coverage_report(df, normalized_context),
        }
    return contexts


def write_manifest(
    *,
    root: Path,
    run_id: str,
    run_type: str,
    symbol: str,
    timeframe: str,
    data_dir: Path,
    script: str,
    params: dict[str, Any],
    result: dict[str, Any],
    output_path: Path | None = None,
    context_dir: Path | None = None,
) -> Path:
    runs_dir = root / "analysis" / "runs" / run_id
    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = runs_dir / "manifest.json"
    script_path = root / script
    output = output_path if output_path is None or output_path.is_absolute() else root / output_path
    git_status = _git_status(root)
    git_diff = _git_diff(root)
    resolved_context_dir = context_dir if context_dir is not None else root / "data" / "futures_context"
    if not resolved_context_dir.is_absolute():
        resolved_context_dir = root / resolved_context_dir
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "run_type": run_type,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "data": dataset_evidence(symbol, data_dir, timeframe),
        "features": feature_evidence(symbol, data_dir, timeframe),
        "futures_context": futures_context_evidence(symbol, resolved_context_dir, timeframe),
        "context_contract": {
            "context_dir": str(resolved_context_dir),
            "included_contexts": list(LONG_HISTORY_CONTEXTS),
            "timestamp_semantics": {
                "bar_timestamp": "candle_open_time",
                "decision_availability": "closed-candle features/context at timestamp t are usable only after candle t closes",
            },
        },
        "execution": {
            "git_commit": _git_commit(root),
            "git_dirty": bool(git_status.strip()) if git_status is not None else None,
            "git_status_sha256": _sha256_text(git_status) if git_status is not None else None,
            "git_diff_sha256": _sha256_text(git_diff) if git_diff is not None else None,
            "script": script,
            "script_sha256": _path_sha256_if_exists(script_path),
            "params": params,
            "output_path": str(output_path) if output_path else None,
            "output_sha256": _path_sha256_if_exists(output),
        },
        "result": result,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return manifest_path


def summarize_hypothesis_report(report: dict[str, Any]) -> dict[str, Any]:
    hypotheses = report.get("hypotheses", [])
    ranked = report.get("ranking", [])
    best_name = ranked[0] if ranked else None
    best = next((item for item in hypotheses if item.get("name") == best_name), None)
    best_full = best.get("full", {}) if isinstance(best, dict) else {}
    return {
        "report": report.get("report"),
        "ranking": ranked,
        "best_hypothesis": best_name,
        "best_score": best_full.get("score"),
        "best_total_trades": best_full.get("total_trades"),
        "best_total_pnl_pct": best_full.get("total_pnl_pct"),
        "best_profit_factor": best_full.get("profit_factor"),
        "best_max_drawdown": best_full.get("max_drawdown"),
    }


def summarize_audit_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "overall_status": report.get("overall_status"),
        "symbols": report.get("symbols"),
        "historical_data": [
            {
                "symbol": item.get("symbol"),
                "status": item.get("status"),
                "rows": item.get("rows"),
                "start": item.get("start"),
                "end": item.get("end"),
            }
            for item in report.get("historical_data", [])
        ],
    }
