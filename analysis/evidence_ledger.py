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
from data.historical_loader import resolve_historical_path, read_historical_table


SCHEMA_VERSION = "evidence_ledger_v1"
FEATURE_LAYER_VERSION = "feature_layer_v1"
HISTORICAL_SCHEMA_VERSION = "historical_schema_v1"


def utc_run_id(label: str, symbol: str, timeframe: str = "15m") -> str:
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
            timeout=10,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def dataset_evidence(symbol: str, data_dir: Path, timeframe: str = "15m") -> dict[str, Any]:
    path = resolve_historical_path(symbol, data_dir, timeframe)
    df = read_historical_table(path)
    return {
        "path": str(path),
        "format": path.suffix.lower().lstrip("."),
        "rows": int(len(df)),
        "start": str(pd.Timestamp(df["timestamp"].iloc[0])) if not df.empty else None,
        "end": str(pd.Timestamp(df["timestamp"].iloc[-1])) if not df.empty else None,
        "schema_version": HISTORICAL_SCHEMA_VERSION,
        "sha256": file_sha256(path),
    }


def feature_evidence(symbol: str, data_dir: Path, timeframe: str = "15m") -> dict[str, Any]:
    path = resolve_historical_path(symbol, data_dir, timeframe)
    df = read_historical_table(path)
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
) -> Path:
    runs_dir = root / "analysis" / "runs" / run_id
    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = runs_dir / "manifest.json"
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "run_type": run_type,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "data": dataset_evidence(symbol, data_dir, timeframe),
        "features": feature_evidence(symbol, data_dir, timeframe),
        "execution": {
            "git_commit": _git_commit(root),
            "script": script,
            "params": params,
            "output_path": str(output_path) if output_path else None,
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
