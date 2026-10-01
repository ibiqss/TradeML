# -*- coding: utf-8 -*-
"""Audit the immutable 69k LONG parent reference before new research.

The selected V21 wallet replay depends on a frozen parent ledger.  This audit
does not recreate, rank, or promote a signal.  It verifies the exact ledger
that future parent-only research must use, records its source lineage, and
explicitly surfaces the remaining contract gap: the current lifecycle
blueprint consumes a recorded parent signal rather than a standalone signal
generator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

VERSION = "long_69k_parent_contract_audit_v1"
SELECTED_VARIANT = "canonical_raw_parent"
EXPECTED_PARENT_TRADES = 250
EXPECTED_PARENT_NET_BPS = 69255.74988684748

SOURCE_LEDGER = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260831.csv"
WALLET_REPLAY = ROOT / "analysis/reports/long_69k_overlay_budget_replay_v21_100usd_10x_20260831.json"
LIFECYCLE_BLUEPRINT = ROOT / "analysis/strategy_factory/blueprints/long_69k_lifecycle_v23.json"
RECONSTRUCTION_REPORT = ROOT / "analysis/reports/long_69k_parent_reconstruction_20260831.json"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_contract_audit_20260904.json"

REQUIRED_LEDGER_COLUMNS = (
    "trade_id",
    "symbol",
    "signal_time",
    "parent_entry_time",
    "parent_entry_price",
    "parent_net_return_bps",
    "parent_exit_time",
    "parent_exit_reason",
)


def _resolve_archived_artifact(path: Path) -> Path:
    """Resolve only the managed archive relocation for a known artifact."""

    if path.exists():
        return path
    archived = ROOT / "archive" / "strategy_surface_overflow_20260903" / path.name
    return archived if archived.exists() else path


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"missing required artifact: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _finite_number(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {field}: {value!r}")
    return number


def _summary(values: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    winners = numeric.loc[numeric > 0.0]
    losers = numeric.loc[numeric < 0.0]
    equity = numeric.cumsum()
    peak = pd.concat([pd.Series([0.0]), equity]).cummax().iloc[1:]
    drawdown = peak - equity
    return {
        "trade_count": int(len(numeric)),
        "positive_trades": int(len(winners)),
        "negative_trades": int(len(losers)),
        "net_return_bps": float(numeric.sum()),
        "winner_bps": float(winners.sum()),
        "loser_bps": float(losers.sum()),
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "max_drawdown_bps": float(drawdown.max()) if len(drawdown) else 0.0,
        "worst_return_bps": float(numeric.min()) if len(numeric) else None,
        "median_return_bps": float(numeric.median()) if len(numeric) else None,
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def build_report() -> dict[str, Any]:
    """Return a strict lineage/completeness audit without writing strategy state."""

    source_ledger = _resolve_archived_artifact(SOURCE_LEDGER)
    if not source_ledger.exists():
        raise FileNotFoundError(f"missing parent ledger: {SOURCE_LEDGER}")
    ledger = pd.read_csv(source_ledger)
    missing_columns = sorted(set(REQUIRED_LEDGER_COLUMNS).difference(ledger.columns))
    _require(not missing_columns, f"parent ledger missing columns: {missing_columns}")

    parent = ledger.copy()
    _require(len(parent) == EXPECTED_PARENT_TRADES, f"expected {EXPECTED_PARENT_TRADES} parent rows, got {len(parent)}")
    _require(not parent["trade_id"].astype(str).duplicated().any(), "selected parent ledger contains duplicate trade_id")
    _require(set(parent["symbol"].astype(str)).issubset({"BTC", "ETH", "SOL"}), "parent ledger contains unsupported symbol")

    for field in ("parent_entry_price", "parent_net_return_bps"):
        parent[field] = pd.to_numeric(parent[field], errors="coerce")
        _require(parent[field].notna().all(), f"parent ledger has invalid {field}")
        _require(pd.Series(parent[field]).map(math.isfinite).all(), f"parent ledger has non-finite {field}")

    for field in ("signal_time", "parent_entry_time", "parent_exit_time"):
        parent[field] = pd.to_datetime(parent[field], errors="coerce", utc=True)
        _require(parent[field].notna().all(), f"parent ledger has invalid {field}")

    _require((parent["parent_entry_time"] > parent["signal_time"]).all(), "parent entry must follow its signal")
    _require((parent["parent_exit_time"] >= parent["parent_entry_time"]).all(), "parent exit precedes entry")

    parent = parent.sort_values(["signal_time", "symbol", "trade_id"], kind="stable").reset_index(drop=True)
    metrics = _summary(parent["parent_net_return_bps"])
    _require(
        abs(float(metrics["net_return_bps"]) - EXPECTED_PARENT_NET_BPS) <= 1e-5,
        f"frozen parent net mismatch: {metrics['net_return_bps']} vs {EXPECTED_PARENT_NET_BPS}",
    )

    entry_delay_hours = (parent["parent_entry_time"] - parent["signal_time"]).dt.total_seconds() / 3600.0
    holding_hours = (parent["parent_exit_time"] - parent["parent_entry_time"]).dt.total_seconds() / 3600.0
    timing = {
        "entry_delay_hours": {
            "min": float(entry_delay_hours.min()),
            "median": float(entry_delay_hours.median()),
            "max": float(entry_delay_hours.max()),
            "exact_n_plus_5_count": int((entry_delay_hours == 5.0).sum()),
        },
        "holding_hours": {
            "min": float(holding_hours.min()),
            "median": float(holding_hours.median()),
            "max": float(holding_hours.max()),
        },
        "exit_reasons": {str(key): int(value) for key, value in parent["parent_exit_reason"].astype(str).value_counts().items()},
    }

    per_symbol = {
        str(symbol): _summary(part["parent_net_return_bps"])
        for symbol, part in parent.groupby(parent["symbol"].astype(str), sort=True)
    }

    wallet_path = _resolve_archived_artifact(WALLET_REPLAY)
    wallet = _read_json(wallet_path)
    wallet_core = wallet.get("core_reference", {})
    wallet_selected = wallet.get("selected_result", {})
    wallet_base = wallet_selected.get("base", {}) if isinstance(wallet_selected, dict) else {}
    wallet_stress = wallet_selected.get("stress", {}) if isinstance(wallet_selected, dict) else {}
    wallet_checks = {
        "core_trade_count_matches": int(wallet_core.get("trades", -1)) == EXPECTED_PARENT_TRADES,
        "core_bps_matches": abs(_finite_number(wallet_core.get("net_return_bps"), "wallet core net") - EXPECTED_PARENT_NET_BPS) <= 1e-5,
        "selected_overlay_budget_pct": wallet.get("selected_overlay_budget_pct"),
        "selected_base_final_equity_usd": wallet_base.get("final_equity_usd"),
        "selected_base_net_profit_usd": wallet_base.get("net_profit_usd"),
        "selected_stress_final_equity_usd": wallet_stress.get("final_equity_usd"),
        "selected_stress_net_profit_usd": wallet_stress.get("net_profit_usd"),
    }
    _require(wallet_checks["core_trade_count_matches"], "wallet replay core trade count mismatch")
    _require(wallet_checks["core_bps_matches"], "wallet replay core bps mismatch")

    reconstruction_path = _resolve_archived_artifact(RECONSTRUCTION_REPORT)
    reconstruction = _read_json(reconstruction_path) if reconstruction_path.exists() else None
    reconstruction_passed = bool(
        isinstance(reconstruction, dict)
        and reconstruction.get("status") == "PARENT_PARITY_PASS"
        and reconstruction.get("parity", {}).get("mismatch_count") == 0
    )
    blueprint = _read_json(LIFECYCLE_BLUEPRINT)
    parent_trigger = blueprint.get("trigger", {}).get("parent") if isinstance(blueprint.get("trigger"), dict) else None
    frozen_parent = bool(isinstance(parent_trigger, str) and "frozen" in parent_trigger.lower())
    completeness = {
        "parent_signal_generator": (
            "LEGACY_RECONSTRUCTED_PARITY_PASS" if reconstruction_passed else
            "INCOMPLETE_LEDGER_REFERENCE_ONLY" if frozen_parent else "DECLARED"
        ),
        "parent_entry_rule": "N_PLUS_5_NEXT_OPEN_PARITY_VERIFIED" if reconstruction_passed else "DECLARED_RECORDED_ENTRY" if frozen_parent else "CHECK_REQUIRED",
        "parent_exit_rule": blueprint.get("exit_model", {}).get("parent") if isinstance(blueprint.get("exit_model"), dict) else None,
        "parent_invalidation_rule": "CATASTROPHE_STOP_IN_WALLET_REPLAY; STRUCTURAL_RULE_NOT_ACCEPTED",
        "status": "LEGACY_PARITY_PASS_BLUEPRINT_COMPLETION_REQUIRED" if reconstruction_passed else "PARENT_CONTRACT_INCOMPLETE" if frozen_parent else "PARENT_CONTRACT_REVIEW_REQUIRED",
    }

    source_files = {
        "parent_ledger": str(source_ledger.relative_to(ROOT)).replace("\\", "/"),
        "parent_ledger_sha256": _sha256(source_ledger),
        "wallet_replay": str(wallet_path.relative_to(ROOT)).replace("\\", "/"),
        "wallet_replay_sha256": _sha256(wallet_path),
        "lifecycle_blueprint": str(LIFECYCLE_BLUEPRINT.relative_to(ROOT)).replace("\\", "/"),
        "lifecycle_blueprint_sha256": _sha256(LIFECYCLE_BLUEPRINT),
        "reconstruction_report": str(reconstruction_path.relative_to(ROOT)).replace("\\", "/") if reconstruction_path.exists() else None,
        "reconstruction_report_sha256": _sha256(reconstruction_path),
    }

    return {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_CONTRACT_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "selected_variant": SELECTED_VARIANT,
        "source": source_files,
        "frozen_parent": {
            "expected_trade_count": EXPECTED_PARENT_TRADES,
            "expected_net_return_bps": EXPECTED_PARENT_NET_BPS,
            "metrics": metrics,
            "by_symbol": per_symbol,
            "timing": timing,
        },
        "wallet_reference": wallet_checks,
        "contract_completeness": completeness,
        "reconstruction": {
            "available": reconstruction is not None,
            "status": reconstruction.get("status") if isinstance(reconstruction, dict) else "MISSING",
            "parity_pass": reconstruction_passed,
            "mismatch_count": reconstruction.get("parity", {}).get("mismatch_count") if isinstance(reconstruction, dict) else None,
        },
        "decision": {
            "status": "PARENT_BLUEPRINT_COMPLETION_REQUIRED" if reconstruction_passed else "RESEARCH_FOUNDATION_REQUIRED",
            "reason": (
                "Ledger, V21 wallet and legacy event reconstruction all match. The execution logic is still distributed across legacy modules and must be promoted into one explicit parent blueprint before shadow eligibility."
                if reconstruction_passed else
                "Ledger and V21 wallet lineage match, but the parent signal remains a frozen recorded reference rather than a standalone executable contract."
            ),
            "next_step": (
                "Build a standalone parent blueprint adapter from the parity-passed legacy chain, then use that adapter for controlled entry/regime research."
                if reconstruction_passed else
                "Build and parity-check a canonical parent signal reconstruction before testing new parent entry, regime, stop or profit-taking hypotheses."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT), help="audit report path")
    args = parser.parse_args()
    report = build_report()
    report_path = Path(args.save).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["decision"]["status"], "parent": report["frozen_parent"]["metrics"], "wallet": report["wallet_reference"], "report": str(report_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
