# -*- coding: utf-8 -*-
"""Replay the frozen sideways-short 1h mechanism on the common 730d window.

This runner is deliberately narrow: it reuses the existing causal signal and
contract-native replay implementation, changes only the frozen research
window/universe, and writes a research report plus an immutable trade ledger.
It cannot create a blueprint, shadow bundle, active pointer, or live config.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory import regime_completion_pipeline as pipeline  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
CANDIDATE = "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48"
PROTOCOL_PATH = ROOT / "analysis" / "strategy_factory" / "protocols" / "sideways_short_upper_flow_confirm_1h_730d_v1.json"
SOURCE_BLUEPRINT = ROOT / "analysis" / "runs" / "sideways_short_upper_flow_confirm_h48_20260814T144029Z_47b20837fd_component_horizon_repair_v1" / "artifacts" / "blueprint.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=days)
    return [row for row in rows if start <= pipeline._ts(row["signal_time"]) <= end]


def _leave_one_out(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for symbol in SYMBOLS:
        subset = [row for row in rows if row.get("symbol") != symbol]
        output[f"without_{symbol}"] = {
            "trade_count": len(subset),
            "risk_summary": pipeline._risk_summary(subset),
        }
    return output


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    frames = pipeline._load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context")
    common_end = min(pipeline._ts(frame.index.max()) for frame in frames.values())
    common_start = common_end - pd.Timedelta(days=730)

    # These module-local values affect only this process and make the reused
    # evaluator report the frozen 730d / 120d / last-30%-holdout policy.
    pipeline.SCOPE_DAYS = 730
    pipeline.RECENT_DAYS = 120
    pipeline.HOLDOUT_DAYS = 219

    result = pipeline._evaluate(
        CANDIDATE,
        frames,
        common_start,
        common_end,
        leverage=10.0,
        risk_budget_pct=0.05,
        horizon_override=24,
        stop_override=2.0,
        break_even_override=1.5,
        trailing_activation_override=2.0,
        trailing_atr_override=2.0,
    )
    rows = [dict(row) for row in result["rows"] if common_start <= pipeline._ts(row["signal_time"]) <= common_end]
    metrics = result["metrics"]
    gates = dict(result["gates"])
    gates["minimum_trade_count"] = {
        "status": "PASS" if len(rows) >= 80 else "FAIL",
        "value": len(rows),
        "minimum": 80,
    }
    gates["holdout_last_30pct"] = {
        "status": "PASS" if float(metrics["holdout_54d"]["net_return_bps"]) > 0 else "FAIL",
        "value": metrics["holdout_54d"].get("net_return_bps"),
        "window_days": 219,
    }
    gates["multi_coin_contribution"] = {
        "status": "PASS" if sum(1 for value in metrics.get("by_symbol", {}).values() if value.get("summary", {}).get("net_return_bps", 0) > 0) >= 2 else "FAIL",
        "by_symbol": metrics.get("by_symbol", {}),
    }
    gates["leave_one_coin_out"] = {
        "status": "REPORTED",
        "results": _leave_one_out(rows),
    }

    hard_gate_keys = {
        "full_pf",
        "recent_positive",
        "holdout_positive",
        "holdout_last_30pct",
        "stress_positive",
        "no_better_shifted",
        "random_timing",
        "walk_forward",
        "multi_coin_contribution",
    }
    hard_failures = [
        key for key in hard_gate_keys
        if isinstance(gates.get(key), dict) and gates[key].get("status") not in {"PASS", "REPORTED"}
    ]
    if len(rows) < 80:
        research_status = "RESEARCH_MORE_UNDERPOWERED"
    elif hard_failures:
        research_status = "KILL"
    else:
        research_status = "PASS"

    report = {
        "schema_version": "sideways_short_common_730d_research_v1",
        "research_only": True,
        "live_promotion": False,
        "active_registry_mutated": False,
        "candidate_id": CANDIDATE,
        "protocol_id": protocol["protocol_id"],
        "decision": research_status,
        "kill_reasons": hard_failures,
        "scope": {
            "symbols": list(SYMBOLS),
            "primary_timeframe": "1h",
            "execution_timeframe": "1h",
            "common_start": common_start.isoformat(),
            "common_end": common_end.isoformat(),
            "days": 730,
            "recent_days": 120,
            "holdout_days": 219,
        },
        "frozen_lineage": {
            "protocol_sha256": _sha256(PROTOCOL_PATH),
            "source_blueprint_sha256": _sha256(SOURCE_BLUEPRINT),
            "signal_implementation": "analysis/strategy_factory/regime_completion_pipeline.py::_signal_map",
            "replay_implementation": "analysis/strategy_factory/regime_completion_pipeline.py::_evaluate/_replay",
            "no_threshold_or_exit_change": True,
            "horizon_override": 24,
            "required_context": ["ohlcv", "aggtrade_large_flow"],
        },
        "metrics": _json_safe(metrics),
        "gates": _json_safe(gates),
        "event_counts": {
            symbol: metrics.get("by_symbol", {}).get(symbol, {}).get("indices", 0)
            for symbol in SYMBOLS
        },
        "trade_ledger_path": "analysis/reports/sideways_short_upper_flow_confirm_1h_730d_v1_trades.parquet",
        "trade_ledger_rows": len(rows),
        "interpretation": [
            "This is an immutable-window expansion of an existing 1h mechanism, not a new strategy.",
            "A positive result below the minimum event gate remains research_more/underpowered.",
            "No registry, shadow, approved strategy, or live configuration was changed.",
        ],
        "rows": _json_safe(rows),
    }
    return report, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/sideways_short_upper_flow_confirm_1h_730d_v1.json")
    parser.add_argument("--ledger", default="analysis/reports/sideways_short_upper_flow_confirm_1h_730d_v1_trades.parquet")
    args = parser.parse_args()
    report, ledger = build_report()
    output = ROOT / args.save
    ledger_path = ROOT / args.ledger
    output.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    ledger.to_parquet(ledger_path, index=False)
    print(json.dumps({
        "output": str(output),
        "ledger": str(ledger_path),
        "decision": report["decision"],
        "trade_count": report["trade_ledger_rows"],
        "event_counts": report["event_counts"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
