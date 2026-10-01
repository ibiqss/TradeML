"""Cross-check the three-reference economic replay in VectorBT and Backtrader.

The economic replay in :mod:`three_reference_validation` owns the causal
5-minute fill and funding model.  This supplementary, validation-only runner
does not regenerate signals or select parameters.  It gives each engine the
already-resolved scenario fills, asks both engines for gross price PnL, then
recomposes the immutable fee/slippage/funding ledger outside the engine.  A
PASS therefore means the two independent engines agree with the economic
fill ledger; it is not a signal-quality or portfolio-risk approval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.independent_backtest_surface import Trade, _backtrader_gross, _vectorbt_gross

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "analysis/reports/three_reference_validation_v1/scenario_trades.parquet"
DEFAULT_OUTPUT = ROOT / "analysis/reports/three_reference_validation_v1/engine_parity.json"
SCENARIOS = ("S0_ZERO", "S1_ACCOUNT_REALISTIC", "S2_OPERATIONAL_P75", "S3_HOSTILE_100", "S4_TAIL_200")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    if not len(arr):
        return {"trades": 0, "net_bps": None, "pf": None, "max_dd_bps": None}
    curve = np.concatenate(([0.0], np.cumsum(arr)));
    wins, losses = arr[arr > 0.0], arr[arr < 0.0]
    return {
        "trades": int(len(arr)),
        "net_bps": float(arr.sum()),
        "avg_bps": float(arr.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "max_dd_bps": float(np.max(np.maximum.accumulate(curve) - curve)),
        "win_rate_pct": float(100.0 * len(wins) / len(arr)),
    }


def _trade(row: dict[str, Any], index: int) -> Trade:
    side = str(row["side"]).upper()
    return Trade(
        trade_id=f"{row['candidate_id']}|{row['scenario_id']}|{row.get('symbol','NA')}|{index}",
        symbol=str(row.get("symbol", "UNKNOWN")),
        side=side,
        signal_time=str(row.get("signal_time")) if row.get("signal_time") is not None else None,
        entry_time=str(row.get("actual_entry_time")) if row.get("actual_entry_time") is not None else None,
        exit_time=str(row.get("actual_exit_time")) if row.get("actual_exit_time") is not None else None,
        entry_price=float(row["entry_price"]),
        exit_price=float(row["exit_price"]),
        source_gross_bps=float(row["gross_return_bps"]),
        source_net_bps=float(row["net_return_bps"]),
        fee_bps=float(row.get("entry_fee_bps", 0.0) or 0.0) + float(row.get("exit_fee_bps", 0.0) or 0.0),
        slippage_bps=float(row.get("entry_slippage_bps", 0.0) or 0.0) + float(row.get("exit_slippage_bps", 0.0) or 0.0),
        risk_net_bps=None,
        source_exit_reason=str(row.get("exit_reason")) if row.get("exit_reason") is not None else None,
    )


def _recompose(row: dict[str, Any], gross_bps: float) -> float:
    fee = float(row.get("entry_fee_bps", 0.0) or 0.0) + float(row.get("exit_fee_bps", 0.0) or 0.0)
    slip = float(row.get("entry_slippage_bps", 0.0) or 0.0) + float(row.get("exit_slippage_bps", 0.0) or 0.0)
    floor = float(row.get("minimum_round_trip_cost_bps", 0.0) or 0.0)
    extra = max(0.0, floor - fee - slip)
    funding = float(row.get("funding_pnl_bps", 0.0) or 0.0)
    return float(gross_bps - fee - slip - extra + funding)


def _check_engine(rows: list[dict[str, Any]], engine: str) -> dict[str, Any]:
    trades = [_trade(row, i) for i, row in enumerate(rows)]
    if engine == "vectorbt":
        result, gross_values = _vectorbt_gross(trades)
    else:
        result, gross_values = _backtrader_gross(trades)
    if result.get("status") != "PASS":
        return {"status": result.get("status", "ERROR"), "engine": result, "net": None}
    net_values = [_recompose(row, value) for row, value in zip(rows, gross_values, strict=True)]
    expected = [float(row["net_return_bps"]) for row in rows]
    deltas = [abs(a - b) for a, b in zip(net_values, expected, strict=True)]
    passed = len(deltas) == len(rows) and (not deltas or max(deltas) <= 1e-6)
    return {
        "status": "PASS" if passed else "FAIL",
        "engine": result,
        "net": _summary(net_values),
        "net_max_abs_delta_bps": float(max(deltas)) if deltas else 0.0,
        "net_mismatch_count": int(sum(delta > 1e-6 for delta in deltas)),
    }


def run(input_path: Path = DEFAULT_INPUT) -> dict[str, Any]:
    frame = pd.read_parquet(input_path)
    required = {"candidate_id", "scenario_id", "status", "side", "entry_price", "exit_price", "gross_return_bps", "net_return_bps"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"scenario ledger missing columns: {missing}")
    results: dict[str, Any] = {}
    for candidate_id, candidate_frame in frame.groupby("candidate_id", sort=True):
        results[str(candidate_id)] = {"scenarios": {}}
        for scenario_id in SCENARIOS:
            rows_frame = candidate_frame.loc[(candidate_frame["scenario_id"] == scenario_id) & (candidate_frame["status"] == "OK")]
            rows = rows_frame.to_dict(orient="records")
            vectorbt = _check_engine(rows, "vectorbt")
            backtrader = _check_engine(rows, "backtrader")
            results[str(candidate_id)]["scenarios"][scenario_id] = {
                "trade_count": len(rows),
                "vectorbt": vectorbt,
                "backtrader": backtrader,
                "status": "PASS" if vectorbt["status"] == "PASS" and backtrader["status"] == "PASS" else "FAIL",
            }
    statuses = [scenario["status"] for candidate in results.values() for scenario in candidate["scenarios"].values()]
    return {
        "schema_version": "three_reference_economic_engine_parity_v1",
        "report": "THREE_REFERENCE_ECONOMIC_ENGINE_PARITY",
        "input": {"path": str(input_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(input_path), "rows": int(len(frame))},
        "engines": ["vectorbt", "backtrader"],
        "candidates": results,
        "status": "PASS" if statuses and all(status == "PASS" for status in statuses) else "FAIL",
        "scope_note": "Engine parity covers resolved scenario fills and cost recomposition. It does not regenerate signals, prove untouched holdout, or validate synchronous wallet/portfolio risk.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--save", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    path = Path(args.input).resolve(); output = Path(args.save).resolve()
    report = run(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    report["report_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(output), "candidates": list(report["candidates"])}, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
