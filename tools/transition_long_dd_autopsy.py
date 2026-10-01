# -*- coding: utf-8 -*-
"""Research-only DD autopsy for standalone Transition LONG validations.

This report explains why a candidate's linear bps equity curve draws down.  It
does not combine mechanisms, rerun a backtest, create a candidate, or change a
runtime configuration.  Validation artifacts remain the source of truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash


DEFAULT_FILES = (
    "transition_v3_body_volume_acceptance_w36_h1440_validation_1800d_20260902.json",
    "transition_v3_oi_flush_flow_recovery_w24_h192_validation_1800d_20260902.json",
    "transition_v3_breadth_thrust_w36_h1440_validation_1800d_20260902.json",
)


def _segment(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: row["signal_time"])
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in ordered], dtype=float)
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "max_dd_bps": 0.0, "peak_time": None, "trough_time": None, "segment": []}
    equity = np.cumsum(values)
    peaks = np.maximum.accumulate(equity)
    dd = equity - peaks
    trough = int(dd.argmin())
    peak = int(np.argmax(equity[: trough + 1]))
    losses = sorted((float(row.get("net_return_bps", 0.0)) for row in ordered if float(row.get("net_return_bps", 0.0)) < 0.0))
    winner_sum = float(sum(row.get("net_return_bps", 0.0) for row in ordered if float(row.get("net_return_bps", 0.0)) > 0.0))
    loss_sum = float(sum(row.get("net_return_bps", 0.0) for row in ordered if float(row.get("net_return_bps", 0.0)) < 0.0))
    return {
        "trades": int(len(values)),
        "net_bps": float(values.sum()),
        "max_dd_bps": float(abs(dd.min())),
        "peak_time": ordered[peak]["signal_time"],
        "trough_time": ordered[trough]["signal_time"],
        "drawdown_trade_count": int(trough - peak + 1),
        "drawdown_segment": [
            {"symbol": row.get("symbol"), "signal_time": row.get("signal_time"), "net_bps": float(row.get("net_return_bps", 0.0))}
            for row in ordered[peak : trough + 1]
        ],
        "positive_trades": int(sum(value > 0.0 for value in values)),
        "negative_trades": int(sum(value < 0.0 for value in values)),
        "winner_sum_bps": winner_sum,
        "loss_sum_bps": loss_sum,
        "losses_below_minus_1000": int(sum(value <= -1000.0 for value in losses)),
        "losses_below_minus_2000": int(sum(value <= -2000.0 for value in losses)),
        "top3_loss_share_pct": float((-sum(losses[:3]) / -loss_sum) * 100.0) if loss_sum < 0 and len(losses) >= 3 else None,
        "worst_losses": [
            {"symbol": row.get("symbol"), "signal_time": row.get("signal_time"), "net_bps": float(row.get("net_return_bps", 0.0))}
            for row in sorted(ordered, key=lambda row: float(row.get("net_return_bps", 0.0)))[:8]
        ],
    }


def run(files: tuple[str, ...] = DEFAULT_FILES) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for filename in files:
        path = Path("analysis/reports") / filename
        report = json.loads(path.read_text(encoding="utf-8"))
        result = report["results"][0]
        trades = result.get("trades", [])
        pooled = _segment(trades)
        by_symbol = {symbol: _segment([row for row in trades if row.get("symbol") == symbol]) for symbol in sorted({row.get("symbol") for row in trades})}
        output[filename] = {
            "research_mechanism": result.get("research_mechanism"),
            "profile": result.get("spec", {}).get("execution_profile"),
            "pooled": pooled,
            "by_symbol": by_symbol,
            "exit_reasons": result.get("pooled", {}).get("exit_reasons", {}),
            "gates": result.get("gates", {}),
        }
    return {
        "schema_version": "transition_long_dd_autopsy_v1",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "policy": "standalone validation artifacts; no mechanism or regime combination",
        "files": output,
        "report_hash": canonical_hash(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", default=list(DEFAULT_FILES))
    parser.add_argument("--save", default="analysis/reports/transition_long_dd_autopsy_1800d_20260902.json")
    args = parser.parse_args()
    report = run(tuple(args.files))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path}")
    for filename, value in report["files"].items():
        pooled = value["pooled"]
        print(filename, "trades", pooled["trades"], "net", round(pooled["net_bps"]), "dd", round(pooled["max_dd_bps"]), "losses<-1k", pooled["losses_below_minus_1000"], "losses<-2k", pooled["losses_below_minus_2000"])


if __name__ == "__main__":
    main()
