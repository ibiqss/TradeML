# -*- coding: utf-8 -*-
"""Validate V22 continuation-add timing without changing the frozen parent.

The V22 workbench measured attractive add PnL but did not establish that the
chosen trigger time was better than nearby or random entries.  This module
closes that gap.  It replays the same causal V22 trigger, moves only the add
fill by +/- one closed 1h bar, and compares it with random fills inside the
same first-12-bar parent opportunity window.  Parent returns are never used to
choose an add and remain the frozen 69k reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_69k_continuation_gate_v22 import (  # noqa: E402
    ADD_HORIZON,
    FIRST_FRACTION,
    GATES,
    SECOND_FRACTION,
    WAIT_BARS,
    _build_trade_rows,
    _make_rows,
)
from analysis.strategy_factory.long_69k_pyramid_transfer_v19 import _add_leg  # noqa: E402


VERSION = "long_69k_continuation_gate_v22_validation_v1"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_continuation_gate_v22_validation_20260831.json"
RANDOM_RUNS = 200
SEED = 20260831


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _return_at(frame, trade: dict[str, Any], entry_index: int) -> float | None:
    if entry_index <= int(trade["entry_index"]) or entry_index >= int(trade["exit_index"]):
        return None
    if entry_index < 0 or entry_index >= len(frame):
        return None
    entry_price = float(frame["open"].iloc[entry_index])
    if not np.isfinite(entry_price) or entry_price <= 0.0:
        return None
    leg = _add_leg(
        frame,
        entry_index,
        int(trade["exit_index"]),
        entry_price,
        horizon=ADD_HORIZON,
        stale_mode="fixed",
        stale_bars=0,
        giveback_fraction=0.0,
    )
    return float(leg["net_return_bps"]) if leg.get("valid") else None


def _weighted_actual(rows: list[dict[str, Any]]) -> tuple[float, int]:
    total = 0.0
    count = 0
    for row in rows:
        for leg, fraction in ((1, FIRST_FRACTION), (2, SECOND_FRACTION)):
            if bool(row.get(f"add{leg}_triggered")):
                total += fraction * float(row[f"add{leg}_net_return_bps"])
                count += 1
    return float(total), count


def _weighted_stress(rows: list[dict[str, Any]], extra_bps: float = 30.0) -> float:
    total = 0.0
    for row in rows:
        for leg, fraction in ((1, FIRST_FRACTION), (2, SECOND_FRACTION)):
            if bool(row.get(f"add{leg}_triggered")):
                total += fraction * (float(row[f"add{leg}_net_return_bps"]) - extra_bps)
    return float(total)


def _folds(rows: list[dict[str, Any]], count: int = 5) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
    chunks = np.array_split(np.arange(len(ordered)), count)
    result = []
    for number, indexes in enumerate(chunks, start=1):
        subset = [ordered[int(index)] for index in indexes]
        value, legs = _weighted_actual(subset)
        result.append({"fold": number, "trade_count": len(subset), "add_leg_count": legs, "incremental_bps": value})
    return result


def _controls(
    rows: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    frames: dict[str, Any],
    *,
    random_runs: int = RANDOM_RUNS,
    seed: int = SEED,
) -> dict[str, Any]:
    by_id = {str(trade["trade_id"]): trade for trade in trades}
    actual, actual_legs = _weighted_actual(rows)
    shifted = {"minus_1h": 0.0, "plus_1h": 0.0}
    shifted_counts = {"minus_1h": 0, "plus_1h": 0}
    triggered: list[tuple[dict[str, Any], dict[str, Any], int, float]] = []

    for row in rows:
        trade = by_id[str(row["trade_id"])]
        frame = frames[str(row["symbol"])]
        for leg, fraction in ((1, FIRST_FRACTION), (2, SECOND_FRACTION)):
            if not bool(row.get(f"add{leg}_triggered")):
                continue
            actual_index = int(row[f"add{leg}_entry_index"])
            triggered.append((trade, frame, actual_index, fraction))
            for label, offset in (("minus_1h", -1), ("plus_1h", 1)):
                value = _return_at(frame, trade, actual_index + offset)
                if value is not None:
                    shifted[label] += fraction * value
                    shifted_counts[label] += 1

    rng = np.random.default_rng(seed)
    random_totals: list[float] = []
    for _ in range(random_runs):
        total = 0.0
        for trade, frame, _actual_index, fraction in triggered:
            first = int(trade["entry_index"]) + 1
            latest = min(int(trade["exit_index"]) - 1, int(trade["entry_index"]) + WAIT_BARS + 1)
            if latest < first:
                continue
            random_index = int(rng.integers(first, latest + 1))
            value = _return_at(frame, trade, random_index)
            if value is not None:
                total += fraction * value
        random_totals.append(float(total))

    random_p90 = float(np.percentile(random_totals, 90)) if random_totals else None
    pass_timing = (
        actual_legs > 0
        and all(actual > value for value in shifted.values())
        and random_p90 is not None
        and actual > random_p90
    )
    return {
        "status": "PASS" if pass_timing else "FAIL",
        "actual_incremental_bps": actual,
        "actual_leg_count": actual_legs,
        "shifted_incremental_bps": shifted,
        "shifted_leg_count": shifted_counts,
        "random": {
            "runs": random_runs,
            "p05_bps": float(np.percentile(random_totals, 5)),
            "median_bps": float(np.percentile(random_totals, 50)),
            "p90_bps": random_p90,
        },
    }


def run() -> dict[str, Any]:
    trades, frames, diagnostics = _build_trade_rows()
    scenarios: list[dict[str, Any]] = []
    for gate_name, spec in GATES.items():
        for include_second in (False, True):
            rows = _make_rows(trades, frames, spec=spec, include_second=include_second)
            controls = _controls(rows, trades, frames)
            fold_rows = _folds(rows)
            lockbox = sorted(rows, key=lambda row: str(row["signal_time"]))[-50:]
            lockbox_bps, lockbox_legs = _weighted_actual(lockbox)
            stress_bps = _weighted_stress(rows)
            gates = {
                "full_incremental_positive": controls["actual_incremental_bps"] > 0.0,
                "lockbox_incremental_positive": lockbox_bps > 0.0,
                "all_walk_forward_folds_positive": all(item["incremental_bps"] > 0.0 for item in fold_rows),
                "stress_incremental_positive": stress_bps > 0.0,
                "timing_controls_pass": controls["status"] == "PASS",
            }
            scenarios.append({
                "name": f"{gate_name}_{'add1_add2' if include_second else 'add1_only'}",
                "gate": gate_name,
                "include_second": include_second,
                "full_incremental_bps": controls["actual_incremental_bps"],
                "lockbox": {"trade_count": len(lockbox), "add_leg_count": lockbox_legs, "incremental_bps": lockbox_bps},
                "stress_incremental_bps": stress_bps,
                "walk_forward": fold_rows,
                "timing_controls": controls,
                "gates": gates,
                "all_gates_pass": all(gates.values()),
            })
    passing = [item for item in scenarios if item["all_gates_pass"]]
    passing.sort(key=lambda item: float(item["lockbox"]["incremental_bps"]), reverse=True)
    report = {
        "schema_version": VERSION,
        "report": "LONG_69K_CONTINUATION_GATE_V22_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "parent_contract": {"trade_count": len(trades), "net_return_bps": sum(float(x["net_return_bps"]) for x in trades), "status": "FROZEN_UNCHANGED"},
        "scenarios": scenarios,
        "selected": passing[0] if passing else None,
        "diagnostics": diagnostics,
        "decision": {
            "status": "ADD_TIMING_VALIDATED" if passing else "ADDS_DISABLED_TIMING_NOT_VALIDATED",
            "reason": "A continuation add is selected only when full, lockbox, every WF fold, stress and shifted/random timing all pass.",
        },
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    args = parser.parse_args()
    report = run()
    path = Path(args.save).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "selected": report["selected"], "scenarios": [{"name": x["name"], "all_gates_pass": x["all_gates_pass"], "full": x["full_incremental_bps"], "lockbox": x["lockbox"]["incremental_bps"], "timing": x["timing_controls"]["status"]} for x in report["scenarios"]], "path": str(path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
