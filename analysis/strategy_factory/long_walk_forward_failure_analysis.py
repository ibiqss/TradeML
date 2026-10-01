# -*- coding: utf-8 -*-
"""Explain the negative chronological windows in LONG walk-forward tests.

The walk-forward control used by the loss studies is deliberately simple: the
same frozen signal and exit policy are split into six chronological trade
chunks, and at least five chunks must be profitable.  This report makes the
failed chunks inspectable instead of treating ``FAIL`` as a conclusion.  It
compares the fixed H48 guard baseline with the staged protection policy on the
same signal keys, and reports dates, symbols, path classes and closed-candle
features.

Research-only: no candidate, shadow, live or runtime files are changed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_failure_persistence_research import (  # noqa: E402
    BASELINE_HORIZON,
    ENTRY_LATENCY,
    PersistencePolicy,
    _canonical_rows,
    _prepare,
    _profile,
    _replay_one,
)
from analysis.strategy_factory.long_delayed_exit_research import (  # noqa: E402
    _long_score_at,
    _short_score_at,
)
from analysis.strategy_factory.research_experiment import summarize_rows  # noqa: E402


WINDOWS = 6
POLICY = PersistencePolicy("arm18_confirm36_flow_neg_deep100_3bar", 18, 36, 0.0, -100.0, "flow_neg", "flow_neg", 3)
BASELINE_POLICY = PersistencePolicy("baseline_fixed48_guard730", None, None, 0.0, 0.0, "none", "none", 0)


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("symbol", "")), str(row.get("signal_time", "")), str(row.get("entry_time", "")))


def _path_label(h24: float, h48: float) -> str:
    if h24 > 0 and h48 > 0:
        return "fast_win"
    if h24 <= 0 and h48 > 0:
        return "late_win"
    if h24 > 0 and h48 <= 0:
        return "giveback"
    return "failure"


def _chunks(rows: list[dict[str, Any]], count: int = WINDOWS) -> list[list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: (str(row.get("signal_time", "")), str(row.get("symbol", ""))))
    if not ordered:
        return []
    return [
        [ordered[int(i)] for i in chunk]
        for chunk in np.array_split(np.arange(len(ordered)), count)
        if len(chunk)
    ]


def _safe_median(values: Iterable[float]) -> float | None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.median(finite)) if finite else None


def _checkpoint(frame: pd.DataFrame, row: dict[str, Any], bars: int) -> dict[str, Any]:
    entry_idx = int(row["entry_index"])
    current = entry_idx + int(bars) - 1
    if current < 0 or current >= len(frame):
        return {"return_bps": None, "flow_delta": None, "long_score": None, "short_score": None}
    entry = float(row["entry_price"])
    close = float(frame.iloc[current]["close"])
    return {
        "return_bps": float((close - entry) / entry * 10000.0) if entry > 0 else None,
        "flow_delta": float(frame.iloc[current].get("flow_delta")) if pd.notna(frame.iloc[current].get("flow_delta")) else None,
        "long_score": int(_long_score_at(frame, current)),
        "short_score": int(_short_score_at(frame, current)),
    }


def _row_diagnostic(frames: dict[str, pd.DataFrame], row: dict[str, Any], h24: dict[tuple[str, str, str], dict[str, Any]], h48: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, Any]:
    symbol = str(row.get("symbol", ""))
    frame = frames[symbol]
    signal_idx = int(row["signal_index"])
    signal = frame.iloc[signal_idx]
    key = _key(row)
    return {
        "symbol": symbol,
        "signal_time": row.get("signal_time"),
        "entry_time": row.get("entry_time"),
        "baseline_net_return_bps": float(h48.get(key, {}).get("net_return_bps", 0.0)),
        "path": _path_label(float(h24.get(key, {}).get("net_return_bps", 0.0)), float(h48.get(key, {}).get("net_return_bps", 0.0))),
        "exit_reason": row.get("exit_reason"),
        "net_return_bps": float(row.get("net_return_bps", 0.0)),
        "signal_features": {
            name: (float(signal.get(name)) if name in signal and pd.notna(signal.get(name)) else None)
            for name in ("range_position48", "return24", "flow_delta", "large_delta_ratio_50k", "oi_pct_6", "relative_strength_24", "rvol20", "efficiency_96", "atr_rank_240", "shock_ratio", "peer_basket_return_24")
        },
        "checkpoints": {str(bars): _checkpoint(frame, row, bars) for bars in (6, 12, 18, 24, 30, 36, 48)},
    }


def _window_summary(rows: list[dict[str, Any]], baseline_rows: list[dict[str, Any]], start_index: int, h24: dict[tuple[str, str, str], dict[str, Any]], h48: dict[tuple[str, str, str], dict[str, Any]], frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    if not rows:
        return {}
    baseline = {_key(row): row for row in baseline_rows}
    diagnostics = [_row_diagnostic(frames, row, h24, h48) for row in rows]
    values = [float(row.get("net_return_bps", 0.0)) for row in rows]
    by_symbol: dict[str, Any] = {}
    for symbol in sorted({str(row.get("symbol", "")) for row in rows}):
        symbol_rows = [row for row in rows if str(row.get("symbol", "")) == symbol]
        symbol_base = [baseline.get(_key(row), row) for row in symbol_rows]
        by_symbol[symbol] = {
            "candidate": summarize_rows(symbol_rows),
            "baseline_net_return_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in symbol_base)),
            "delta_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in symbol_rows) - sum(float(row.get("net_return_bps", 0.0)) for row in symbol_base)),
        }
    path_counts = {path: sum(item["path"] == path for item in diagnostics) for path in ("fast_win", "late_win", "giveback", "failure")}
    losses = [item for item in diagnostics if item["net_return_bps"] <= 0]
    def checkpoint_medians(items: list[dict[str, Any]], bars: int) -> dict[str, Any]:
        values = [item["checkpoints"][str(bars)] for item in items]
        return {
            "return_bps": _safe_median(item["return_bps"] for item in values if item["return_bps"] is not None),
            "flow_delta": _safe_median(item["flow_delta"] for item in values if item["flow_delta"] is not None),
            "long_score": _safe_median(item["long_score"] for item in values if item["long_score"] is not None),
            "short_score": _safe_median(item["short_score"] for item in values if item["short_score"] is not None),
        }
    staged_cuts = [item for item in diagnostics if item["exit_reason"] == "STAGED_FAILURE_CONFIRM"]
    return {
        "window_index": int(start_index + 1),
        "signal_start": str(rows[0].get("signal_time")),
        "signal_end": str(rows[-1].get("signal_time")),
        "candidate": summarize_rows(rows),
        "baseline_net_return_bps": float(sum(float(baseline.get(_key(row), {}).get("net_return_bps", 0.0)) for row in rows)),
        "delta_bps_vs_baseline": float(sum(values) - sum(float(baseline.get(_key(row), {}).get("net_return_bps", 0.0)) for row in rows)),
        "path_counts": path_counts,
        "staged_cut_count": len(staged_cuts),
        "staged_cut_paths": {path: sum(item["path"] == path for item in staged_cuts) for path in ("fast_win", "late_win", "giveback", "failure")},
        "loss_checkpoint_medians": {str(bars): checkpoint_medians(losses, bars) for bars in (12, 18, 24, 30, 36)},
        "all_checkpoint_medians": {str(bars): checkpoint_medians(diagnostics, bars) for bars in (12, 18, 24, 30, 36)},
        "by_symbol": by_symbol,
        "worst_trades": sorted(diagnostics, key=lambda item: float(item["net_return_bps"]))[:5],
    }


def analyze(scope_days: int) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    h24 = _canonical_rows(frames, eligible, 24)
    h48 = _canonical_rows(frames, eligible, 48)
    baseline_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        base, _ = _replay_one(frame, eligible[symbol], BASELINE_POLICY)
        candidate, _ = _replay_one(frame, eligible[symbol], POLICY)
        baseline_rows.extend(base)
        candidate_rows.extend(candidate)
    baseline_rows.sort(key=lambda row: (str(row.get("signal_time", "")), str(row.get("symbol", ""))))
    candidate_rows.sort(key=lambda row: (str(row.get("signal_time", "")), str(row.get("symbol", ""))))
    baseline_chunks = _chunks(baseline_rows)
    candidate_chunks = _chunks(candidate_rows)
    # Chunks are keyed by their chronological ordinal.  The signal set is
    # unchanged by this protection policy, so counts and date boundaries match.
    windows = [_window_summary(candidate_chunks[i], baseline_chunks[i], i, h24, h48, frames) for i in range(min(len(candidate_chunks), len(baseline_chunks)))]
    negative = [window for window in windows if float(window["candidate"].get("net_return_bps", 0.0)) <= 0.0]
    return {
        "schema_version": "long_walk_forward_failure_analysis_v1",
        "report": "LONG_WALK_FORWARD_FAILURE_ANALYSIS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "regime": regime, "window_count": WINDOWS, "window_definition": "six chronological equal-trade chunks"},
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "baseline_policy": asdict(BASELINE_POLICY),
        "candidate_policy": asdict(POLICY),
        "walk_forward": {
            "gate": "at least 5 of 6 chronological chunks must have positive net return",
            "candidate_positive_windows": sum(float(window["candidate"].get("net_return_bps", 0.0)) > 0 for window in windows),
            "baseline_positive_windows": sum(float(window["baseline_net_return_bps"]) > 0 for window in windows),
            "candidate_status": "PASS" if sum(float(window["candidate"].get("net_return_bps", 0.0)) > 0 for window in windows) >= 5 else "FAIL",
            "baseline_status": "PASS" if sum(float(window["baseline_net_return_bps"]) > 0 for window in windows) >= 5 else "FAIL",
        },
        "negative_windows": negative,
        "windows": windows,
        "interpretation": "Negative windows are a stability diagnosis, not a claim that the total strategy return is negative. Compare date, symbol and checkpoint transitions before changing the entry mechanism.",
        "report_hash": canonical_hash({"scope_days": scope_days, "windows": windows}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_walk_forward_failure_analysis_730d_20260827.json")
    args = parser.parse_args()
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = analyze(max(60, int(args.scope_days)))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope_days": args.scope_days, "save": str(output), "negative_windows": len(report["negative_windows"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
