# -*- coding: utf-8 -*-
"""Print causal recent-window diagnostics for 50k LONG compositions.

The output is an audit aid only.  It does not select or promote a strategy.
All rows are rebuilt through the same closed-candle replay helpers used by the
research reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import (  # noqa: E402
    BTC_SHOCK_EXTENSION,
    DEV_ENTRY_GATE,
    SOL_EXTENSION,
    _arrays,
    _multiscope_rows,
)
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _path_context, _summary  # noqa: E402


GATE_REPORT_DEFAULT = ROOT / "analysis/reports/long_50k_gate_extension_composition_search_730d_20260829.json"


def _windows(rows: list[dict[str, Any]], count: int = 6) -> list[list[dict[str, Any]]]:
    end = max(pd.Timestamp(row["signal_time"]) for row in rows)
    recent = [row for row in rows if end - pd.Timedelta(days=120) <= pd.Timestamp(row["signal_time"]) <= end]
    ordered = sorted(recent, key=lambda row: str(row["signal_time"]))
    return [list(chunk) for chunk in np.array_split(np.asarray(ordered, dtype=object), count) if len(chunk)]


def _gate_masks(frames: dict[str, pd.DataFrame], base_masks: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], gates: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
    for gate in gates:
        _apply(masks, arrays, gate)
    return masks


def _run(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[tuple[str, int], dict[str, float | None]]]:
    base, alternatives, contexts = _make_events(frames, masks)
    rows = _multiscope_rows(base, alternatives, contexts, {"SOL": SOL_EXTENSION, "BTC": BTC_SHOCK_EXTENSION})
    return rows, contexts


def _describe(name: str, rows: list[dict[str, Any]], contexts: dict[tuple[str, int], dict[str, float | None]]) -> None:
    print(f"\n=== {name} ===")
    print("full", _summary(rows))
    for index, chunk in enumerate(_windows(rows), start=1):
        if not chunk:
            continue
        print(f"window {index}: {chunk[0]['signal_time']} -> {chunk[-1]['signal_time']}", _summary(chunk))
        for row in sorted(chunk, key=lambda value: float(value.get("net_return_bps", 0.0))):
            if float(row.get("net_return_bps", 0.0)) >= 0:
                continue
            context = contexts.get((str(row["symbol"]), int(row["signal_index"])), {})
            print(
                "  LOSS",
                row["symbol"], row["signal_time"],
                "net=", round(float(row.get("net_return_bps", 0.0)), 2),
                "mfe=", round(float(row.get("mfe_bps", 0.0)), 2),
                "mae=", round(float(row.get("mae_bps", 0.0)), 2),
                "ctx=", {key: (round(float(value), 4) if value is not None else None) for key, value in context.items() if key in {"oi6", "oi24", "shock", "slope", "flow", "loc", "mfe_bps", "mae_bps", "bars_since_high", "close_ret_bps"}},
            )


def run(gate_report_path: Path = GATE_REPORT_DEFAULT) -> None:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    gate_report = json.loads(gate_report_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    arrays = _arrays(frames)
    dev_masks = _gate_masks(frames, base_masks, arrays, [DEV_ENTRY_GATE])
    rows, contexts = _run(frames, dev_masks)
    _describe("dev_oi_location + SOL/BTC shock continuation", rows, contexts)
    # Compare the best chronological gate+extension composition, if present.
    for item in sorted(gate_report.get("results", []), key=lambda value: float(value.get("splits", {}).get("lockbox", {}).get("delta_net_bps", -1e18)), reverse=True)[:3]:
        gates = item.get("entry_gates") or []
        if not gates:
            continue
        masks = _gate_masks(frames, base_masks, arrays, gates)
        candidate_rows, candidate_contexts = _run(frames, masks)
        _describe(f"composition rank {item.get('rank')}", candidate_rows, candidate_contexts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-report", default=str(GATE_REPORT_DEFAULT))
    args = parser.parse_args()
    run(Path(args.gate_report))


if __name__ == "__main__":
    main()
