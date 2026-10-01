# -*- coding: utf-8 -*-
"""Research-only timing sensitivity probe on the 55k loss-gate combination.

The 55k combination is fixed from the prior screen.  This module only tests
the two timing exclusions already declared in the earlier signal-hour probe
(09:00 and 22:00 UTC), independently and per symbol.  It is not an optimizer
and never writes a strategy or shadow artifact.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply, _replay  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


COMBO_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_time_probe_730d_20260829.json"


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _wf(rows: list[dict[str, Any]], windows: int = 6) -> list[float]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    return [float(_summary(list(chunk))["net_return_bps"]) for chunk in np.array_split(np.asarray(ordered, dtype=object), windows) if len(chunk)]


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(combo_path.read_text(encoding="utf-8"))
    selected = combo["results"][0]
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    for gate in selected.get("gates", []):
        _apply(base_masks, arrays, gate)
    candidates: list[tuple[str, dict[str, int | None]]] = [("none", {s: None for s in SYMBOLS})]
    for hour in (9, 22):
        candidates.append((f"ALL_hour_{hour}", {s: hour for s in SYMBOLS}))
        for symbol in SYMBOLS:
            candidates.append((f"{symbol}_hour_{hour}", {s: hour if s == symbol else None for s in SYMBOLS}))
    rows: list[dict[str, Any]] = []
    original_rows = _replay(frames, {s: base_masks[s].copy() for s in SYMBOLS}, "base")
    original_rows.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in original_rows)
    for name, hours in candidates:
        masks = {s: base_masks[s].copy() for s in SYMBOLS}
        for symbol, hour in hours.items():
            if hour is not None:
                idx = pd.DatetimeIndex(frames[symbol].index)
                masks[symbol] &= (idx.hour.to_numpy() != int(hour))
        replay = _replay(frames, masks, "base")
        replay.sort(key=lambda row: str(row["signal_time"]))
        recent = _period(replay, end, 120)
        holdout = _period(replay, end, 219)
        wf = _wf(recent)
        rows.append({"name": name, "excluded_hours": hours, "full": _summary(replay), "recent_120d": _summary(recent), "holdout_219d": _summary(holdout), "recent_wf": {"window_nets": wf, "positive_windows": int(sum(v > 0 for v in wf)), "windows": len(wf)}})
    rows.sort(key=lambda item: (float(item["full"]["net_return_bps"]), float(item["recent_120d"]["net_return_bps"])), reverse=True)
    report = {"schema_version": "long_50k_combo_time_probe_v1", "report": "LONG_50K_COMBO_TIME_PROBE", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "combo_hash": combo.get("report_hash")}, "contract": {"combination": "fixed top-1 55k loss-gate combo", "signal_time": "closed candle UTC", "timing_hours_tested": [9, 22], "selection": "predeclared sensitivity only"}, "results": rows, "interpretation": "Timing exclusions are sensitivity evidence only; they do not establish a causal mechanism or pass independent controls."}
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "results": rows})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    for item in report["results"]:
        print(item["name"], "n", item["full"]["trade_count"], "full", round(item["full"]["net_return_bps"], 1), "recent", round(item["recent_120d"]["net_return_bps"], 1), "hold", round(item["holdout_219d"]["net_return_bps"], 1), "wf", f"{item['recent_wf']['positive_windows']}/{item['recent_wf']['windows']}")
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
