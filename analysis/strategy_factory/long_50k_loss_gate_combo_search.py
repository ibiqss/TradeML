# -*- coding: utf-8 -*-
"""Explore small unions of pre-screened 50k causal loss gates.

This is an exploratory exact-replay screen only.  It reads the deep screen's
shortlist, combines exclusions (two and three at a time), and never writes a
candidate or shadow artifact.  Full controls are deliberately not run here;
the best few combinations must be validated separately.
"""

from __future__ import annotations

import argparse
import itertools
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
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_separator_deep_search import _replay_candidate  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _feature_arrays, _profile  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, _non_overlapping_signal_indices, replay_events  # noqa: E402


DEEP_DEFAULT = ROOT / "analysis/reports/long_50k_loss_separator_deep_search_730d_20260828.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"


def _cond(arrays: dict[str, np.ndarray], item: dict[str, Any]) -> np.ndarray:
    key = str(item["feature"]).removeprefix("signal_")
    values = arrays[key]
    finite = np.isfinite(values)
    if item["operator"] == "ge":
        return finite & (values >= float(item["threshold"]))
    return finite & (values <= float(item["threshold"]))


def _apply(masks: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], candidate: dict[str, Any]) -> None:
    scope = str(candidate["scope"])
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        parts = [_cond(arrays[symbol], item) for item in candidate["conditions"]]
        excluded = parts[0]
        for part in parts[1:]:
            excluded = excluded & part if candidate["mode"] == "and" else excluded | part
        masks[symbol] &= ~excluded


def _replay(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], scenario: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    profile = _profile(4)
    for symbol in SYMBOLS:
        frame = frames[symbol]
        eligible = _non_overlapping_signal_indices(frame, np.flatnonzero(masks[symbol]).tolist(), horizon_bars=HORIZON_BARS + 4)
        values = replay_events(frame, eligible, side="LONG", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON_BARS), latency_bars=4, scenario=scenario, stress_bps_override=30.0 if scenario == "stress" else None, timeframe="1h")
        for row in values:
            row["symbol"] = symbol
        rows.extend(values)
    rows.sort(key=lambda row: str(row.get("signal_time", "")))
    return rows


def run(*, deep_path: Path = DEEP_DEFAULT, save_path: Path = SAVE_DEFAULT, shortlist: int = 20, max_results: int = 80) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    deep = json.loads(deep_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    arrays = {}
    for symbol in SYMBOLS:
        arrays[symbol] = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        arrays[symbol]["return6"] = close.pct_change(6).to_numpy(dtype=float)
        arrays[symbol]["return12"] = close.pct_change(12).to_numpy(dtype=float)
    base_rows = _replay(frames, base_masks, "base")
    base = _summary(base_rows)
    top = deep.get("results", [])[: max(2, int(shortlist))]
    combos: list[tuple[int, ...]] = []
    for size in (1, 2, 3):
        combos.extend(itertools.combinations(range(len(top)), size))
    results: list[dict[str, Any]] = []
    for combo in combos:
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        for index in combo:
            _apply(masks, arrays, top[index])
        rows = _replay(frames, masks, "base")
        stats = _summary(rows)
        if stats["trade_count"] < 80:
            continue
        results.append({
            "screen_indices": list(combo),
            "gates": [top[index] for index in combo],
            "full": stats,
            "delta_net_bps": float(stats["net_return_bps"] - base["net_return_bps"]),
            "delta_loss_bps": float(stats["loss_bps_abs"] - base["loss_bps_abs"]),
        })
    results.sort(key=lambda item: (float(item["delta_net_bps"]), -float(item["delta_loss_bps"])), reverse=True)
    report = {
        "schema_version": "long_50k_loss_gate_combo_search_v1",
        "report": "LONG_50K_LOSS_GATE_COMBO_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "deep_screen": str(deep_path.relative_to(ROOT)).replace("\\", "/"), "deep_screen_hash": deep.get("report_hash")},
        "contract": {"profile_id": _profile(4).profile_id, "entry_latency_bars": 4, "horizon_bars": HORIZON_BARS},
        "baseline": base,
        "search": {"shortlist": int(shortlist), "combo_sizes": [1, 2, 3], "evaluated_count": len(results), "full_controls": "NOT_RUN"},
        "results": results[: max(1, int(max_results))],
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "baseline": base, "results": report["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep", default=str(DEEP_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--shortlist", type=int, default=20)
    parser.add_argument("--max-results", type=int, default=80)
    args = parser.parse_args()
    report = run(deep_path=Path(args.deep), save_path=Path(args.save), shortlist=max(2, int(args.shortlist)), max_results=max(10, int(args.max_results)))
    print("BASE", report["baseline"])
    for item in report["results"][:25]:
        full = item["full"]
        print([x + 1 for x in item["screen_indices"]], "n=", full["trade_count"], "net=", round(full["net_return_bps"], 2), "loss=", round(full["loss_bps_abs"], 2), "delta=", round(item["delta_net_bps"], 2), "loss_delta=", round(item["delta_loss_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
