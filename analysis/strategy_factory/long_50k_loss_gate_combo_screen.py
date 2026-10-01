# -*- coding: utf-8 -*-
"""Exact replay screen for combinations of the strongest 50k loss gates.

This is intentionally a small, predeclared combination test.  It asks whether
individually useful signal-time pockets remain useful together; it does not
search thresholds or write any executable strategy artifact.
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
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _feature_arrays, _profile  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, _non_overlapping_signal_indices, replay_events  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_screen_730d_20260828.json"


def _feature(arrays: dict[str, np.ndarray], name: str) -> np.ndarray:
    key = name.removeprefix("signal_")
    values = arrays[key]
    return np.isfinite(values) & values


def _cond(arrays: dict[str, np.ndarray], name: str, op: str, threshold: float) -> np.ndarray:
    key = name.removeprefix("signal_")
    values = arrays[key]
    finite = np.isfinite(values)
    return finite & ((values >= threshold) if op == "ge" else (values <= threshold))


def _replay(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], *, scenario: str) -> list[dict[str, Any]]:
    profile = _profile(4)
    exit_spec = ExitSpec("fixed_48", HORIZON_BARS)
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = frames[symbol]
        eligible = _non_overlapping_signal_indices(frame, np.flatnonzero(masks[symbol]).tolist(), horizon_bars=HORIZON_BARS + 4)
        values = replay_events(frame, eligible, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=4, scenario=scenario, stress_bps_override=30.0 if scenario == "stress" else None, timeframe="1h")
        for row in values:
            row["symbol"] = symbol
        rows.extend(values)
    rows.sort(key=lambda row: str(row.get("signal_time", "")))
    return rows


def _specs() -> list[dict[str, Any]]:
    crowded = {"name": "oi24_loc", "scope": "ALL", "description": "oi24>=0.0157393517 AND loc>=0.6739822101"}
    relative = {"name": "relative_m015", "scope": "ALL", "description": "relative<=-0.015"}
    eth_momentum = {"name": "eth_ret24_slope", "scope": "ETH", "description": "ETH ret24<=0.0261706127 AND slope>=0.0063016267"}
    eth_flow_upper = {"name": "eth_funding_upper", "scope": "ETH", "description": "ETH funding_z<=1.1556804858 AND upper<=0.3010120633"}
    all_range_flow = {"name": "range_flow", "scope": "ALL", "description": "range>=0.9962721893 AND flow_z>=1.2249967139"}
    # Each item is a collection of exclusions.  The screen includes useful
    # single gates and pairwise unions; all are applied to fresh masks.
    return [
        {"name": "oi24_loc", "gates": [crowded]},
        {"name": "relative_m015", "gates": [relative]},
        {"name": "eth_ret24_slope", "gates": [eth_momentum]},
        {"name": "eth_funding_upper", "gates": [eth_flow_upper]},
        {"name": "range_flow", "gates": [all_range_flow]},
        {"name": "oi24_loc_plus_eth_ret24_slope", "gates": [crowded, eth_momentum]},
        {"name": "oi24_loc_plus_relative_m015", "gates": [crowded, relative]},
        {"name": "oi24_loc_plus_eth_funding_upper", "gates": [crowded, eth_flow_upper]},
        {"name": "eth_ret24_slope_plus_relative_m015", "gates": [eth_momentum, relative]},
        {"name": "oi24_loc_plus_eth_ret24_slope_plus_relative_m015", "gates": [crowded, eth_momentum, relative]},
        {"name": "oi24_loc_plus_range_flow", "gates": [crowded, all_range_flow]},
    ]


def _apply_gate(masks: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], gate: dict[str, Any]) -> None:
    scope = gate["scope"]
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        if gate["name"] == "oi24_loc":
            exclude = _cond(arrays[symbol], "signal_oi24", "ge", 0.01573935165636603) & _cond(arrays[symbol], "signal_loc", "ge", 0.6739822100581487)
        elif gate["name"] == "relative_m015":
            exclude = _cond(arrays[symbol], "signal_relative", "le", -0.015)
        elif gate["name"] == "eth_ret24_slope":
            exclude = _cond(arrays[symbol], "signal_ret24", "le", 0.026170612680254494) & _cond(arrays[symbol], "signal_slope", "ge", 0.00630162665603735)
        elif gate["name"] == "eth_funding_upper":
            exclude = _cond(arrays[symbol], "signal_funding_z", "le", 1.1556804857960055) & _cond(arrays[symbol], "signal_upper", "le", 0.30101206328054797)
        elif gate["name"] == "range_flow":
            exclude = _cond(arrays[symbol], "signal_range", "ge", 0.9962721893491129) & _cond(arrays[symbol], "signal_flow_z", "ge", 1.2249967139409836)
        else:
            raise ValueError(gate["name"])
        masks[symbol] &= ~exclude


def run(*, save: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    arrays = {symbol: dict(_feature_arrays(frames[symbol])) for symbol in SYMBOLS}
    base = _replay(frames, base_masks, scenario="base")
    base_stats = _summary(base)
    results: list[dict[str, Any]] = []
    for spec in _specs():
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        for gate in spec["gates"]:
            _apply_gate(masks, arrays, gate)
        rows = _replay(frames, masks, scenario="base")
        stress = _replay(frames, masks, scenario="stress")
        stats = _summary(rows)
        stress_stats = _summary(stress)
        results.append({
            "name": spec["name"],
            "gates": spec["gates"],
            "full": stats,
            "stress": stress_stats,
            "delta_net_bps": float(stats["net_return_bps"] - base_stats["net_return_bps"]),
            "delta_loss_bps": float(stats["loss_bps_abs"] - base_stats["loss_bps_abs"]),
            "research_only": True,
        })
    results.sort(key=lambda item: float(item["delta_net_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_loss_gate_combo_screen_v1",
        "report": "LONG_50K_LOSS_GATE_COMBO_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"path": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "contract": {"profile_id": _profile(4).profile_id, "entry_latency_bars": 4, "horizon_bars": HORIZON_BARS, "stress_bps": 30.0},
        "baseline": base_stats,
        "results": results,
        "interpretation": "Predeclared combinations only; no result is a validation or shadow approval.",
    }
    report["report_hash"] = canonical_hash({"baseline": base_stats, "results": results, "source": report["source"]})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(save=Path(args.save))
    print("BASE", report["baseline"])
    for item in report["results"]:
        f = item["full"]
        print(item["name"], "n=", f["trade_count"], "net=", round(f["net_return_bps"], 2), "loss=", round(f["loss_bps_abs"], 2), "delta=", round(item["delta_net_bps"], 2), "loss_delta=", round(item["delta_loss_bps"], 2), "stress=", round(item["stress"]["net_return_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
