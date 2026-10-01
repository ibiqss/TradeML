# -*- coding: utf-8 -*-
"""Compose causal entry gates with the SOL conditional horizon extension.

The entry gates and the 48th-bar extension are replayed from canonical masks
and compared on common chronological windows.  This is exploratory evidence
only; no strategy, shadow, or live artifact is written.
"""

from __future__ import annotations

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
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _dynamic_rows, _make_events, _replay_many, _summary, _stress_alternatives  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _feature_arrays  # noqa: E402
from analysis.strategy_factory.research_experiment import _non_overlapping_signal_indices  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_entry_extension_composition_730d_20260828.json"
COMBO_REPORT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"


def _arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    output: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        values = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        values["return6"] = close.pct_change(6).to_numpy(dtype=float)
        values["return12"] = close.pct_change(12).to_numpy(dtype=float)
        output[symbol] = values
    return output


def _time_summary(rows: list[dict[str, Any]], start: pd.Timestamp | None, end: pd.Timestamp | None) -> dict[str, Any]:
    selected = []
    for row in rows:
        ts = pd.Timestamp(row["signal_time"])
        if (start is None or ts >= start) and (end is None or ts < end):
            selected.append(row)
    return _summary(selected)


def _common_splits(rows: list[dict[str, Any]]) -> dict[str, tuple[pd.Timestamp | None, pd.Timestamp | None]]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    n = len(ordered)
    a, b = int(n * 0.60), int(n * 0.80)
    return {
        "train": (None, pd.Timestamp(ordered[a]["signal_time"]) if a < n else None),
        "tune": (pd.Timestamp(ordered[a]["signal_time"]) if a < n else None, pd.Timestamp(ordered[b]["signal_time"]) if b < n else None),
        "lockbox": (pd.Timestamp(ordered[b]["signal_time"]) if b < n else None, None),
    }


def _apply_entry_gate(masks: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], gate: dict[str, Any]) -> None:
    _apply(masks, arrays, gate)


def _gate_label(gate: dict[str, Any]) -> str:
    parts = ["{} {} {:.8g}".format(c["feature"], c["operator"], float(c["threshold"])) for c in gate.get("conditions", [])]
    return "{}:{}".format(gate.get("scope"), " AND ".join(parts))


def run(*, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_REPORT.read_text(encoding="utf-8"))["results"][0]["gates"]
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    original_rows, _, _ = _make_events(frames, base_masks)
    splits = _common_splits(original_rows)
    entry_gates: list[tuple[str, list[dict[str, Any]]]] = [
        ("baseline", []),
        (
            "dev_oi_location",
            [{"scope": "ALL", "mode": "and", "conditions": [
                {"feature": "signal_oi24", "operator": "ge", "threshold": 0.015206055703053495},
                {"feature": "signal_loc", "operator": "ge", "threshold": 0.6612886007229974},
            ]}],
        ),
        ("full_sample_combo", combo),
    ]
    extension_variants = [
        {"name": "sol_oi_shock_h96", "horizon": 96, "conditions": [{"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": 0.0010801461861917883}, {"scope": "SOL", "feature": "shock", "operator": "ge", "threshold": 0.7290683712425301}]},
        {"name": "sol_oi_only_h96", "horizon": 96, "conditions": [{"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": 0.0010801461861917883}]},
        {"name": "sol_oi_shock_h72", "horizon": 72, "conditions": [{"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": 0.0010801461861917883}, {"scope": "SOL", "feature": "shock", "operator": "ge", "threshold": 0.7290683712425301}]},
    ]
    results: list[dict[str, Any]] = []
    base_original = {name: _time_summary(original_rows, *bounds) for name, bounds in splits.items()}
    for entry_name, gates in entry_gates:
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        for gate in gates:
            _apply_entry_gate(masks, arrays, gate)
        filtered_rows, alternatives, contexts = _make_events(frames, masks)
        stress_alternatives = _stress_alternatives(frames, filtered_rows)
        stress_base_rows = []
        for row in filtered_rows:
            item = stress_alternatives.get((str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS))
            if item is not None:
                stress_base_rows.append(item)
        stress_base_rows.sort(key=lambda row: str(row["signal_time"]))
        for extension in extension_variants:
            extended = _dynamic_rows(filtered_rows, alternatives, contexts, int(extension["horizon"]), extension["conditions"])
            stress_extended = _dynamic_rows(stress_base_rows, stress_alternatives, contexts, int(extension["horizon"]), extension["conditions"])
            filtered_stats = {name: _time_summary(filtered_rows, *bounds) for name, bounds in splits.items()}
            extended_stats = {name: _time_summary(extended, *bounds) for name, bounds in splits.items()}
            results.append({
                "entry_policy": entry_name,
                "entry_gates": gates,
                "extension": extension,
                "entry_only": filtered_stats,
                "composed": extended_stats,
                "composed_full": _summary(extended),
                "composed_stress": _summary(stress_extended),
                "delta_vs_entry": {name: {"net_bps": float(extended_stats[name]["net_return_bps"] - filtered_stats[name]["net_return_bps"]), "loss_bps": float(extended_stats[name]["loss_bps_abs"] - filtered_stats[name]["loss_bps_abs"])} for name in splits},
                "delta_vs_original": {name: {"net_bps": float(extended_stats[name]["net_return_bps"] - base_original[name]["net_return_bps"]), "loss_bps": float(extended_stats[name]["loss_bps_abs"] - base_original[name]["loss_bps_abs"])} for name in splits},
                "trade_count": len(extended),
            })
    report = {
        "schema_version": "long_50k_entry_extension_composition_v1",
        "report": "LONG_50K_ENTRY_EXTENSION_COMPOSITION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(COMBO_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "contract": {"base_horizon_bars": 48, "entry_latency_bars": 4, "extension_horizons": [72, 96], "decision_checkpoint": "bar48_closed", "overlap": "per_symbol"},
        "baseline_original": base_original,
        "results": results,
        "interpretation": "Composition is exploratory. Full-sample entry gates and train-selected extension thresholds must pass an untouched validation/control suite before any observation use.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "baseline_original": base_original, "results": results})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run()
    for item in report["results"]:
        full = item["composed_full"]
        stress = item["composed_stress"]
        print(item["entry_policy"], item["extension"]["name"], "n=", full["trade_count"], "net=", round(full["net_return_bps"], 2), "loss=", round(full["loss_bps_abs"], 2), "stress=", round(stress["net_return_bps"], 2), "lock_delta=", round(item["delta_vs_original"]["lockbox"]["net_bps"], 2), "lock_loss_delta=", round(item["delta_vs_original"]["lockbox"]["loss_bps"], 2))
    print(f"Saved: {SAVE_DEFAULT}")


if __name__ == "__main__":
    main()
