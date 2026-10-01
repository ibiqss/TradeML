# -*- coding: utf-8 -*-
"""Decompose the exploratory 50k LONG gate combination.

This is research-only evidence.  It replays each individual gate and every
pair/subset of the selected three gates from the canonical signal mask, so a
full-sample improvement can be separated from a component that survives a
chronological lockbox.  It never writes candidate, approved, active, or
shadow artifacts.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply, _replay  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS, _feature_arrays  # noqa: E402


COMBO_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
CSV_DEFAULT = ROOT / "analysis/reports/long_50k_trade_autopsy_730d_20260828.csv"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_decomposition_730d_20260828.json"


def _arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for symbol in SYMBOLS:
        values = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        values["return6"] = close.pct_change(6).to_numpy(dtype=float)
        values["return12"] = close.pct_change(12).to_numpy(dtype=float)
        out[symbol] = values
    return out


def _subset(rows: list[dict[str, Any]], cutoff: pd.Timestamp, newer: bool) -> list[dict[str, Any]]:
    return [row for row in rows if ((pd.Timestamp(row["signal_time"]) > cutoff) == newer)]


def _keys(rows: list[dict[str, Any]]) -> set[tuple[str, int]]:
    return {(str(row.get("symbol")), int(row.get("signal_index"))) for row in rows}


def _gate_label(gate: dict[str, Any]) -> str:
    parts = []
    for condition in gate.get("conditions", []):
        parts.append("{} {} {:.8g}".format(condition.get("feature"), condition.get("operator"), float(condition.get("threshold"))))
    return "{}:{}".format(gate.get("scope"), " AND ".join(parts))


def run(*, combo_path: Path = COMBO_DEFAULT, csv_path: Path = CSV_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo_report = json.loads(combo_path.read_text(encoding="utf-8"))
    if not combo_report.get("results"):
        raise ValueError("combo report has no results")
    selected = combo_report["results"][0]
    gates = selected.get("gates", [])
    if len(gates) != 3:
        raise ValueError(f"expected three gates in rank-1 combo, got {len(gates)}")

    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    base_rows = _replay(frames, base_masks, "base")
    data = pd.read_csv(csv_path, parse_dates=["signal_time"]).sort_values("signal_time").reset_index(drop=True)
    split_index = int(len(data) * 0.70) - 1
    cutoff = pd.Timestamp(data.loc[split_index, "signal_time"])
    base_summary = {
        "full": _summary(base_rows),
        "development": _summary(_subset(base_rows, cutoff, newer=False)),
        "lockbox": _summary(_subset(base_rows, cutoff, newer=True)),
        "stress": _summary(_replay(frames, base_masks, "stress")),
    }
    results: list[dict[str, Any]] = []
    for size in (1, 2, 3):
        for indices in itertools.combinations(range(len(gates)), size):
            masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
            for index in indices:
                _apply(masks, arrays, gates[index])
            rows = _replay(frames, masks, "base")
            stress_rows = _replay(frames, masks, "stress")
            full = _summary(rows)
            development = _summary(_subset(rows, cutoff, newer=False))
            lockbox = _summary(_subset(rows, cutoff, newer=True))
            removed = _keys(base_rows) - _keys(rows)
            removed_rows = [row for row in base_rows if (str(row.get("symbol")), int(row.get("signal_index"))) in removed]
            removed_stats = _summary(removed_rows)
            results.append({
                "gate_indices": list(indices),
                "gate_labels": [_gate_label(gates[i]) for i in indices],
                "removed_from_baseline": removed_stats,
                "exact": {"full": full, "development": development, "lockbox": lockbox, "stress": _summary(stress_rows)},
                "delta_vs_baseline": {
                    "full_net_bps": float(full["net_return_bps"] - base_summary["full"]["net_return_bps"]),
                    "full_loss_bps": float(full["loss_bps_abs"] - base_summary["full"]["loss_bps_abs"]),
                    "development_net_bps": float(development["net_return_bps"] - base_summary["development"]["net_return_bps"]),
                    "lockbox_net_bps": float(lockbox["net_return_bps"] - base_summary["lockbox"]["net_return_bps"]),
                    "lockbox_loss_bps": float(lockbox["loss_bps_abs"] - base_summary["lockbox"]["loss_bps_abs"]),
                },
            })
    results.sort(key=lambda item: (len(item["gate_indices"]), item["gate_indices"]))
    report = {
        "schema_version": "long_50k_combo_decomposition_v1",
        "report": "LONG_50K_COMBO_DECOMPOSITION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "combo_report_hash": combo_report.get("report_hash"),
            "trade_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        },
        "split": {"method": "trade chronology", "development_fraction": 0.70, "cutoff": cutoff.isoformat(), "development_count": split_index + 1, "lockbox_count": len(data) - split_index - 1},
        "selected_combo": selected,
        "baseline": base_summary,
        "results": results,
        "interpretation": "Full-sample deltas are exploratory. A component is not considered persistent unless its untouched lockbox and controls are separately validated.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "split": report["split"], "selected_combo": selected, "baseline": base_summary, "results": results})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--csv", default=str(CSV_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), csv_path=Path(args.csv), save_path=Path(args.save))
    print("BASE FULL", report["baseline"]["full"])
    for item in report["results"]:
        print(item["gate_indices"], "full=", round(item["exact"]["full"]["net_return_bps"], 2), "loss=", round(item["exact"]["full"]["loss_bps_abs"], 2), "dev=", round(item["exact"]["development"]["net_return_bps"], 2), "lock=", round(item["exact"]["lockbox"]["net_return_bps"], 2), "lock_delta=", round(item["delta_vs_baseline"]["lockbox_net_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
