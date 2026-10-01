# -*- coding: utf-8 -*-
"""Untouched chronological lockbox for the 50k stop + loss-window family.

This module is deliberately research-only.  It evaluates a predeclared grid
of hard-stop distances and causal rolling-loss overlays, chooses a variant
using only train/tune observations, and reports the untouched lockbox without
creating candidates, bundles, shadow configurations, or live configurations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory import long_50k_combo_circuit_breaker_validation as harness  # noqa: E402
from analysis.strategy_factory.long_50k_hard_stop_search import _hard_stop_row  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_stop_window_lockbox_730d_20260829.json"
# These are a predeclared neighborhood, not a post-hoc selection from the
# lockbox.  The production research candidate remains frozen separately.
STOP_GRID = (600.0, 800.0, 900.0, 1000.0)
OVERLAY_GRID = (
    (2, 48, 48),
    (2, 48, 72),
    (2, 72, 72),
    (2, 72, 120),
    (3, 48, 72),
)
CURRENT_NAME = "stop1000_global_loss2_window48h_pause72h"


def _split(rows: list[dict[str, Any]], cut1: pd.Timestamp, cut2: pd.Timestamp) -> dict[str, list[dict[str, Any]]]:
    return {
        "train": [row for row in rows if pd.Timestamp(row["signal_time"]) < cut1],
        "tune": [row for row in rows if cut1 <= pd.Timestamp(row["signal_time"]) < cut2],
        "lockbox": [row for row in rows if pd.Timestamp(row["signal_time"]) >= cut2],
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return harness._summary(rows)


def _evaluate(rows: list[dict[str, Any]], stop_bps: float, overlay: WindowSpec, frames: dict[str, pd.DataFrame]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stopped = [
        _hard_stop_row(row, frames[str(row["symbol"])], float(stop_bps), stress=False)
        for row in rows
    ]
    accepted, diagnostics = apply_window(stopped, overlay)
    return accepted, {
        "input_trades": len(stopped),
        "accepted_trades": len(accepted),
        "skipped_trades": diagnostics["skipped_trades"],
        "trigger_count": diagnostics["trigger_count"],
    }


def _evaluate_stress(rows: list[dict[str, Any]], stop_bps: float, overlay: WindowSpec, frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    stopped = [
        _hard_stop_row(row, frames[str(row["symbol"])], float(stop_bps), stress=True)
        for row in rows
    ]
    return apply_window(stopped, overlay)[0]


def run(*, combo_path: Path = harness.COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    base, stress = harness._build_events(combo_path, EXTENSION_MIX)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    frames = harness._load_frames(
        harness.SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    signal_times = [pd.Timestamp(row["signal_time"]) for row in base]
    cut1 = signal_times[int(len(signal_times) * 0.60)]
    cut2 = signal_times[int(len(signal_times) * 0.80)]

    results: list[dict[str, Any]] = []
    for loss_count, window_hours, cooldown_hours in OVERLAY_GRID:
        overlay = WindowSpec(
            f"global_loss{loss_count}_window{window_hours}h_pause{cooldown_hours}h",
            "global",
            loss_count,
            window_hours,
            cooldown_hours,
        )
        for stop_bps in STOP_GRID:
            accepted, diagnostics = _evaluate(base, stop_bps, overlay, frames)
            stress_accepted = _evaluate_stress(stress, stop_bps, overlay, frames)
            parts = _split(accepted, cut1, cut2)
            stress_parts = _split(stress_accepted, cut1, cut2)
            results.append(
                {
                    "name": f"stop{int(stop_bps)}_{overlay.name}",
                    "stop_bps": stop_bps,
                    "overlay": overlay.__dict__,
                    "train": _summary(parts["train"]),
                    "tune": _summary(parts["tune"]),
                    "lockbox": _summary(parts["lockbox"]),
                    "stress_train": _summary(stress_parts["train"]),
                    "stress_tune": _summary(stress_parts["tune"]),
                    "stress_lockbox": _summary(stress_parts["lockbox"]),
                    "diagnostics": diagnostics,
                }
            )

    # Keep the selection expression explicit.  Stress is descriptive here and
    # does not veto the causal train/tune choice; the lockbox is never used in
    # ranking.
    eligible = [
        item
        for item in results
        if item["train"]["net_return_bps"] > 0 and item["tune"]["net_return_bps"] > 0
    ]
    ranked = sorted(
        eligible or results,
        key=lambda item: (
            item["tune"]["net_return_bps"],
            item["train"]["net_return_bps"],
            -item["train"]["loss_bps_abs"],
        ),
        reverse=True,
    )
    selected = ranked[0]
    current = next(item for item in results if item["name"] == CURRENT_NAME)

    report = {
        "schema_version": "long_50k_stop_window_lockbox_v1",
        "report": "LONG_50K_STOP_WINDOW_LOCKBOX",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": EXTENSION_MIX,
        },
        "grid": {
            "stop_bps": list(STOP_GRID),
            "overlays": [
                {"loss_count": c, "window_hours": w, "cooldown_hours": p}
                for c, w, p in OVERLAY_GRID
            ],
        },
        "contract": {
            "train_fraction": 0.60,
            "tune_fraction": 0.20,
            "lockbox_fraction": 0.20,
            "selection_excludes_lockbox": True,
            "selection": "positive train and tune; rank by tune net then train net; lockbox descriptive only",
            "stop_fill": "first low breach; adverse gap fills at bar open",
            "overlay_outcomes": "released only at exit_time",
        },
        "cutoffs": {"train_end_exclusive": cut1.isoformat(), "tune_end_exclusive": cut2.isoformat()},
        "selected_by_train_tune": selected,
        "current_frozen_variant": current,
        "results": results,
        "interpretation": (
            "The chronological lockbox is untouched during selection. Results are research evidence only; "
            "they do not create a candidate, shadow bundle, or live configuration."
        ),
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(harness.COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    selected = report["selected_by_train_tune"]
    current = report["current_frozen_variant"]
    print("selected", selected["name"], "train", selected["train"]["net_return_bps"], "tune", selected["tune"]["net_return_bps"], "lockbox", selected["lockbox"]["net_return_bps"])
    print("selected_stress_lockbox", selected["stress_lockbox"]["net_return_bps"])
    print("current", current["name"], "train", current["train"]["net_return_bps"], "tune", current["tune"]["net_return_bps"], "lockbox", current["lockbox"]["net_return_bps"])
    print("current_stress_lockbox", current["stress_lockbox"]["net_return_bps"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
