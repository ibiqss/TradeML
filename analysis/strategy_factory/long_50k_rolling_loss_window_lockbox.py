# -*- coding: utf-8 -*-
"""Train/tune-only selection and chronological lockbox for rolling loss windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _summary,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_rolling_loss_window_lockbox_730d_20260829.json"
WINDOWS = (24, 48, 72, 120, 168, 240)
COOLDOWNS = (6, 12, 24, 36, 48, 72)
LOSS_COUNTS = (2, 3)
CURRENT_SPEC = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)


def _split(rows: list[dict], cut1: pd.Timestamp, cut2: pd.Timestamp) -> dict[str, list[dict]]:
    return {
        "train": [row for row in rows if pd.Timestamp(row["signal_time"]) < cut1],
        "tune": [row for row in rows if cut1 <= pd.Timestamp(row["signal_time"]) < cut2],
        "lockbox": [row for row in rows if pd.Timestamp(row["signal_time"]) >= cut2],
    }


def _row_summary(rows: list[dict]) -> dict:
    return _summary(rows)


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict:
    base, stress = _build_events(combo_path, EXTENSION_MIX)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    signal_times = [pd.Timestamp(row["signal_time"]) for row in base]
    cut1 = signal_times[int(len(signal_times) * 0.60)]
    cut2 = signal_times[int(len(signal_times) * 0.80)]
    results = []
    for scope in ("global", "symbol"):
        for loss_count in LOSS_COUNTS:
            for window_hours in WINDOWS:
                for cooldown_hours in COOLDOWNS:
                    spec = WindowSpec(
                        f"{scope}_loss{loss_count}_window{window_hours}h_pause{cooldown_hours}h",
                        scope,
                        loss_count,
                        window_hours,
                        cooldown_hours,
                    )
                    accepted, diagnostics = apply_window(base, spec)
                    parts = _split(accepted, cut1, cut2)
                    train = _row_summary(parts["train"])
                    tune = _row_summary(parts["tune"])
                    lockbox = _row_summary(parts["lockbox"])
                    train_tune_net = float(train["net_return_bps"] + tune["net_return_bps"])
                    results.append(
                        {
                            "name": spec.name,
                            "spec": diagnostics["spec"],
                            "train": train,
                            "tune": tune,
                            "lockbox": lockbox,
                            "train_tune_net_bps": train_tune_net,
                            "diagnostics": {"skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"]},
                        }
                    )
    eligible = [item for item in results if item["train"]["net_return_bps"] > 0 and item["tune"]["net_return_bps"] > 0]
    ranked = sorted(eligible or results, key=lambda item: (item["tune"]["net_return_bps"], item["train_tune_net_bps"], -item["train"]["loss_bps_abs"]), reverse=True)
    selected = ranked[0]
    current = next(item for item in results if item["name"] == CURRENT_SPEC.name)
    raw_parts = _split(base, cut1, cut2)
    selected_parts = _split([row for row in apply_window(base, CURRENT_SPEC)[0]], cut1, cut2)
    report = {
        "schema_version": "long_50k_rolling_loss_window_lockbox_v1",
        "report": "LONG_50K_ROLLING_LOSS_WINDOW_LOCKBOX",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "contract": {"selection": "predeclared rolling grid; select highest positive tune net with positive train", "train_fraction": 0.60, "tune_fraction": 0.20, "lockbox_fraction": 0.20, "selection_excludes_lockbox": True, "outcome_availability": "exit_time"},
        "cutoffs": {"train_end_exclusive": cut1.isoformat(), "tune_end_exclusive": cut2.isoformat()},
        "selected_by_train_tune": selected,
        "current_48_48": current,
        "unfiltered_lockbox": _row_summary(raw_parts["lockbox"]),
        "current_48_48_lockbox": _row_summary(selected_parts["lockbox"]),
        "all_results": results,
        "interpretation": "The lockbox is read only after train/tune selection. This is descriptive research evidence, not promotion or a live signal.",
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    selected = report["selected_by_train_tune"]
    print("selected", selected["name"], "train", selected["train"]["net_return_bps"], "tune", selected["tune"]["net_return_bps"], "lockbox", selected["lockbox"]["net_return_bps"])
    print("current_48_48", report["current_48_48"]["name"], "train", report["current_48_48"]["train"]["net_return_bps"], "tune", report["current_48_48"]["tune"]["net_return_bps"], "lockbox", report["current_48_48"]["lockbox"]["net_return_bps"])
    print("unfiltered_lockbox", report["unfiltered_lockbox"]["net_return_bps"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
