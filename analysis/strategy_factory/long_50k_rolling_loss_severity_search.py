# -*- coding: utf-8 -*-
"""Predeclared severity thresholds for the rolling loss-window overlay."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _period,
    _summary,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_rolling_loss_severity_search_730d_20260829.json"
SEVERITIES = (None, -100.0, -200.0, -300.0, -400.0, -500.0, -700.0, -900.0, -1100.0, -1300.0)


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict:
    base, stress = _build_events(combo_path, EXTENSION_MIX)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    baseline = {"full": _summary(base), "recent_120d": _summary(_period(base, end, 120)), "stress": _summary(stress)}
    results = []
    for severity in SEVERITIES:
        label = "none" if severity is None else str(int(abs(severity)))
        spec = WindowSpec(f"global_loss2_window48h_pause48h_sum{label}", "global", 2, 48, 48, severity)
        accepted, diagnostics = apply_window(base, spec)
        stress_accepted, stress_diagnostics = apply_window(stress, spec)
        full = _summary(accepted)
        recent = _summary(_period(accepted, end, 120))
        stress_summary = _summary(stress_accepted)
        # Use the shared six-chunk walk-forward convention without selecting
        # thresholds from these values.
        arrays = np.array_split(accepted, 6)
        wf_nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in arrays if len(chunk)]
        results.append({
            "name": spec.name,
            "spec": diagnostics["spec"],
            "full": full,
            "recent_120d": recent,
            "stress": stress_summary,
            "walk_forward_recent_120d": {"window_nets": wf_nets, "positive_windows": int(sum(value > 0 for value in wf_nets)), "windows": len(wf_nets), "status": "PASS" if sum(value > 0 for value in wf_nets) >= 5 else "FAIL"},
            "diagnostics": {"skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"], "stress_skipped_trades": stress_diagnostics["skipped_trades"]},
            "deltas_vs_no_overlay": {"full_net_bps": float(full["net_return_bps"] - baseline["full"]["net_return_bps"]), "full_loss_bps": float(full["loss_bps_abs"] - baseline["full"]["loss_bps_abs"]), "recent_net_bps": float(recent["net_return_bps"] - baseline["recent_120d"]["net_return_bps"]), "stress_net_bps": float(stress_summary["net_return_bps"] - baseline["stress"]["net_return_bps"])},
        })
    results.sort(key=lambda item: (item["walk_forward_recent_120d"]["positive_windows"], item["recent_120d"]["net_return_bps"], item["full"]["net_return_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_rolling_loss_severity_search_v1",
        "report": "LONG_50K_ROLLING_LOSS_SEVERITY_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "contract": {"scope": "global", "loss_count": 2, "window_hours": 48, "cooldown_hours": 48, "severity_thresholds_bps": SEVERITIES, "outcome_availability": "exit_time", "selection": "predeclared descriptive grid; requires full validator"},
        "baseline_unfiltered_fixed_mix": baseline,
        "results": results,
        "interpretation": "Severity condition is evaluated only after closed losses. No result promotes a strategy.",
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
    result = run(combo_path=Path(args.combo), save_path=Path(args.save))
    for item in result["results"]:
        print(item["name"], round(item["full"]["net_return_bps"], 2), round(item["full"]["loss_bps_abs"], 2), round(item["recent_120d"]["net_return_bps"], 2), item["walk_forward_recent_120d"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
