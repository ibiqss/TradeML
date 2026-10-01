# -*- coding: utf-8 -*-
"""Research-only severity-aware loss-cluster breaker screen.

The alpha mix is frozen to the expanded SOL/BTC continuation policy with ETH
left canonical.  Only a causal risk overlay changes: after two realized losses
the pause is armed only when their cumulative loss is at or below a fixed bps
severity threshold.  No threshold is learned from a future result in this
module; the grid is a predeclared robustness probe.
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
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    BEST_MIX,
    COMBO_DEFAULT,
    BreakerSpec,
    _build_events,
    _period,
    _stats,
    apply_breaker,
)
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _summary  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_severity_breaker_search_730d_20260829.json"
COOLDOWNS = (24, 36, 48, 60, 72)
SEVERITIES = (-100.0, -200.0, -300.0, -400.0, -500.0, -700.0, -900.0)


def _wf(rows: list[dict[str, Any]], windows: int = 6) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    if not ordered:
        return {"window_nets": [], "positive_windows": 0, "windows": 0, "status": "INSUFFICIENT"}
    chunks = np.array_split(np.asarray(ordered, dtype=object), windows)
    nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {"window_nets": nets, "positive_windows": int(sum(value > 0 for value in nets)), "windows": len(nets), "status": "PASS" if sum(value > 0 for value in nets) >= 5 else "FAIL"}


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT, extension_mix: str = BEST_MIX) -> dict[str, Any]:
    base, stress = _build_events(combo_path, extension_mix)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    baseline = _stats(base, end)
    baseline_stress = _summary(stress)
    results: list[dict[str, Any]] = []
    for cooldown in COOLDOWNS:
        for severity in SEVERITIES:
            spec = BreakerSpec(
                name=f"global_loss2_pause{cooldown}h_sum{int(abs(severity))}",
                scope="global",
                loss_streak=2,
                cooldown_hours=int(cooldown),
                loss_sum_threshold_bps=float(severity),
            )
            accepted, diagnostics = apply_breaker(base, spec)
            stress_accepted, stress_diagnostics = apply_breaker(stress, spec)
            stats = _stats(accepted, end)
            stats["stress"] = _summary(stress_accepted)
            stats["walk_forward_recent_120d"] = _wf(_period(accepted, end, 120))
            results.append(
                {
                    "name": spec.name,
                    "spec": diagnostics["spec"],
                    "stats": stats,
                    "diagnostics": {"skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"]},
                    "stress_diagnostics": {"skipped_trades": stress_diagnostics["skipped_trades"], "trigger_count": stress_diagnostics["trigger_count"]},
                    "deltas_vs_baseline": {
                        "full_net_bps": float(stats["full"]["net_return_bps"] - baseline["full"]["net_return_bps"]),
                        "full_loss_bps": float(stats["full"]["loss_bps_abs"] - baseline["full"]["loss_bps_abs"]),
                        "recent_net_bps": float(stats["recent_120d"]["net_return_bps"] - baseline["recent_120d"]["net_return_bps"]),
                        "stress_net_bps": float(stats["stress"]["net_return_bps"] - baseline_stress["net_return_bps"]),
                    },
                }
            )
    results.sort(key=lambda item: (int(item["stats"]["walk_forward_recent_120d"]["positive_windows"]), float(item["stats"]["recent_120d"]["net_return_bps"]), float(item["stats"]["full"]["net_return_bps"])), reverse=True)
    report = {
        "schema_version": "long_50k_combo_severity_breaker_search_v1",
        "report": "LONG_50K_COMBO_SEVERITY_BREAKER_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": extension_mix},
        "contract": {"alpha_frozen": True, "outcome_availability": "exit_time", "loss_streak": 2, "cooldown_hours": list(COOLDOWNS), "severity_thresholds_bps": list(SEVERITIES), "selection": "predeclared grid; no promotion"},
        "baseline": baseline,
        "baseline_stress": baseline_stress,
        "results": results,
        "interpretation": "Severity threshold is a causal risk-control probe. The rank is descriptive and requires the same full control validator before any observation decision.",
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--extension-mix", default=BEST_MIX)
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save), extension_mix=str(args.extension_mix))
    for item in report["results"][:25]:
        stats = item["stats"]
        print(item["name"], "full", round(stats["full"]["net_return_bps"], 2), "loss", round(stats["full"]["loss_bps_abs"], 2), "recent", round(stats["recent_120d"]["net_return_bps"], 2), "stress", round(stats["stress"]["net_return_bps"], 2), "wf", f"{stats['walk_forward_recent_120d']['positive_windows']}/6", "skipped", item["diagnostics"]["skipped_trades"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
