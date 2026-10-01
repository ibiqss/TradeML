# -*- coding: utf-8 -*-
"""Research-only rolling loss-window overlay search for the frozen 50k mix.

Unlike a loss *streak* breaker, this probe counts closed losses inside a
causal time window.  It never reads an outcome before its exit timestamp and
does not create a candidate, shadow bundle, or live configuration.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _period,
    _stats,
)
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import _summary  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_rolling_loss_window_search_730d_20260829.json"
EXTENSION_MIX = "SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96"


@dataclass(frozen=True)
class WindowSpec:
    name: str
    scope: str
    loss_count: int
    window_hours: int
    cooldown_hours: int
    loss_sum_threshold_bps: float | None = None


def _key(row: dict[str, Any], scope: str) -> str:
    return "GLOBAL" if scope == "global" else str(row["symbol"])


def _ts(row: dict[str, Any], key: str) -> pd.Timestamp:
    value = pd.Timestamp(row[key])
    if value.tzinfo is None:
        return value.tz_localize("UTC")
    return value.tz_convert("UTC")


def apply_window(rows: Iterable[dict[str, Any]], spec: WindowSpec) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply a closed-outcome rolling loss count without look-ahead."""
    ordered = sorted(rows, key=lambda row: (_ts(row, "signal_time"), str(row.get("symbol", "")), int(row.get("signal_index", 0))))
    open_positions: list[tuple[pd.Timestamp, int, str, float]] = []
    losses: dict[str, list[tuple[pd.Timestamp, float]]] = defaultdict(list)
    pause_until: dict[str, pd.Timestamp] = {}
    serial = 0
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    triggered: list[dict[str, Any]] = []

    def release(until: pd.Timestamp) -> None:
        while open_positions and open_positions[0][0] <= until:
            exit_time, _, scope_key, ret = heapq.heappop(open_positions)
            if ret >= 0.0:
                continue
            cutoff = exit_time - pd.Timedelta(hours=spec.window_hours)
            history = [(stamp, value) for stamp, value in losses[scope_key] if stamp >= cutoff]
            history.append((exit_time, float(ret)))
            losses[scope_key] = history
            loss_sum = float(sum(value for _, value in history))
            severity_ok = spec.loss_sum_threshold_bps is None or loss_sum <= float(spec.loss_sum_threshold_bps)
            if len(history) >= spec.loss_count and severity_ok:
                new_pause = exit_time + pd.Timedelta(hours=spec.cooldown_hours)
                if new_pause > pause_until.get(scope_key, pd.Timestamp.min.tz_localize("UTC")):
                    pause_until[scope_key] = new_pause
                triggered.append(
                    {
                        "scope_key": scope_key,
                        "exit_time": exit_time.isoformat(),
                        "losses_in_window": int(len(history)),
                        "loss_sum_bps": loss_sum,
                        "window_hours": int(spec.window_hours),
                        "pause_until": pause_until[scope_key].isoformat(),
                    }
                )

    for row in ordered:
        signal_time = _ts(row, "signal_time")
        release(signal_time)
        scope_key = _key(row, spec.scope)
        if signal_time < pause_until.get(scope_key, pd.Timestamp.min.tz_localize("UTC")):
            skipped.append(row)
            continue
        accepted.append(row)
        heapq.heappush(open_positions, (_ts(row, "exit_time"), serial, scope_key, float(row.get("net_return_bps", 0.0))))
        serial += 1

    if ordered:
        release(max(_ts(row, "exit_time") for row in ordered))
    return accepted, {
        "spec": {
            "name": spec.name,
            "scope": spec.scope,
            "loss_count": int(spec.loss_count),
            "window_hours": int(spec.window_hours),
            "cooldown_hours": int(spec.cooldown_hours),
            "loss_sum_threshold_bps": spec.loss_sum_threshold_bps,
        },
        "input_trades": int(len(ordered)),
        "accepted_trades": int(len(accepted)),
        "skipped_trades": int(len(skipped)),
        "trigger_count": int(len(triggered)),
        "triggered": triggered,
        "lookahead_protection": "loss outcomes released only at exit_time before a later signal",
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    base, stress = _build_events(combo_path, EXTENSION_MIX)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    baseline = _stats(base, end)
    baseline["stress"] = _summary(stress)
    results: list[dict[str, Any]] = []
    for scope in ("global", "symbol"):
        for loss_count in (2, 3):
            for window_hours in (24, 48, 72, 120, 168, 240):
                for cooldown_hours in (6, 12, 24, 36, 48, 72):
                    spec = WindowSpec(
                        name=f"{scope}_loss{loss_count}_window{window_hours}h_pause{cooldown_hours}h",
                        scope=scope,
                        loss_count=loss_count,
                        window_hours=window_hours,
                        cooldown_hours=cooldown_hours,
                    )
                    accepted, diag = apply_window(base, spec)
                    stress_accepted, stress_diag = apply_window(stress, spec)
                    stats = _stats(accepted, end)
                    stats["stress"] = _summary(stress_accepted)
                    results.append(
                        {
                            "name": spec.name,
                            "spec": diag["spec"],
                            "stats": stats,
                            "diagnostics": {
                                "skipped_trades": diag["skipped_trades"],
                                "trigger_count": diag["trigger_count"],
                            },
                            "stress_diagnostics": {
                                "skipped_trades": stress_diag["skipped_trades"],
                                "trigger_count": stress_diag["trigger_count"],
                            },
                            "deltas_vs_unfiltered": {
                                "full_net_bps": float(stats["full"]["net_return_bps"] - baseline["full"]["net_return_bps"]),
                                "full_loss_bps": float(stats["full"]["loss_bps_abs"] - baseline["full"]["loss_bps_abs"]),
                                "recent_net_bps": float(stats["recent_120d"]["net_return_bps"] - baseline["recent_120d"]["net_return_bps"]),
                                "stress_net_bps": float(stats["stress"]["net_return_bps"] - baseline["stress"]["net_return_bps"]),
                            },
                        }
                    )
    results.sort(
        key=lambda item: (
            int(item["stats"]["walk_forward_recent_120d"]["positive_windows"]),
            float(item["stats"]["recent_120d"]["net_return_bps"]),
            float(item["stats"]["full"]["net_return_bps"]),
        ),
        reverse=True,
    )
    report = {
        "schema_version": "long_50k_rolling_loss_window_search_v1",
        "report": "LONG_50K_ROLLING_LOSS_WINDOW_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": EXTENSION_MIX,
        },
        "contract": {
            "alpha_frozen": True,
            "outcome_availability": "exit_time",
            "scopes": ["global", "symbol"],
            "loss_counts": [2, 3],
            "window_hours": [24, 48, 72, 120, 168, 240],
            "cooldown_hours": [6, 12, 24, 36, 48, 72],
            "selection": "predeclared grid; requires full controls before consideration",
        },
        "baseline_unfiltered_fixed_mix": baseline,
        "results": results,
        "interpretation": "Descriptive causal risk overlay only. No result creates a candidate, bundle, or live config.",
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
    for item in result["results"][:10]:
        stats = item["stats"]
        print(item["name"], stats["full"]["net_return_bps"], stats["full"]["loss_bps_abs"], stats["recent_120d"]["net_return_bps"], stats["walk_forward_recent_120d"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
