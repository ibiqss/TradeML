# -*- coding: utf-8 -*-
"""Research-only causal loss-cluster overlays for the frozen 50k LONG mix.

The entry gates and per-symbol extension mix are fixed before this experiment.
This module does not search alpha, mutate a candidate, or create shadow/live
artifacts.  It only asks whether a risk overlay that reacts to *closed* losses
can reduce clustered damage without sacrificing the full-sample edge.

The simulator is event-time aware: an outcome is available to the overlay only
after that trade's ``exit_time``.  A signal whose predecessor is still open
cannot use that predecessor's eventual return, which prevents look-ahead.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_probe import _policy  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


COMBO_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_circuit_breaker_search_730d_20260829.json"
# This is the top mix from the expanded, predeclared per-symbol screen.  Keep
# the explicit option names here; the older validator's short alias predates
# that menu and is intentionally not reused.
BEST_MIX = "SOL_oi_shock_close_ge_neg100_h96__ETH_mae_neg339_flow_ge_0_h72__BTC_shock_h96"


def _resolve_archived_source(path: Path) -> Path:
    """Resolve an explicitly relocated research artifact, never a new name."""

    if path.exists():
        return path
    archived = ROOT / "archive" / "strategy_surface_overflow_20260903" / path.name
    return archived if archived.exists() else path


@dataclass(frozen=True)
class BreakerSpec:
    name: str
    scope: str
    loss_streak: int
    cooldown_hours: int
    loss_sum_threshold_bps: float | None = None


SPECS: tuple[BreakerSpec, ...] = tuple(
    BreakerSpec(
        name=f"{scope}_loss{streak}_pause{hours}h",
        scope=scope,
        loss_streak=streak,
        cooldown_hours=hours,
    )
    for scope in ("global", "symbol")
    for streak in (2, 3)
    for hours in (6, 12, 24, 36, 48, 60, 72, 96)
)


def _scope_key(row: dict[str, Any], scope: str) -> str:
    return "GLOBAL" if scope == "global" else str(row["symbol"])


def _to_ts(row: dict[str, Any], key: str) -> pd.Timestamp:
    value = pd.Timestamp(row[key])
    if value.tzinfo is None:
        return value.tz_localize("UTC")
    return value.tz_convert("UTC")


def apply_breaker(rows: Iterable[dict[str, Any]], spec: BreakerSpec) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply a closed-outcome-only pause without changing any return values."""
    ordered = sorted(rows, key=lambda row: (_to_ts(row, "signal_time"), str(row.get("symbol", "")), int(row.get("signal_index", 0))))
    # Heap entries are (exit_time, serial, scope_key, return_bps); outcomes are
    # released before the next signal at the same timestamp.
    open_positions: list[tuple[pd.Timestamp, int, str, float]] = []
    streak: dict[str, int] = {}
    streak_loss_sum: dict[str, float] = {}
    pause_until: dict[str, pd.Timestamp] = {}
    serial = 0
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    triggered: list[dict[str, Any]] = []

    def release(until: pd.Timestamp) -> None:
        while open_positions and open_positions[0][0] <= until:
            exit_time, _, key, ret = heapq.heappop(open_positions)
            if ret < 0.0:
                streak[key] = streak.get(key, 0) + 1
                streak_loss_sum[key] = streak_loss_sum.get(key, 0.0) + float(ret)
            else:
                streak[key] = 0
                streak_loss_sum[key] = 0.0
            severity_ok = (
                spec.loss_sum_threshold_bps is None
                or streak_loss_sum.get(key, 0.0) <= float(spec.loss_sum_threshold_bps)
            )
            if streak[key] >= spec.loss_streak and severity_ok:
                pause_until[key] = max(
                    pause_until.get(key, pd.Timestamp.min.tz_localize("UTC")),
                    exit_time + pd.Timedelta(hours=spec.cooldown_hours),
                )
                triggered.append(
                    {
                        "scope_key": key,
                        "exit_time": exit_time.isoformat(),
                        "return_bps": float(ret),
                        "streak": int(streak[key]),
                        "pause_until": pause_until[key].isoformat(),
                    }
                )

    for row in ordered:
        signal_time = _to_ts(row, "signal_time")
        release(signal_time)
        key = _scope_key(row, spec.scope)
        if signal_time < pause_until.get(key, pd.Timestamp.min.tz_localize("UTC")):
            skipped.append(row)
            continue
        accepted.append(row)
        exit_time = _to_ts(row, "exit_time")
        ret = float(row.get("net_return_bps", 0.0))
        heapq.heappush(open_positions, (exit_time, serial, key, ret))
        serial += 1

    # The end-of-stream release is descriptive only; it cannot cause a new
    # signal, and therefore cannot affect the accepted ledger.
    if ordered:
        release(max(_to_ts(row, "exit_time") for row in ordered))
    diagnostics = {
        "spec": {
            "name": spec.name,
            "scope": spec.scope,
            "loss_streak": spec.loss_streak,
            "cooldown_hours": spec.cooldown_hours,
            "loss_sum_threshold_bps": spec.loss_sum_threshold_bps,
        },
        "input_trades": int(len(ordered)),
        "accepted_trades": int(len(accepted)),
        "skipped_trades": int(len(skipped)),
        "trigger_count": int(len(triggered)),
        "triggered": triggered,
        "lookahead_protection": "outcomes released only at exit_time before a later signal",
    }
    return accepted, diagnostics


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    end = pd.Timestamp(end)
    return [row for row in rows if end - pd.Timedelta(days=days) <= pd.Timestamp(row["signal_time"]) <= end]


def _wf(rows: list[dict[str, Any]], windows: int = 6) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    chunks = np.array_split(np.asarray(ordered, dtype=object), windows)
    nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {"window_nets": nets, "positive_windows": int(sum(net > 0 for net in nets)), "windows": int(len(nets)), "status": "PASS" if sum(net > 0 for net in nets) >= 5 else "FAIL"}


def _stats(rows: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, Any]:
    recent = _period(rows, end, 120)
    holdout = _period(rows, end, 219)
    return {
        "full": _summary(rows),
        "recent_120d": _summary(recent),
        "holdout_219d": _summary(holdout),
        "walk_forward_recent_120d": _wf(recent),
    }


def _build_events(combo_path: Path, extension_mix: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_path = _resolve_archived_source(SOURCE_REPORT)
    combo_path = _resolve_archived_source(combo_path)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    combo = json.loads(combo_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    masks = _choice_masks(frames, source)
    for gate in combo["results"][0].get("gates", []):
        _apply(masks, arrays, gate)
    # _policy builds the exact fixed entry gates plus the chosen per-symbol
    # extension policy; stress is a separate ledger and is never mixed in.
    return _policy(frames, masks, _extension_mix(extension_mix))


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT, extension_mix: str = BEST_MIX) -> dict[str, Any]:
    base_rows, stress_rows = _build_events(combo_path, extension_mix)
    base_rows.sort(key=lambda row: str(row["signal_time"]))
    stress_rows.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base_rows)
    baseline = _stats(base_rows, end)
    baseline_stress = _summary(stress_rows)
    results: list[dict[str, Any]] = []
    for spec in SPECS:
        accepted, diagnostics = apply_breaker(base_rows, spec)
        stress_accepted, stress_diagnostics = apply_breaker(stress_rows, spec)
        stats = _stats(accepted, end)
        stress = _summary(stress_accepted)
        stats["stress"] = stress
        stats["deltas_vs_baseline"] = {
            "full_net_bps": float(stats["full"]["net_return_bps"] - baseline["full"]["net_return_bps"]),
            "full_loss_bps": float(stats["full"]["loss_bps_abs"] - baseline["full"]["loss_bps_abs"]),
            "recent_net_bps": float(stats["recent_120d"]["net_return_bps"] - baseline["recent_120d"]["net_return_bps"]),
            "holdout_net_bps": float(stats["holdout_219d"]["net_return_bps"] - baseline["holdout_219d"]["net_return_bps"]),
            "stress_net_bps": float(stress["net_return_bps"] - baseline_stress["net_return_bps"]),
        }
        results.append({
            "name": spec.name,
            "spec": diagnostics["spec"],
            "stats": stats,
            "diagnostics": diagnostics,
            "stress_diagnostics": stress_diagnostics,
        })
    # This is a screen, not a promotion. Rank only by the untouched recent
    # result and require the full result to remain in the intended 60–70k band.
    results.sort(key=lambda item: (float(item["stats"]["recent_120d"]["net_return_bps"]), float(item["stats"]["full"]["net_return_bps"])), reverse=True)
    report = {
        "schema_version": "long_50k_combo_circuit_breaker_search_v1",
        "report": "LONG_50K_COMBO_CIRCUIT_BREAKER_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": extension_mix,
        },
        "contract": {
            "entry_and_exit_ledgers_fixed": True,
            "risk_only": True,
            "outcome_availability": "exit_time",
            "grid": [spec.__dict__ for spec in SPECS],
            "selection_rule": "display only; no promotion; full target band is descriptive",
        },
        "baseline": baseline,
        "baseline_stress": baseline_stress,
        "results": results,
        "interpretation": "Causal post-loss pause screen on the fixed 67k exploratory mix. A lower loss total alone is insufficient if the overlay sacrifices too many winners or fails chronological validation.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "baseline": baseline, "results": results})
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
    print("BASE", report["baseline"])
    for item in report["results"]:
        stats = item["stats"]
        print(item["name"], "n", stats["full"]["trade_count"], "full", round(stats["full"]["net_return_bps"], 2), "loss", round(stats["full"]["loss_bps_abs"], 2), "recent", round(stats["recent_120d"]["net_return_bps"], 2), "hold", round(stats["holdout_219d"]["net_return_bps"], 2), "stress", round(stats["stress"]["net_return_bps"], 2), "wf", f"{stats['walk_forward_recent_120d']['positive_windows']}/{stats['walk_forward_recent_120d']['windows']}", "skipped", item["diagnostics"]["skipped_trades"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
