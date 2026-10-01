"""Causal signal-to-entry maturation replay for the frozen LONG parent.

The parent signal mask is fixed from the immutable source report and the
three frozen loss gates.  Only the executable entry latency is varied.  Every
latency is replayed with a fresh entry price, inclusive H48 horizon, fee and
stress costs, and per-symbol non-overlap.  The script is a research artifact:
it cannot create a candidate, shadow bundle, active config, or live order.

This is deliberately separate from the older ``flow confirmation`` screen.
That screen only measured a permission subset.  This runner measures the
economic cost of the actual delayed fill, so a latency can no longer look
better merely because it removed trades from a paired ledger.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _profile  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, _non_overlapping_signal_indices, replay_events  # noqa: E402


VERSION = "long_69k_parent_entry_maturation_v1"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_entry_maturation_20260831.json"
LATENCIES = (0, 1, 2, 3, 4, 5, 6, 8)
STRESS_BPS = 30.0


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    winners, losers = values[values > 0.0], values[values < 0.0]
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "loser_bps": float(losers.sum()) if len(losers) else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "average_trade_bps": float(values.mean()) if len(values) else None,
        "win_rate_pct": float(100.0 * len(winners) / len(values)) if len(values) else None,
        "worst_trade_bps": float(values.min()) if len(values) else None,
    }


def _split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: (str(row.get("signal_time", "")), str(row.get("symbol", "")), int(row.get("signal_index", -1))))
    n = len(ordered)
    return {"train": ordered[: int(n * 0.60)], "tune": ordered[int(n * 0.60) : int(n * 0.80)], "lockbox": ordered[int(n * 0.80) :], "full": ordered}


def _replay_latency(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], latency: int, scenario: str) -> list[dict[str, Any]]:
    profile = replace(_profile(4), entry_latency_bars=int(latency), profile_id=f"long_69k_parent_maturation_lat{int(latency)}")
    exit_spec = ExitSpec("fixed_48", HORIZON_BARS)
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = frames[symbol]
        raw = np.flatnonzero(masks[symbol]).tolist()
        eligible = _non_overlapping_signal_indices(frame, raw, horizon_bars=HORIZON_BARS + int(latency))
        values = replay_events(frame, eligible, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=int(latency), scenario=scenario, stress_bps_override=STRESS_BPS if scenario == "stress" else None, timeframe="1h")
        for value in values:
            value["symbol"] = symbol
        rows.extend(values)
    return sorted(rows, key=lambda row: (str(row.get("signal_time", "")), str(row.get("symbol", "")), int(row.get("signal_index", -1))))


def _delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        "net_return_bps": float(candidate["net_return_bps"] - baseline["net_return_bps"]),
        "trade_count": int(candidate["trade_count"] - baseline["trade_count"]),
        "average_trade_bps": (float(candidate["average_trade_bps"] - baseline["average_trade_bps"]) if candidate.get("average_trade_bps") is not None and baseline.get("average_trade_bps") is not None else None),
    }


def run(*, save: Path = DEFAULT_REPORT, latencies: tuple[int, ...] = LATENCIES) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_DEFAULT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    masks = _choice_masks(frames, source)
    selected = combo.get("results", [{}])[0]
    for gate in selected.get("gates", []):
        _apply(masks, arrays, gate)
    results: list[dict[str, Any]] = []
    rows_by_latency: dict[int, list[dict[str, Any]]] = {}
    stress_by_latency: dict[int, list[dict[str, Any]]] = {}
    for latency in tuple(dict.fromkeys(int(value) for value in latencies)):
        rows = _replay_latency(frames, masks, latency, "base")
        stress = _replay_latency(frames, masks, latency, "stress")
        rows_by_latency[latency], stress_by_latency[latency] = rows, stress
    baseline = _summary(rows_by_latency[4])
    baseline_stress = _summary(stress_by_latency[4])
    for latency in rows_by_latency:
        split = _split(rows_by_latency[latency])
        stress_split = _split(stress_by_latency[latency])
        metrics = {name: _summary(value) for name, value in split.items()}
        stress_metrics = {name: _summary(value) for name, value in stress_split.items()}
        results.append({
            "latency_bars": latency,
            "entry_contract": f"signal N -> entry N+{latency + 1} open",
            "metrics": metrics,
            "stress": stress_metrics,
            "delta_vs_parent_latency4": _delta(metrics["full"], baseline),
            "stress_delta_vs_parent_latency4": _delta(stress_metrics["full"], baseline_stress),
            "causal": True,
            "selection_source": "fixed pre-registered latency grid; no lockbox ranking",
        })
    results.sort(key=lambda item: int(item["latency_bars"]))
    best_tune = max(results, key=lambda item: float(item["delta_vs_parent_latency4"]["net_return_bps"]) if int(item["latency_bars"]) != 4 else -float("inf"))
    output = {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_ENTRY_MATURATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {"signal_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(COMBO_DEFAULT.relative_to(ROOT)).replace("\\", "/"), "signal_report_hash": source.get("report_hash"), "combo_report_hash": combo.get("report_hash")},
        "contract": {"signal_candle": "closed 1h N", "parent_latency_bars": 4, "parent_entry": "N+5 open", "exit": "fixed H48 inclusive", "cost": "shared ExecutionProfile", "stress_extra_bps": STRESS_BPS, "non_overlap": "per symbol", "scheduler": "not applied in latency diagnostic; full parent scheduler replay is a separate gate"},
        "baseline_latency4": {"base": baseline, "stress": baseline_stress},
        "results": results,
        "diagnostics": {"train_best_non_parent_latency": int(best_tune["latency_bars"]), "train_selection_allowed": False, "information_boundary": "only signal and execution path through the selected entry open; no terminal outcome used for permission"},
        "decision": {"status": "SCREEN_COMPLETE_NOT_A_CANDIDATE", "selected_latency": None, "reason": "Latency/entry maturation is measured with actual fills, but no alternative is accepted without current H48/H96 mix, global loss scheduler, stress, shifted/random and independent-engine replay."},
    }
    output["report_hash"] = canonical_hash({**output, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    args = parser.parse_args()
    output = run(save=Path(args.save))
    print(json.dumps({"status": output["decision"]["status"], "baseline": output["baseline_latency4"], "latencies": [{"latency": item["latency_bars"], "full": item["metrics"]["full"], "delta": item["delta_vs_parent_latency4"]} for item in output["results"]]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
