# -*- coding: utf-8 -*-
"""Causal leave-one-gate-out ablation for the reconstructed 69k parent.

This is not an optimisation menu.  The only variants are the exact parent
composition, each of its three recorded loss gates removed, and all three
removed.  Every variant applies gates before non-overlap and before the global
loss scheduler, so it measures a runnable alternative rather than deleting
rows from the final ledger.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_probe import _policy  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


VERSION = "long_69k_parent_gate_ablation_v1"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_gate_ablation_20260831.json"
FROZEN_WINDOW = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
EXPECTED_BASELINE_TRADES = 250
EXPECTED_BASELINE_BPS = 69255.74988684748


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row.get("net_return_bps", 0.0) or 0.0) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    return {
        "trade_count": int(len(values)), "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "avg_return_bps": float(values.mean()) if len(values) else None,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "loss_rate_pct": float(100.0 * len(losers) / len(values)) if len(values) else None,
    }


def _periods(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"]), int(row["signal_index"])))
    n = len(ordered)
    return {"train": ordered[: int(n * 0.60)], "tune": ordered[int(n * 0.60) : int(n * 0.80)], "lockbox": ordered[int(n * 0.80) :], "full": ordered}


def _stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {name: _summary(group) for name, group in _periods(rows).items()}


def _frames_and_root_masks() -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_DEFAULT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    return frames, _choice_masks(frames, source), list(combo["results"][0].get("gates", [])), _arrays(frames)


def _run_variant(
    frames: dict[str, Any], root_masks: dict[str, np.ndarray], gates: list[dict[str, Any]], arrays: dict[str, Any],
    *, name: str, gate_indices: tuple[int, ...],
) -> dict[str, Any]:
    masks = {symbol: root_masks[symbol].copy() for symbol in SYMBOLS}
    for index in gate_indices:
        _apply(masks, arrays, gates[index])
    extensions = _extension_mix(EXTENSION_MIX)
    base_raw, stress_raw = _policy(frames, masks, extensions)
    base, base_schedule = apply_window(base_raw, FROZEN_WINDOW)
    stress, stress_schedule = apply_window(stress_raw, FROZEN_WINDOW)
    return {
        "name": name,
        "active_gate_indices": list(gate_indices),
        "active_gate_count": len(gate_indices),
        "pre_scheduler_signal_count": {symbol: int(masks[symbol].sum()) for symbol in SYMBOLS},
        "base": _stats(base),
        "stress": _stats(stress),
        "scheduler": {
            "base_input_events": int(len(base_raw)), "base_accepted_events": int(len(base)), "base_skipped": int(base_schedule["skipped_trades"]),
            "stress_input_events": int(len(stress_raw)), "stress_accepted_events": int(len(stress)), "stress_skipped": int(stress_schedule["skipped_trades"]),
        },
    }


def build_report() -> dict[str, Any]:
    frames, masks, gates, arrays = _frames_and_root_masks()
    if len(gates) != 3:
        raise RuntimeError(f"expected exactly three recorded loss gates, got {len(gates)}")
    variants = [("canonical_all_gates", (0, 1, 2))]
    variants += [(f"remove_gate_{index + 1}", tuple(item for item in range(3) if item != index)) for index in range(3)]
    variants.append(("remove_all_gates", ()))
    raw = [_run_variant(frames, masks, gates, arrays, name=name, gate_indices=indices) for name, indices in variants]
    baseline = raw[0]
    if baseline["base"]["full"]["trade_count"] != EXPECTED_BASELINE_TRADES or abs(float(baseline["base"]["full"]["net_return_bps"]) - EXPECTED_BASELINE_BPS) > 1e-5:
        raise RuntimeError("ablation baseline does not reproduce canonical 69k parent")
    output: list[dict[str, Any]] = []
    for item in raw:
        compact = dict(item)
        compact["delta_vs_canonical_bps"] = float(item["base"]["full"]["net_return_bps"] - baseline["base"]["full"]["net_return_bps"])
        compact["fold_delta_vs_canonical_bps"] = {
            period: float(item["base"][period]["net_return_bps"] - baseline["base"][period]["net_return_bps"])
            for period in ("train", "tune", "lockbox")
        }
        compact["stress_delta_vs_canonical_bps"] = float(item["stress"]["full"]["net_return_bps"] - baseline["stress"]["full"]["net_return_bps"])
        output.append(compact)
    return {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_GATE_ABLATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "methodology": {
            "variants": "exact all-gates, leave-one-gate-out, no-gates only; no threshold changes",
            "causality": "masks before non-overlap and scheduler",
            "interpretation": "A gate is not quality-validated merely because removing it hurts aggregate PnL. It must retain contribution in later folds and then pass independent timing controls."
        },
        "gate_definitions": gates,
        "results": output,
        "decision": {"status": "ABLATION_COMPLETE_NOT_A_CANDIDATE"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT), help="report JSON path")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["decision"]["status"], "results": [{"name": item["name"], "full_bps": item["base"]["full"]["net_return_bps"], "delta": item["delta_vs_canonical_bps"], "fold_delta": item["fold_delta_vs_canonical_bps"]} for item in report["results"]]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
