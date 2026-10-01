# -*- coding: utf-8 -*-
"""Full control report for the 55k loss-gate plus guarded extension policy.

The entry combination is loaded verbatim from the frozen exploratory report
and the extension menu is fixed in code before this validation run.  This is a
validator, not a search: it writes only a research report and never creates a
candidate, bundle, live config or shadow state.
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
from analysis.strategy_factory.long_50k_composed_candidate_validation import _controls, _period_local, _window_nets  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_probe import EXTENSIONS, _policy  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_mix_search import OPTIONS  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402
from analysis.strategy_factory.research_experiment import _monte_carlo, _walk_forward  # noqa: E402


COMBO_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_extension_validation_730d_20260829.json"
BEST_MIX = "SOL_guard__ETH_flow__BTC_orig"


def _extension_mix(name: str) -> dict[str, dict[str, Any] | None]:
    parts = str(name).split("__")
    if len(parts) != 3:
        raise ValueError(f"invalid extension mix: {name}")
    selected: dict[str, dict[str, Any] | None] = {}
    for part in parts:
        symbol, option = part.split("_", 1)
        if symbol not in OPTIONS or option not in OPTIONS[symbol]:
            raise ValueError(f"unknown extension option: {part}")
        selected[symbol] = OPTIONS[symbol][option]
    return selected


def _shift_mask(mask: np.ndarray, shift: int) -> np.ndarray:
    result = np.zeros(len(mask), dtype=bool)
    indices = np.flatnonzero(mask) + int(shift)
    indices = indices[(indices >= 0) & (indices < len(mask))]
    result[indices] = True
    return result


def _dynamic_shift_controls(
    frames: dict[str, pd.DataFrame],
    masks: dict[str, np.ndarray],
    extensions: dict[str, dict[str, Any]],
    canonical_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare shifted streams using the same dynamic horizon policy."""
    actual_by_symbol = {
        symbol: float(sum(float(row.get("net_return_bps", 0.0)) for row in canonical_rows if str(row["symbol"]) == symbol))
        for symbol in SYMBOLS
    }
    out: dict[str, Any] = {}
    for symbol in SYMBOLS:
        per_symbol: dict[str, Any] = {}
        for shift in (-4, -1, 1, 4):
            shifted_masks = {s: masks[s].copy() for s in SYMBOLS}
            shifted_masks[symbol] = _shift_mask(masks[symbol], shift)
            shifted_rows, _ = _policy(frames, shifted_masks, extensions)
            selected = [row for row in shifted_rows if str(row["symbol"]) == symbol]
            per_symbol[str(shift)] = {"summary": _summary(selected), "net_return_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in selected))}
        out[symbol] = {"actual_net_bps": actual_by_symbol[symbol], "shifted": per_symbol}
    return out


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT, random_runs: int = 1000, extension_mix: str = BEST_MIX) -> dict:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(combo_path.read_text(encoding="utf-8"))
    selected = combo["results"][0]
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    masks = _choice_masks(frames, source)
    for gate in selected.get("gates", []):
        _apply(masks, arrays, gate)
    extensions = _extension_mix(extension_mix)
    rows, stress_rows = _policy(frames, masks, extensions)
    base = list(rows)
    base.sort(key=lambda row: str(row["signal_time"]))
    rows.sort(key=lambda row: str(row["signal_time"]))
    stress_rows.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    recent = _period_local(rows, end, 120)
    holdout = _period_local(rows, end, 219)
    controls = _controls(frames, masks, runs=max(100, int(random_runs)))
    dynamic_shifted = _dynamic_shift_controls(frames, masks, extensions, rows)
    shifted_worse: dict[str, list[int]] = {
        symbol: [int(key) for key, value in item["shifted"].items() if float(value["net_return_bps"]) > float(item["actual_net_bps"])]
        for symbol, item in dynamic_shifted.items()
    }
    full = _summary(rows)
    recent_summary = _summary(recent)
    holdout_summary = _summary(holdout)
    stress_summary = _summary(stress_rows)
    wf = _walk_forward(recent, windows=6)
    mc = _monte_carlo(recent, runs=max(100, int(random_runs)), seed=20260829)
    gates = {
        "contract": "PASS",
        "full_pf": "PASS" if full.get("profit_factor") is not None and full["profit_factor"] >= 1.2 else "FAIL",
        "recent_positive": "PASS" if recent_summary["net_return_bps"] > 0 else "FAIL",
        "holdout_positive": "PASS" if holdout_summary["net_return_bps"] > 0 else "FAIL",
        "stress_positive": "PASS" if stress_summary["net_return_bps"] > 0 else "FAIL",
        "latency": "PASS" if controls["no_better_latency"] else "FAIL",
        "random_timing": "PASS" if controls["random_pass"] else "FAIL",
        "shifted": "PASS" if not any(shifted_worse.values()) else "FAIL",
        "walk_forward": wf,
        "monte_carlo": mc,
    }
    hard_failures = [key for key, value in gates.items() if value == "FAIL" or (isinstance(value, dict) and value.get("status") == "FAIL")]
    output = {
        "schema_version": "long_50k_combo_extension_validation_v1",
        "report": "LONG_50K_COMBO_EXTENSION_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "candidate_id": "LONG_50K_LOSS_GATE_COMBO_GUARDED_EXTENSION",
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "combo_hash": combo.get("report_hash")},
        "entry_gates": selected.get("gates", []),
        "extensions": extensions,
        "extension_mix": extension_mix,
        "contract": {"signal_candle": "closed", "entry_latency_bars": 4, "base_horizon_bars": HORIZON_BARS, "extension_decision": "bar48 close", "pnl_units": "bps", "leverage_profile": "10x projection only; alpha bps unlevered"},
        "full": full,
        "recent_120d": recent_summary,
        "holdout_219d": holdout_summary,
        "stress": stress_summary,
        "walk_forward_recent_120d": {"result": wf, "window_nets": _window_nets(recent)},
        "monte_carlo_recent_120d": mc,
        "controls": controls,
        "dynamic_shift_controls": dynamic_shifted,
        "shifted_worse_than_canonical_by_symbol": shifted_worse,
        "gates": gates,
        "status": "RESEARCH_MORE" if hard_failures else "VALIDATION_PASS_RESEARCH_ONLY",
        "hard_failures": hard_failures,
        "interpretation": "Fixed exploratory loss gates plus fixed bar48 guarded extensions. Values are validated without re-ranking; no shadow/live promotion is implied.",
    }
    output["report_hash"] = canonical_hash(output)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--extension-mix", default=BEST_MIX)
    args = parser.parse_args()
    result = run(combo_path=Path(args.combo), save_path=Path(args.save), random_runs=max(100, int(args.random_runs)), extension_mix=str(args.extension_mix))
    print("FULL", result["full"])
    print("RECENT", result["recent_120d"])
    print("HOLDOUT", result["holdout_219d"])
    print("STRESS", result["stress"])
    print("WF", result["walk_forward_recent_120d"])
    print("GATES", result["gates"])
    print("FAILURES", result["hard_failures"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
