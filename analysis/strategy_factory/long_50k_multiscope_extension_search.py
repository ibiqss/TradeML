# -*- coding: utf-8 -*-
"""Research-only multi-symbol horizon-extension composition for the 50k LONG family.

The canonical family exits after 48 bars.  Earlier work found a causal SOL
bar-48 continuation pocket and a few smaller BTC pockets.  This module tests
whether those pockets can coexist in one policy without using a future label:
each rule is evaluated only from the closed bar-48 context, and the thresholds
are fixed from the training slice.  It reports a chronological tune/lockbox,
holdout, stress, walk-forward and Monte Carlo view; it never creates a
candidate, bundle, live config or shadow state.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import (  # noqa: E402
    _dynamic_rows,
    _make_events,
    _summary,
    _stress_alternatives,
)
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import (  # noqa: E402
    SOURCE_REPORT,
    _choice_masks,
    _load_frames,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS,
    SYMBOLS,
    _feature_arrays,
)
from analysis.strategy_factory.research_experiment import _monte_carlo, _walk_forward  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_multiscope_extension_search_730d_20260829.json"
COMBO_REPORT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"


DEV_ENTRY_GATE = {
    "scope": "ALL",
    "mode": "and",
    "conditions": [
        {"feature": "signal_oi24", "operator": "ge", "threshold": 0.015206055703053495},
        {"feature": "signal_loc", "operator": "ge", "threshold": 0.6612886007229974},
    ],
}

SOL_EXTENSION = {
    "scope": "SOL",
    "horizon": 96,
    "conditions": [
        {"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": 0.0010801461861917883},
        {"scope": "SOL", "feature": "shock", "operator": "ge", "threshold": 0.7290683712425301},
    ],
}

# A second, independently train-ranked SOL continuation pocket.  It extends
# to 120 bars only when the bar-48 path has already shown enough OI support
# and has not suffered a deep adverse excursion.  It is deliberately kept as
# a separate comparison because a longer hold is not automatically safer.
SOL_H120_EXTENSION = {
    "scope": "SOL",
    "horizon": 120,
    "conditions": [
        {"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": 0.005687695715143581},
        {"scope": "SOL", "feature": "mae_bps", "operator": "ge", "threshold": -247.60920134401613},
    ],
}

SOL_H192_EXTENSION = {
    "scope": "SOL",
    "horizon": 192,
    "conditions": [
        {"scope": "SOL", "feature": "oi24", "operator": "ge", "threshold": 0.01727794070264335},
    ],
}

BTC_SLOPE_EXTENSION = {
    "scope": "BTC",
    "horizon": 96,
    "conditions": [
        {"scope": "BTC", "feature": "slope", "operator": "ge", "threshold": 0.006423593658059888},
    ],
}

BTC_SHOCK_EXTENSION = {
    "scope": "BTC",
    "horizon": 96,
    "conditions": [
        {"scope": "BTC", "feature": "shock", "operator": "ge", "threshold": 0.912894314738893},
    ],
}


def _arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        values = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        values["return6"] = close.pct_change(6).to_numpy(dtype=float)
        values["return12"] = close.pct_change(12).to_numpy(dtype=float)
        out[symbol] = values
    return out


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _window_nets(rows: list[dict[str, Any]], windows: int = 6) -> list[float]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    chunks = np.array_split(np.arange(len(ordered)), int(windows)) if ordered else []
    return [
        float(sum(float(ordered[int(index)].get("net_return_bps", 0.0)) for index in chunk))
        for chunk in chunks
        if len(chunk)
    ]


def _passes(context: dict[str, float | None], conditions: list[dict[str, Any]], symbol: str) -> bool:
    for condition in conditions:
        scope = str(condition.get("scope", "ALL"))
        if scope != "ALL" and scope != symbol:
            return False
        value = context.get(str(condition["feature"]))
        if value is None or not math.isfinite(float(value)):
            return False
        threshold = float(condition["threshold"])
        if condition["operator"] == "ge" and float(value) < threshold:
            return False
        if condition["operator"] == "le" and float(value) > threshold:
            return False
    return True


def _multiscope_rows(
    base_rows: list[dict[str, Any]],
    alternatives: dict[tuple[str, int, int], dict[str, Any]],
    contexts: dict[tuple[str, int], dict[str, float | None]],
    extensions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply one causal extension policy per symbol with canonical non-overlap."""

    chosen: list[dict[str, Any]] = []
    previous_exit: dict[str, int] = {}
    for base in sorted(base_rows, key=lambda row: str(row["signal_time"])):
        symbol = str(base["symbol"])
        key = (symbol, int(base["signal_index"]))
        extension = extensions.get(symbol)
        # A symbol can have a priority-ordered tier list.  The first matching
        # closed-bar rule wins, which lets a very strong continuation run to
        # h192 while the ordinary continuation pocket still uses h96.
        extension_candidates = extension if isinstance(extension, list) else ([extension] if extension else [])
        selected_extension = next(
            (
                candidate
                for candidate in extension_candidates
                if _passes(contexts.get(key, {}), list(candidate.get("conditions", [])), symbol)
            ),
            None,
        )
        should_extend = selected_extension is not None
        extension = selected_extension
        horizon = int(extension["horizon"]) if should_extend and extension else HORIZON_BARS
        row = alternatives.get((symbol, int(base["signal_index"]), horizon), base)
        if int(row["entry_index"]) <= previous_exit.get(symbol, -1):
            continue
        chosen.append(row)
        previous_exit[symbol] = int(row["exit_index"])
    return chosen


def _time_stats(rows: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, Any]:
    return {
        "full": _summary(rows),
        "recent_120d": _summary(_period(rows, end, 120)),
        "holdout_219d": _summary(_period(rows, end, 219)),
        "recent_120d_window_nets": _window_nets(_period(rows, end, 120)),
    }


def _run_policy(
    frames: dict[str, pd.DataFrame],
    masks: dict[str, np.ndarray],
    extensions: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    base_rows, alternatives, contexts = _make_events(frames, masks)
    stress_alternatives = _stress_alternatives(frames, base_rows)
    stress_base_rows = [
        stress_alternatives[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)]
        for row in base_rows
        if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alternatives
    ]
    stress_base_rows.sort(key=lambda row: str(row["signal_time"]))
    rows = _multiscope_rows(base_rows, alternatives, contexts, extensions)
    stress_rows = _multiscope_rows(stress_base_rows, stress_alternatives, contexts, extensions)
    return base_rows, rows, stress_rows


def _policy_result(
    name: str,
    entry_gate: dict[str, Any] | None,
    extensions: dict[str, dict[str, Any]],
    original_rows: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    stress_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    end = max(pd.Timestamp(row["signal_time"]) for row in original_rows)
    original = _time_stats(original_rows, end)
    result = _time_stats(rows, end)
    stress = _summary(stress_rows)
    return {
        "name": name,
        "entry_gate": entry_gate,
        "extensions": extensions,
        "metrics": result,
        "stress": stress,
        "delta_vs_original": {
            "full_net_bps": float(result["full"]["net_return_bps"] - original["full"]["net_return_bps"]),
            "full_loss_bps": float(result["full"]["loss_bps_abs"] - original["full"]["loss_bps_abs"]),
            "recent_120d_net_bps": float(result["recent_120d"]["net_return_bps"] - original["recent_120d"]["net_return_bps"]),
            "holdout_219d_net_bps": float(result["holdout_219d"]["net_return_bps"] - original["holdout_219d"]["net_return_bps"]),
        },
        "gates": {
            "full_pf": bool(result["full"]["profit_factor"] is not None and result["full"]["profit_factor"] >= 1.2),
            "recent_positive": bool(result["recent_120d"]["net_return_bps"] > 0),
            "holdout_positive": bool(result["holdout_219d"]["net_return_bps"] > 0),
            "stress_positive": bool(stress["net_return_bps"] > 0),
            "walk_forward_recent_120d": _walk_forward(_period(rows, end, 120), windows=6),
            "monte_carlo_recent_120d": _monte_carlo(_period(rows, end, 120), runs=1000, seed=20260829),
        },
    }


def run(*, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_REPORT.read_text(encoding="utf-8"))["results"][0]["gates"]
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    original_rows, _, _ = _run_policy(frames, base_masks, {})

    policies: list[tuple[str, dict[str, Any] | None, dict[str, dict[str, Any]]]] = [
        ("baseline_plus_sol", None, {"SOL": SOL_EXTENSION}),
        ("baseline_plus_btc_slope", None, {"BTC": BTC_SLOPE_EXTENSION}),
        ("baseline_plus_btc_shock", None, {"BTC": BTC_SHOCK_EXTENSION}),
        ("baseline_plus_sol_btc_slope", None, {"SOL": SOL_EXTENSION, "BTC": BTC_SLOPE_EXTENSION}),
        ("baseline_plus_sol_btc_shock", None, {"SOL": SOL_EXTENSION, "BTC": BTC_SHOCK_EXTENSION}),
        ("baseline_plus_sol_h120_btc_slope", None, {"SOL": SOL_H120_EXTENSION, "BTC": BTC_SLOPE_EXTENSION}),
        ("baseline_plus_sol_h120_btc_shock", None, {"SOL": SOL_H120_EXTENSION, "BTC": BTC_SHOCK_EXTENSION}),
        ("baseline_plus_sol_tiered_h192_h96_btc_shock", None, {"SOL": [SOL_H192_EXTENSION, SOL_EXTENSION], "BTC": BTC_SHOCK_EXTENSION}),
        ("dev_gate_plus_sol_btc_slope", DEV_ENTRY_GATE, {"SOL": SOL_EXTENSION, "BTC": BTC_SLOPE_EXTENSION}),
        ("dev_gate_plus_sol_btc_shock", DEV_ENTRY_GATE, {"SOL": SOL_EXTENSION, "BTC": BTC_SHOCK_EXTENSION}),
        ("dev_gate_plus_sol_h120_btc_slope", DEV_ENTRY_GATE, {"SOL": SOL_H120_EXTENSION, "BTC": BTC_SLOPE_EXTENSION}),
        ("dev_gate_plus_sol_h120_btc_shock", DEV_ENTRY_GATE, {"SOL": SOL_H120_EXTENSION, "BTC": BTC_SHOCK_EXTENSION}),
        ("dev_gate_plus_sol_tiered_h192_h96_btc_shock", DEV_ENTRY_GATE, {"SOL": [SOL_H192_EXTENSION, SOL_EXTENSION], "BTC": BTC_SHOCK_EXTENSION}),
        # This is an explicitly labelled upper-bound comparison: the entry
        # gate was selected on the full sample in the earlier exploratory
        # screen.  It must not be treated as an out-of-sample candidate.
        ("full_sample_combo_plus_sol_btc_slope", combo, {"SOL": SOL_EXTENSION, "BTC": BTC_SLOPE_EXTENSION}),
        ("full_sample_combo_plus_sol_btc_shock", combo, {"SOL": SOL_EXTENSION, "BTC": BTC_SHOCK_EXTENSION}),
        ("full_sample_combo_plus_sol_h120_btc_slope", combo, {"SOL": SOL_H120_EXTENSION, "BTC": BTC_SLOPE_EXTENSION}),
        ("full_sample_combo_plus_sol_h120_btc_shock", combo, {"SOL": SOL_H120_EXTENSION, "BTC": BTC_SHOCK_EXTENSION}),
        ("full_sample_combo_plus_sol_tiered_h192_h96_btc_shock", combo, {"SOL": [SOL_H192_EXTENSION, SOL_EXTENSION], "BTC": BTC_SHOCK_EXTENSION}),
    ]
    results: list[dict[str, Any]] = []
    for name, gate, extensions in policies:
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        if gate is not None:
            # The dev gate is one candidate object; the exploratory combo is
            # a list of candidate objects.  Keep both forms explicit so the
            # replay cannot accidentally apply a list as a dictionary.
            gates_to_apply = gate if isinstance(gate, list) else [gate]
            for gate_item in gates_to_apply:
                _apply(masks, arrays, gate_item)
        _, rows, stress_rows = _run_policy(frames, masks, extensions)
        results.append(_policy_result(name, gate, extensions, original_rows, rows, stress_rows))

    report = {
        "schema_version": "long_50k_multiscope_extension_search_v1",
        "report": "LONG_50K_MULTISCOPE_EXTENSION_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "combo_report": str(COMBO_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "source_report_hash": source.get("report_hash"),
        },
        "contract": {
            "signal_candle": "closed",
            "entry_latency_bars": 4,
            "base_horizon_bars": HORIZON_BARS,
            "extension_decision": "bar48 closed",
            "extension_fill": "bar96 horizon replay",
            "non_overlap": "per symbol",
            "selection": "all thresholds fixed from prior training research; no lockbox selection",
        },
        "original": _time_stats(original_rows, max(pd.Timestamp(row["signal_time"]) for row in original_rows)),
        "results": results,
        "interpretation": "Multi-symbol extension remains exploratory. The BTC/SOL rules are causal at bar48, but independent engine parity and a fresh unseen period are still required before any shadow use.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "original": report["original"], "results": report["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run()
    for item in report["results"]:
        full = item["metrics"]["full"]
        recent = item["metrics"]["recent_120d"]
        holdout = item["metrics"]["holdout_219d"]
        print(
            item["name"],
            "n=", full["trade_count"],
            "full=", round(full["net_return_bps"], 2),
            "recent=", round(recent["net_return_bps"], 2),
            "holdout=", round(holdout["net_return_bps"], 2),
            "stress=", round(item["stress"]["net_return_bps"], 2),
            "delta=", round(item["delta_vs_original"]["full_net_bps"], 2),
            "wf=", item["gates"]["walk_forward_recent_120d"].get("positive_windows"),
        )
    print(f"Saved: {SAVE_DEFAULT}")


if __name__ == "__main__":
    main()
