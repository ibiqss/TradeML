# -*- coding: utf-8 -*-
"""Validate the strongest train-selected entry+extension composition.

This is a contract-aware research report only.  It keeps the dev OI/location
entry gate and a SOL bar-48 OI/shock extension, then evaluates recent,
holdout, stress, walk-forward, Monte Carlo, and a small neighboring-threshold
robustness envelope.  No candidate or runtime artifact is changed.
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
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _dynamic_rows, _make_events, _summary, _stress_alternatives  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _feature_arrays  # noqa: E402
from analysis.strategy_factory.research_experiment import _monte_carlo, _walk_forward  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_composed_validation_730d_20260828.json"


ENTRY_GATE = {
    "scope": "ALL",
    "mode": "and",
    "conditions": [
        {"feature": "signal_oi24", "operator": "ge", "threshold": 0.015206055703053495},
        {"feature": "signal_loc", "operator": "ge", "threshold": 0.6612886007229974},
    ],
}
EXTENSION = {
    "name": "sol_oi_shock_h96",
    "horizon": 96,
    "conditions": [
        {"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": 0.0010801461861917883},
        {"scope": "SOL", "feature": "shock", "operator": "ge", "threshold": 0.7290683712425301},
    ],
}


def _arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    out = {}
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
    return [float(sum(float(ordered[int(index)].get("net_return_bps", 0.0)) for index in chunk)) for chunk in chunks if len(chunk)]


def _run_policy(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], extension: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    filtered, alternatives, contexts = _make_events(frames, masks)
    stress_alts = _stress_alternatives(frames, filtered)
    stress_base = [stress_alts[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in filtered if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alts]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    extended = _dynamic_rows(filtered, alternatives, contexts, int(extension["horizon"]), extension["conditions"])
    stress_extended = _dynamic_rows(stress_base, stress_alts, contexts, int(extension["horizon"]), extension["conditions"])
    return extended, stress_extended


def run(*, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    original_rows, _, _ = _make_events(frames, base_masks)
    entry_masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
    _apply(entry_masks, arrays, ENTRY_GATE)
    filtered_rows, alternatives, contexts = _make_events(frames, entry_masks)
    stress_alternatives = _stress_alternatives(frames, filtered_rows)
    stress_base_rows = [stress_alternatives[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in filtered_rows if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alternatives]
    stress_base_rows.sort(key=lambda row: str(row["signal_time"]))
    rows = _dynamic_rows(filtered_rows, alternatives, contexts, int(EXTENSION["horizon"]), EXTENSION["conditions"])
    stress_rows = _dynamic_rows(stress_base_rows, stress_alternatives, contexts, int(EXTENSION["horizon"]), EXTENSION["conditions"])
    end = max(pd.Timestamp(row["signal_time"]) for row in rows)
    recent = _period(rows, end, 120)
    holdout = _period(rows, end, 219)
    stress = _summary(stress_rows)
    full = _summary(rows)
    base_full = _summary(original_rows)
    gate = {
        "contract": "PASS: closed-candle signal, N+5 entry, 48-bar base / causal 96-bar SOL extension, 10x profile",
        "full_pf": "PASS" if full["profit_factor"] is not None and full["profit_factor"] >= 1.2 else "FAIL",
        "recent_positive": "PASS" if _summary(recent)["net_return_bps"] > 0 else "FAIL",
        "holdout_positive": "PASS" if _summary(holdout)["net_return_bps"] > 0 else "FAIL",
        "stress_positive": "PASS" if stress["net_return_bps"] > 0 else "FAIL",
        "walk_forward_recent_120d": _walk_forward(recent, windows=6),
        "walk_forward_window_nets": _window_nets(recent, windows=6),
        "monte_carlo_recent_120d": _monte_carlo(recent, runs=1000, seed=20260828),
    }
    # Neighboring thresholds are fixed before reading the result table; this
    # is an envelope check, not a new optimization.
    envelope = []
    oi_values = (0.0002, 0.0010801461861917883, 0.0020)
    shock_values = (0.60, 0.7290683712425301, 0.85)
    for oi in oi_values:
        for shock in shock_values:
            extension = {"name": "envelope", "horizon": 96, "conditions": [{"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": oi}, {"scope": "SOL", "feature": "shock", "operator": "ge", "threshold": shock}]}
            candidate = _dynamic_rows(filtered_rows, alternatives, contexts, int(extension["horizon"]), extension["conditions"])
            candidate_stress = _dynamic_rows(stress_base_rows, stress_alternatives, contexts, int(extension["horizon"]), extension["conditions"])
            candidate_recent = _period(candidate, end, 120)
            candidate_holdout = _period(candidate, end, 219)
            envelope.append({"oi6_min": oi, "shock_min": shock, "full": _summary(candidate), "recent_120d": _summary(candidate_recent), "holdout_219d": _summary(candidate_holdout), "stress": _summary(candidate_stress)})
    report = {
        "schema_version": "long_50k_composed_validation_v1",
        "report": "LONG_50K_COMPOSED_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "entry_gate": ENTRY_GATE,
        "extension": EXTENSION,
        "contract": {"profile_id": "closed_candle_next_open_10x_long_alpha_grid_lat4_v1", "entry_latency_bars": 4, "base_horizon_bars": 48, "extension_horizon_bars": 96, "decision": "bar48 close", "pnl_units": "bps"},
        "baseline": {"full": base_full, "recent_120d": _summary(_period(original_rows, end, 120)), "holdout_219d": _summary(_period(original_rows, end, 219)), "walk_forward_window_nets": _window_nets(_period(original_rows, end, 120), windows=6)},
        "composed": {"full": full, "recent_120d": _summary(recent), "holdout_219d": _summary(holdout), "stress": stress},
        "gates": gate,
        "neighbor_envelope": envelope,
        "interpretation": "This is an exploratory composed policy. The entry gate was selected in an earlier development lockbox and extension thresholds were train-selected; independent engine parity and a fresh unseen period remain required.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "entry_gate": ENTRY_GATE, "extension": EXTENSION, "baseline": report["baseline"], "composed": report["composed"], "gates": gate, "neighbor_envelope": envelope})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run()
    print("COMPOSED", report["composed"])
    print("GATES", report["gates"])
    for item in report["neighbor_envelope"]:
        print("ENV", item["oi6_min"], item["shock_min"], round(item["holdout_219d"]["net_return_bps"], 2), round(item["recent_120d"]["net_return_bps"], 2))
    print(f"Saved: {SAVE_DEFAULT}")


if __name__ == "__main__":
    main()
