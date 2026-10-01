# -*- coding: utf-8 -*-
"""Fixed-neighbour continuation grid for the frozen 50k LONG family.

This is a bounded research screen, not an optimizer that writes a strategy.
The listed thresholds were already observed in the train-only continuation
study.  We only combine their small neighbouring envelope across SOL and BTC
at the closed bar-48 checkpoint.  Results are split on the original event
chronology so tune/lockbox values remain readable and the full-sample gate is
explicitly labelled as an upper-bound comparison.
"""

from __future__ import annotations

import itertools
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
from analysis.strategy_factory.long_50k_dynamic_horizon_search import (  # noqa: E402
    _make_events,
    _summary,
    _stress_alternatives,
)
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import (  # noqa: E402
    BTC_SHOCK_EXTENSION,
    BTC_SLOPE_EXTENSION,
    DEV_ENTRY_GATE,
    SOL_EXTENSION,
    SOL_H120_EXTENSION,
    _multiscope_rows,
)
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


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_continuation_grid_730d_20260829.json"
COMBO_REPORT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _slice(rows: list[dict[str, Any]], start: pd.Timestamp | None, end: pd.Timestamp | None) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if (start is None or pd.Timestamp(row["signal_time"]) >= start)
        and (end is None or pd.Timestamp(row["signal_time"]) < end)
    ]


def _split_bounds(original: list[dict[str, Any]]) -> dict[str, tuple[pd.Timestamp | None, pd.Timestamp | None]]:
    ordered = sorted(original, key=lambda row: str(row["signal_time"]))
    n = len(ordered)
    a, b = int(n * 0.60), int(n * 0.80)
    return {
        "train": (None, pd.Timestamp(ordered[a]["signal_time"]) if a < n else None),
        "tune": (pd.Timestamp(ordered[a]["signal_time"]) if a < n else None, pd.Timestamp(ordered[b]["signal_time"]) if b < n else None),
        "lockbox": (pd.Timestamp(ordered[b]["signal_time"]) if b < n else None, None),
    }


def _delta_stats(rows: list[dict[str, Any]], original: list[dict[str, Any]], bounds: dict[str, tuple[pd.Timestamp | None, pd.Timestamp | None]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (start, end) in bounds.items():
        base = _summary(_slice(original, start, end))
        candidate = _summary(_slice(rows, start, end))
        out[name] = {
            "summary": candidate,
            "delta_net_bps": float(candidate["net_return_bps"] - base["net_return_bps"]),
            "delta_loss_bps": float(candidate["loss_bps_abs"] - base["loss_bps_abs"]),
        }
    return out


def _variant(name: str, base: dict[str, Any] | None, *, oi: float | None = None, shock: float | None = None, horizon: int | None = None) -> dict[str, Any] | None:
    if base is None:
        return None
    value = json.loads(json.dumps(base))
    value["name"] = name
    if horizon is not None:
        value["horizon"] = int(horizon)
    if oi is not None:
        for condition in value["conditions"]:
            if condition["feature"] == "oi6":
                condition["threshold"] = float(oi)
    if shock is not None:
        for condition in value["conditions"]:
            if condition["feature"] == "shock":
                condition["threshold"] = float(shock)
    return value


def _extension_grid() -> list[tuple[str, dict[str, Any]]]:
    # Values are fixed neighbours of already train-observed pockets; they are
    # not chosen after looking at the lockbox in this module.
    sol: list[tuple[str, dict[str, Any] | None]] = [
        ("none", None),
        ("sol_h96_oi_shock", SOL_EXTENSION),
        ("sol_h96_oi_shock_hi", _variant("sol_h96_oi_shock_hi", SOL_EXTENSION, shock=0.8030053142752414)),
        ("sol_h96_oi_only", _variant("sol_h96_oi_only", SOL_EXTENSION, shock=None)),
        ("sol_h120_oi_mae", SOL_H120_EXTENSION),
        ("sol_h120_oi_shock", _variant("sol_h120_oi_shock", SOL_EXTENSION, horizon=120)),
        ("sol_h120_oi_shock_hi", _variant("sol_h120_oi_shock_hi", SOL_EXTENSION, shock=0.8030053142752414, horizon=120)),
    ]
    btc: list[tuple[str, dict[str, Any] | None]] = [
        ("none", None),
        ("btc_h96_shock", BTC_SHOCK_EXTENSION),
        ("btc_h96_shock_hi", _variant("btc_h96_shock_hi", BTC_SHOCK_EXTENSION, shock=1.128)),
        ("btc_h96_slope", BTC_SLOPE_EXTENSION),
        ("btc_h120_slope", _variant("btc_h120_slope", BTC_SLOPE_EXTENSION, horizon=120)),
    ]
    out: list[tuple[str, dict[str, Any]]] = []
    for (sol_name, sol), (btc_name, btc) in itertools.product(sol, btc):
        extensions: dict[str, dict[str, Any]] = {}
        if sol is not None:
            extensions["SOL"] = sol
        if btc is not None:
            extensions["BTC"] = btc
        out.append((f"{sol_name}+{btc_name}", extensions))
    return out


def _arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    output: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        values = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        values["return6"] = close.pct_change(6).to_numpy(dtype=float)
        values["return12"] = close.pct_change(12).to_numpy(dtype=float)
        output[symbol] = values
    return output


def _run_entry_policy(
    name: str,
    gate: dict[str, Any] | list[dict[str, Any]] | None,
    base_masks: dict[str, np.ndarray],
    arrays: dict[str, dict[str, np.ndarray]],
    frames: dict[str, pd.DataFrame],
    original_rows: list[dict[str, Any]],
    bounds: dict[str, tuple[pd.Timestamp | None, pd.Timestamp | None]],
) -> list[dict[str, Any]]:
    masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
    if gate is not None:
        for item in gate if isinstance(gate, list) else [gate]:
            _apply(masks, arrays, item)
    base_rows, alternatives, contexts = _make_events(frames, masks)
    stress_alts = _stress_alternatives(frames, base_rows)
    stress_base = [
        stress_alts[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)]
        for row in base_rows
        if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alts
    ]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    results: list[dict[str, Any]] = []
    for extension_name, extensions in _extension_grid():
        rows = _multiscope_rows(base_rows, alternatives, contexts, extensions)
        stress_rows = _multiscope_rows(stress_base, stress_alts, contexts, extensions)
        deltas = _delta_stats(rows, original_rows, bounds)
        results.append({
            "entry_policy": name,
            "entry_gate": gate,
            "extension_name": extension_name,
            "extensions": extensions,
            "full": _summary(rows),
            "stress": _summary(stress_rows),
            "splits": deltas,
            "recent_120d": _summary(_period(rows, max(pd.Timestamp(r["signal_time"]) for r in original_rows), 120)),
            "holdout_219d": _summary(_period(rows, max(pd.Timestamp(r["signal_time"]) for r in original_rows), 219)),
        })
    return results


def run(*, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_REPORT.read_text(encoding="utf-8"))["results"][0]["gates"]
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    original_rows, _, _ = _make_events(frames, base_masks)
    bounds = _split_bounds(original_rows)
    entry_policies: list[tuple[str, dict[str, Any] | list[dict[str, Any]] | None]] = [
        ("baseline", None),
        ("dev_oi_location", DEV_ENTRY_GATE),
        ("full_sample_combo_upper_bound", combo),
    ]
    results: list[dict[str, Any]] = []
    for name, gate in entry_policies:
        results.extend(_run_entry_policy(name, gate, base_masks, arrays, frames, original_rows, bounds))
    results.sort(key=lambda item: (float(item["splits"]["tune"]["delta_net_bps"]), float(item["splits"]["lockbox"]["delta_net_bps"])), reverse=True)
    # Add controls only to a small fixed shortlist, after ranking on tune.
    for item in results[:12]:
        rows = []
        # Reconstructing the exact rows is intentionally avoided here; control
        # metrics are computed by the dedicated validation module.  This field
        # makes the omission explicit rather than implying a pass.
        item["controls"] = {"status": "NOT_RUN", "reason": "bounded grid; top policies require dedicated full validation"}
    report = {
        "schema_version": "long_50k_continuation_grid_v1",
        "report": "LONG_50K_CONTINUATION_GRID",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(COMBO_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "contract": {"signal_candle": "closed", "entry_latency_bars": 4, "base_horizon_bars": HORIZON_BARS, "extension_checkpoint": "bar48 close", "selection": "fixed train-observed neighbour envelope; tune ranking only for display"},
        "split": {"method": "original event chronology 60/20/20", "bounds": {key: [a.isoformat() if a is not None else None, b.isoformat() if b is not None else None] for key, (a, b) in bounds.items()}},
        "original": _summary(original_rows),
        "grid_count": len(results),
        "results": results,
        "interpretation": "The full-sample combo rows are an explicit upper bound; the dev gate rows are the non-full-sample comparison. No item is a shadow/live candidate until independent parity, WF, shifted/random and cost validation pass.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "split": report["split"], "original": report["original"], "results": report["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run()
    for item in report["results"][:30]:
        print(item["entry_policy"], item["extension_name"], "full=", round(item["full"]["net_return_bps"], 2), "train=", round(item["splits"]["train"]["delta_net_bps"], 2), "tune=", round(item["splits"]["tune"]["delta_net_bps"], 2), "lock=", round(item["splits"]["lockbox"]["delta_net_bps"], 2), "stress=", round(item["stress"]["net_return_bps"], 2))
    print(f"Saved: {SAVE_DEFAULT}")


if __name__ == "__main__":
    main()
