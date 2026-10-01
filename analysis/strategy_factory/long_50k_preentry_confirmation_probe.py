# -*- coding: utf-8 -*-
"""Research-only pre-entry confirmation probe for the frozen 50k LONG family.

The family emits a closed-candle signal at ``N`` and the canonical execution
opens at ``N+5`` (four latency bars after the next open).  This probe tests a
small, predeclared set of conditions on the last closed candle before that
open (``N+4``).  It never uses the entry candle close and never writes a
candidate, bundle, live config or shadow state.
"""

from __future__ import annotations

import argparse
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
from analysis.strategy_factory.long_50k_composed_candidate_validation import _period_local, _window_nets  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402
from analysis.strategy_factory.long_50k_continuation_grid import _walk_forward  # noqa: E402


COMPOSITION_DEFAULT = ROOT / "analysis/reports/long_50k_gate_extension_full_composition_730d_20260829.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_preentry_confirmation_probe_730d_20260829.json"
LATENCY_BARS = 4

# These conditions are fixed before the run.  A condition is evaluated on the
# final closed candle before the canonical entry open, not on a future close.
# ``ALL`` means each symbol's own context must pass.  The cross-symbol rule is
# handled explicitly below because a single per-symbol array cannot represent
# breadth confirmation.
FILTERS: list[dict[str, Any]] = [
    {"name": "none", "type": "none"},
    {"name": "ALL_flow_ge_0", "type": "per_symbol", "feature": "flow", "operator": "ge", "threshold": 0.0},
    {"name": "ALL_slope_ge_neg005", "type": "per_symbol", "feature": "slope", "operator": "ge", "threshold": -0.005},
    {"name": "ALL_oi6_ge_0", "type": "per_symbol", "feature": "oi6", "operator": "ge", "threshold": 0.0},
    {"name": "ALL_oi24_ge_0", "type": "per_symbol", "feature": "oi24", "operator": "ge", "threshold": 0.0},
    {"name": "ETH_flow_ge_0", "type": "per_symbol", "scope": "ETH", "feature": "flow", "operator": "ge", "threshold": 0.0},
    {"name": "SOL_flow_ge_0", "type": "per_symbol", "scope": "SOL", "feature": "flow", "operator": "ge", "threshold": 0.0},
    {"name": "BTC_flow_ge_0", "type": "per_symbol", "scope": "BTC", "feature": "flow", "operator": "ge", "threshold": 0.0},
    {"name": "ETH_slope_ge_neg005", "type": "per_symbol", "scope": "ETH", "feature": "slope", "operator": "ge", "threshold": -0.005},
    {"name": "SOL_slope_ge_neg005", "type": "per_symbol", "scope": "SOL", "feature": "slope", "operator": "ge", "threshold": -0.005},
    {"name": "BTC_slope_ge_neg005", "type": "per_symbol", "scope": "BTC", "feature": "slope", "operator": "ge", "threshold": -0.005},
    {"name": "breadth_2of3_slope_ge_neg005", "type": "breadth_slope", "threshold": -0.005, "minimum": 2},
    {"name": "breadth_2of3_slope_le_neg005_veto", "type": "breadth_negative", "feature": "slope", "threshold": -0.005, "minimum": 2},
    {"name": "breadth_2of3_flow_le_neg005_veto", "type": "breadth_negative", "feature": "flow", "threshold": -0.005, "minimum": 2},
    # Aggressive-selling continuation vetoes.  These remove only a
    # conjunction (not every negative flow print), so ordinary dip/recovery
    # entries still have room.  The pair is evaluated on the same N+4 closed
    # context and is therefore available before the N+5 open.
    {"name": "ETH_adverse_flow_slope", "type": "exclude_pair", "scope": "ETH", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "slope", "operator": "le", "threshold": -0.005}]},
    {"name": "SOL_adverse_flow_slope", "type": "exclude_pair", "scope": "SOL", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "slope", "operator": "le", "threshold": -0.005}]},
    {"name": "BTC_adverse_flow_slope", "type": "exclude_pair", "scope": "BTC", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "slope", "operator": "le", "threshold": -0.005}]},
    {"name": "ETH_adverse_flow_oi", "type": "exclude_pair", "scope": "ETH", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "oi6", "operator": "le", "threshold": 0.0}]},
    {"name": "SOL_adverse_flow_oi", "type": "exclude_pair", "scope": "SOL", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "oi6", "operator": "le", "threshold": 0.0}]},
    {"name": "BTC_adverse_flow_oi", "type": "exclude_pair", "scope": "BTC", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "oi6", "operator": "le", "threshold": 0.0}]},
    # Recurring pockets seen in the chronological signal/entry screen.  The
    # entry-side conditions below are evaluated on N+4 (last closed candle),
    # while the hour condition is known already at N; this mixed form is still
    # causal for the N+5 open.
    {"name": "SOL_preentry_upper_le_098", "type": "exclude_pair", "scope": "SOL", "conditions": [{"feature": "upper", "operator": "le", "threshold": 0.09816}]},
    {"name": "BTC_preentry_upper_le_099", "type": "exclude_pair", "scope": "BTC", "conditions": [{"feature": "upper", "operator": "le", "threshold": 0.09933}]},
    {"name": "BTC_signal_hour_ge_9", "type": "signal_exclude", "scope": "BTC", "feature": "hour_utc", "operator": "ge", "threshold": 9.0},
    {"name": "BTC_signal_hour_ge9_preentry_compression_le146", "type": "mixed_exclude_pair", "scope": "BTC", "conditions": [{"source": "signal", "feature": "hour_utc", "operator": "ge", "threshold": 9.0}, {"source": "preentry", "feature": "compression", "operator": "le", "threshold": 1.46428}]},
    {"name": "ALL_signal_hour_eq22", "type": "signal_hour_exclude", "scope": "ALL", "hour": 22},
    {"name": "BTC_signal_hour_eq22", "type": "signal_hour_exclude", "scope": "BTC", "hour": 22},
    {"name": "ETH_signal_hour_eq22", "type": "signal_hour_exclude", "scope": "ETH", "hour": 22},
    {"name": "SOL_signal_hour_eq22", "type": "signal_hour_exclude", "scope": "SOL", "hour": 22},
    {"name": "ALL_signal_hour_eq9", "type": "signal_hour_exclude", "scope": "ALL", "hour": 9},
    {"name": "BTC_signal_hour_eq9", "type": "signal_hour_exclude", "scope": "BTC", "hour": 9},
    {"name": "hour9_plus_BTC_upper", "type": "compound", "filters": [{"type": "signal_hour_exclude", "scope": "ALL", "hour": 9}, {"type": "exclude_pair", "scope": "BTC", "conditions": [{"feature": "upper", "operator": "le", "threshold": 0.09933}]}]},
    {"name": "hour9_plus_SOL_upper", "type": "compound", "filters": [{"type": "signal_hour_exclude", "scope": "ALL", "hour": 9}, {"type": "exclude_pair", "scope": "SOL", "conditions": [{"feature": "upper", "operator": "le", "threshold": 0.09816}]}]},
    {"name": "hour9_plus_SOL_adverse_oi", "type": "compound", "filters": [{"type": "signal_hour_exclude", "scope": "ALL", "hour": 9}, {"type": "exclude_pair", "scope": "SOL", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "oi6", "operator": "le", "threshold": 0.0}]}]},
    {"name": "hour9_plus_ETH_adverse_oi", "type": "compound", "filters": [{"type": "signal_hour_exclude", "scope": "ALL", "hour": 9}, {"type": "exclude_pair", "scope": "ETH", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "oi6", "operator": "le", "threshold": 0.0}]}]},
    {"name": "hour9_plus_BTC_adverse_oi", "type": "compound", "filters": [{"type": "signal_hour_exclude", "scope": "ALL", "hour": 9}, {"type": "exclude_pair", "scope": "BTC", "conditions": [{"feature": "flow", "operator": "le", "threshold": -0.05}, {"feature": "oi6", "operator": "le", "threshold": 0.0}]}]},
]


def _condition(values: np.ndarray, operator: str, threshold: float) -> np.ndarray:
    finite = np.isfinite(values)
    if operator == "ge":
        return finite & (values >= float(threshold))
    if operator == "le":
        return finite & (values <= float(threshold))
    raise ValueError(f"unsupported operator: {operator}")


def _preentry_masks(
    frames: dict[str, pd.DataFrame],
    base_masks: dict[str, np.ndarray],
    arrays: dict[str, dict[str, np.ndarray]],
    filt: dict[str, Any],
) -> dict[str, np.ndarray]:
    masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
    if filt["type"] == "none":
        return masks
    if filt["type"] == "compound":
        for child in filt.get("filters", []):
            masks = _preentry_masks(frames, masks, arrays, child)
        return masks
    offset = LATENCY_BARS  # signal N -> entry open N+5; last closed bar is N+4
    if filt["type"] == "breadth_slope":
        # Count symbols' closed-bar slopes at the same UTC/index position.
        # All source frames share the canonical hourly index.  The breadth
        # rule intentionally does not require the traded symbol itself to
        # pass; it asks whether at least ``minimum`` of the three markets are
        # no longer in a steep down-slope.
        # Align by timestamp rather than positional index: the three market
        # archives can start/end at different rows after data repairs.
        shifted_flags: list[pd.Series] = []
        delta = pd.Timedelta(hours=offset)
        for symbol in SYMBOLS:
            values = arrays[symbol]["slope"]
            flags = np.isfinite(values) & (values >= float(filt["threshold"]))
            shifted_flags.append(pd.Series(flags, index=frames[symbol].index - delta))
        for symbol in SYMBOLS:
            breadth = sum(series.reindex(frames[symbol].index).fillna(False).astype(int) for series in shifted_flags)
            masks[symbol] &= breadth.to_numpy(dtype=int) >= int(filt["minimum"])
        return masks
    if filt["type"] == "breadth_negative":
        # Exclude a signal only when at least ``minimum`` markets show the
        # same adverse closed-bar condition.  This is a breadth veto, not a
        # per-symbol requirement, so an isolated weak altcoin does not block
        # a BTC/ETH/SOL entry on its own.
        shifted_flags: list[pd.Series] = []
        delta = pd.Timedelta(hours=offset)
        for symbol in SYMBOLS:
            values = arrays[symbol][str(filt["feature"])]
            flags = np.isfinite(values) & (values <= float(filt["threshold"]))
            shifted_flags.append(pd.Series(flags, index=frames[symbol].index - delta))
        for symbol in SYMBOLS:
            breadth = sum(series.reindex(frames[symbol].index).fillna(False).astype(int) for series in shifted_flags)
            masks[symbol] &= breadth.to_numpy(dtype=int) < int(filt["minimum"])
        return masks
    if filt["type"] == "exclude_pair":
        scope = str(filt.get("scope", "ALL"))
        targets = SYMBOLS if scope == "ALL" else (scope,)
        for symbol in targets:
            excluded = np.ones(len(arrays[symbol]["slope"]), dtype=bool)
            for condition in filt["conditions"]:
                values = arrays[symbol].get(str(condition["feature"]))
                if values is None:
                    raise KeyError(f"missing pre-entry feature {condition['feature']}")
                shifted = np.full(len(values), np.nan, dtype=float)
                source_idx = np.arange(len(values)) + offset
                ok = source_idx < len(values)
                shifted[ok] = values[source_idx[ok]]
                excluded &= _condition(shifted, str(condition["operator"]), float(condition["threshold"]))
            masks[symbol] &= ~excluded
        return masks
    if filt["type"] == "signal_exclude":
        scope = str(filt.get("scope", "ALL"))
        targets = SYMBOLS if scope == "ALL" else (scope,)
        for symbol in targets:
            values = arrays[symbol].get(str(filt["feature"]))
            if values is None:
                raise KeyError(f"missing signal feature {filt['feature']}")
            masks[symbol] &= ~_condition(values, str(filt["operator"]), float(filt["threshold"]))
        return masks
    if filt["type"] == "signal_hour_exclude":
        scope = str(filt.get("scope", "ALL"))
        targets = SYMBOLS if scope == "ALL" else (scope,)
        for symbol in targets:
            values = arrays[symbol].get("hour_utc")
            if values is None:
                raise KeyError("missing hour_utc")
            masks[symbol] &= values != float(filt["hour"])
        return masks
    if filt["type"] == "mixed_exclude_pair":
        scope = str(filt.get("scope", "ALL"))
        targets = SYMBOLS if scope == "ALL" else (scope,)
        for symbol in targets:
            excluded = np.ones(len(arrays[symbol]["slope"]), dtype=bool)
            for condition in filt["conditions"]:
                values = arrays[symbol].get(str(condition["feature"]))
                if values is None:
                    raise KeyError(f"missing mixed feature {condition['feature']}")
                if str(condition.get("source")) == "preentry":
                    shifted = np.full(len(values), np.nan, dtype=float)
                    source_idx = np.arange(len(values)) + offset
                    ok = source_idx < len(values)
                    shifted[ok] = values[source_idx[ok]]
                    values = shifted
                excluded &= _condition(values, str(condition["operator"]), float(condition["threshold"]))
            masks[symbol] &= ~excluded
        return masks
    scope = str(filt.get("scope", "ALL"))
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        values = arrays[symbol].get(str(filt["feature"]))
        if values is None:
            raise KeyError(f"missing pre-entry feature {filt['feature']}")
        shifted = np.full(len(values), np.nan, dtype=float)
        source_idx = np.arange(len(values)) + offset
        ok = source_idx < len(values)
        shifted[ok] = values[source_idx[ok]]
        masks[symbol] &= _condition(shifted, str(filt["operator"]), float(filt["threshold"]))
    return masks


def _run_policy(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], extensions: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [
        stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)]
        for row in base
        if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt
    ]
    rows = _multiscope_rows(base, alternatives, contexts, extensions)
    stress_rows = _multiscope_rows(stress_base, stress_alt, contexts, extensions)
    rows.sort(key=lambda row: str(row["signal_time"]))
    stress_rows.sort(key=lambda row: str(row["signal_time"]))
    return rows, stress_rows


def run(*, composition_path: Path = COMPOSITION_DEFAULT, save_path: Path = SAVE_DEFAULT, only: set[str] | None = None) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    composition = json.loads(composition_path.read_text(encoding="utf-8"))
    selected = composition["results"][0]
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    for symbol in SYMBOLS:
        arrays[symbol]["hour_utc"] = np.asarray(pd.DatetimeIndex(frames[symbol].index).hour, dtype=float)
    base_masks = _choice_masks(frames, source)
    for gate in selected.get("entry_gates", []):
        _apply(base_masks, arrays, gate)
    results: list[dict[str, Any]] = []
    for filt in FILTERS:
        if only is not None and filt["name"] not in only:
            continue
        masks = _preentry_masks(frames, base_masks, arrays, filt)
        rows, stress_rows = _run_policy(frames, masks, selected.get("extensions", {}))
        if not rows:
            continue
        end = max(pd.Timestamp(row["signal_time"]) for row in rows)
        recent = _period_local(rows, end, 120)
        holdout = _period_local(rows, end, 219)
        results.append(
            {
                "filter": filt,
                "preentry_offset": {"signal_index": "N", "entry_open": "N+5", "last_closed_context": "N+4"},
                "survivor_counts": {symbol: int(masks[symbol].sum()) for symbol in SYMBOLS},
                "full": _summary(rows),
                "recent_120d": _summary(recent),
                "holdout_219d": _summary(holdout),
                "stress": _summary(stress_rows),
                "recent_wf": {"window_nets": _window_nets(recent), "result": _walk_forward(recent, windows=6)},
            }
        )
    report = {
        "schema_version": "long_50k_preentry_confirmation_probe_v1",
        "report": "LONG_50K_PREENTRY_CONFIRMATION_PROBE",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "composition_report": str(composition_path.relative_to(ROOT)).replace("\\", "/"),
            "composition_report_hash": composition.get("report_hash"),
            "source_report_hash": source.get("report_hash"),
        },
        "contract": {"signal_candle": "closed N", "entry": "open N+5", "confirmation_candle": "closed N+4", "selection": "predeclared; no date/window tuning"},
        "results": results,
        "interpretation": "Pre-entry filters are exploratory. They must preserve a large causal sample and pass independent holdout, stress, shifted/timing and walk-forward controls before any observation decision.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "results": results})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composition", default=str(COMPOSITION_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--only", nargs="*", default=None, help="optional predeclared filter names")
    args = parser.parse_args()
    report = run(composition_path=Path(args.composition), save_path=Path(args.save), only=set(args.only) if args.only else None)
    for item in report["results"]:
        print(item["filter"]["name"], "n", item["full"]["trade_count"], "full", round(item["full"]["net_return_bps"], 1), "recent", round(item["recent_120d"]["net_return_bps"], 1), "hold", round(item["holdout_219d"]["net_return_bps"], 1), "stress", round(item["stress"]["net_return_bps"], 1), "wf", item["recent_wf"]["result"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
