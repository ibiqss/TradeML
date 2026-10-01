# -*- coding: utf-8 -*-
"""Research-only conditional horizon extension for the frozen 50k LONG family.

The canonical family exits at bar 48.  This experiment asks whether the
48th closed candle contains enough *causal* information to let a strong path
run to bar 60/72/96 while leaving other trades on the canonical horizon.
It uses train-only threshold discovery and reports tune/lockbox results.  It
never writes candidates, shadow bundles, active configs, or live state.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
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
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _resolve_archived_source, _summary  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _feature_arrays, _profile  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, _non_overlapping_signal_indices, replay_events  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_dynamic_horizon_search_730d_20260828.json"
# Longer horizons are retained for the deep continuation study.  The
# canonical family remains 48 bars; these are optional causal alternatives
# selected only from the closed bar-48 context and are never a default/live
# profile by themselves.
HORIZONS = (60, 72, 96, 120, 144, 192, 240)
QUANTILES = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
FEATURES = (
    "close_ret_bps", "mfe_bps", "mae_bps", "bars_since_high", "new_high_count",
    "flow", "flow_z", "oi6", "oi24", "funding_z", "relative", "slope",
    "range", "upper", "loc", "shock", "atr_rank", "compression",
    "return6", "return12", "ema_gap_bps",
)


def _profile_for(horizon: int, latency_bars: int = 4):
    """Build an explicit profile for a horizon/latency control pair."""
    base = _profile(int(latency_bars))
    return replace(base, horizon_bars=int(horizon), profile_id=f"{base.profile_id}_h{int(horizon)}")


def _replay_many(
    frame: pd.DataFrame,
    signal_indices: list[int],
    symbol: str,
    horizon: int,
    scenario: str,
    *,
    latency_bars: int = 4,
) -> list[dict[str, Any]]:
    values = replay_events(
        frame,
        [int(index) for index in signal_indices],
        side="LONG",
        profile=_profile_for(horizon, latency_bars),
        exit_spec=ExitSpec(f"fixed_{int(horizon)}", int(horizon)),
        latency_bars=int(latency_bars),
        scenario=scenario,
        stress_bps_override=30.0 if scenario == "stress" else None,
        timeframe="1h",
    )
    for value in values:
        value["symbol"] = symbol
    return values


def _path_context(frame: pd.DataFrame, row: dict[str, Any]) -> dict[str, float | None]:
    entry_index = int(row["entry_index"])
    checkpoint = entry_index + HORIZON_BARS - 1
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    entry = float(row["entry_price"])
    if checkpoint >= len(frame) or not math.isfinite(entry) or entry <= 0:
        return {feature: None for feature in FEATURES}
    favorable = (high[entry_index : checkpoint + 1] - entry) / entry * 10000.0
    adverse = (low[entry_index : checkpoint + 1] - entry) / entry * 10000.0
    running = np.maximum.accumulate(favorable)
    # A running maximum stays equal to the last high on every subsequent
    # bar.  Looking for ``running == running[-1]`` therefore always returns
    # the checkpoint bar and silently reports ``bars_since_high == 0``.
    # The causal feature must use the bars where the running maximum actually
    # increased; this is the last such index before the decision checkpoint.
    new_high_mask = np.r_[True, np.diff(running) > 1e-12]
    new_high_count = int(np.count_nonzero(new_high_mask))
    new_high_indices = np.flatnonzero(new_high_mask)
    last_high = int(new_high_indices[-1]) if len(new_high_indices) else 0
    arrays = _feature_arrays(frame)

    def at(key: str) -> float | None:
        values = arrays.get(key)
        if values is None or checkpoint >= len(values):
            return None
        value = float(values[checkpoint])
        return value if math.isfinite(value) else None

    close_ret = (close[checkpoint] - entry) / entry * 10000.0
    ema_series = pd.to_numeric(frame.get("ema24"), errors="coerce")
    ema_value = float(ema_series.iloc[checkpoint]) if ema_series is not None and checkpoint < len(ema_series) and math.isfinite(float(ema_series.iloc[checkpoint])) and float(ema_series.iloc[checkpoint]) != 0 else None
    ema_gap = (close[checkpoint] / ema_value - 1.0) * 10000.0 if ema_value is not None else None
    close_series = pd.Series(close, index=frame.index)
    ret6 = float(close_series.pct_change(6).iloc[checkpoint]) if checkpoint >= 6 and math.isfinite(float(close_series.pct_change(6).iloc[checkpoint])) else None
    ret12 = float(close_series.pct_change(12).iloc[checkpoint]) if checkpoint >= 12 and math.isfinite(float(close_series.pct_change(12).iloc[checkpoint])) else None
    return {
        "close_ret_bps": float(close_ret),
        "mfe_bps": float(np.max(favorable)) if len(favorable) else None,
        "mae_bps": float(np.min(adverse)) if len(adverse) else None,
        "bars_since_high": float(len(running) - 1 - last_high) if len(running) else None,
        "new_high_count": float(new_high_count),
        "flow": at("flow"), "flow_z": at("flow_z"), "oi6": at("oi6"), "oi24": at("oi24"),
        "funding_z": at("funding_z"), "relative": at("relative"), "slope": at("slope"),
        "range": at("range"), "upper": at("upper"), "loc": at("loc"), "shock": at("shock"),
        "atr_rank": at("atr_rank"), "compression": at("compression"),
        "return6": ret6, "return12": ret12, "ema_gap_bps": ema_gap,
    }


def _make_events(
    frames: dict[str, pd.DataFrame],
    masks: dict[str, np.ndarray],
    *,
    latency_bars: int = 4,
    horizons: tuple[int, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int, int], dict[str, Any]], dict[tuple[str, int], dict[str, float | None]]]:
    base_rows: list[dict[str, Any]] = []
    alternatives: dict[tuple[str, int, int], dict[str, Any]] = {}
    contexts: dict[tuple[str, int], dict[str, float | None]] = {}
    requested_horizons = tuple(dict.fromkeys(int(value) for value in (horizons or (HORIZON_BARS, *HORIZONS))))
    if HORIZON_BARS not in requested_horizons:
        requested_horizons = (HORIZON_BARS, *requested_horizons)
    for symbol in SYMBOLS:
        frame = frames[symbol]
        # Build the baseline signal sequence with the canonical 48-bar
        # non-overlap rule.  A longer extension horizon must not silently
        # remove baseline signals before the conditional policy is applied.
        eligible = _non_overlapping_signal_indices(frame, np.flatnonzero(masks[symbol]).tolist(), horizon_bars=HORIZON_BARS + int(latency_bars))
        base_values = _replay_many(frame, eligible, symbol, HORIZON_BARS, "base", latency_bars=int(latency_bars))
        base_by_index = {int(value["signal_index"]): value for value in base_values}
        for index in eligible:
            base = base_by_index.get(int(index))
            if base is None:
                continue
            base_rows.append(base)
            contexts[(symbol, int(index))] = _path_context(frame, base)
        for horizon in requested_horizons:
            for alternative in _replay_many(frame, eligible, symbol, horizon, "base", latency_bars=int(latency_bars)):
                alternatives[(symbol, int(alternative["signal_index"]), int(horizon))] = alternative
    base_rows.sort(key=lambda row: str(row["signal_time"]))
    return base_rows, alternatives, contexts


def _dynamic_rows(base_rows: list[dict[str, Any]], alternatives: dict[tuple[str, int, int], dict[str, Any]], contexts: dict[tuple[str, int], dict[str, float | None]], horizon: int, conditions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    previous_exit: dict[str, int] = {}
    for base in base_rows:
        key = (str(base["symbol"]), int(base["signal_index"]))
        should_extend = False
        if conditions:
            should_extend = True
            context = contexts.get(key, {})
            for condition in conditions:
                scope = str(condition.get("scope", "ALL"))
                if scope != "ALL" and scope != key[0]:
                    should_extend = False
                    break
                value = context.get(str(condition["feature"]))
                if value is None or not math.isfinite(float(value)):
                    should_extend = False
                    break
                if condition["operator"] == "ge" and float(value) < float(condition["threshold"]):
                    should_extend = False
                    break
                if condition["operator"] == "le" and float(value) > float(condition["threshold"]):
                    should_extend = False
                    break
        row = alternatives.get((key[0], key[1], int(horizon))) if should_extend else base
        if row is None:
            row = base
        # Extending a position can consume the next canonical event.  Apply
        # the same deterministic non-overlap rule rather than counting both.
        if int(row["entry_index"]) <= previous_exit.get(key[0], -1):
            continue
        chosen.append(row)
        previous_exit[key[0]] = int(row["exit_index"])
    return chosen


def _condition_mask(contexts: list[dict[str, float | None]], feature: str, operator: str, threshold: float) -> np.ndarray:
    values = np.asarray([float(context.get(feature)) if context.get(feature) is not None else np.nan for context in contexts], dtype=float)
    return np.isfinite(values) & ((values >= threshold) if operator == "ge" else (values <= threshold))


def _stats(base_rows: list[dict[str, Any]], rows: list[dict[str, Any]], indices: tuple[int, int]) -> dict[str, Any]:
    base = base_rows[indices[0] : indices[1]]
    if not base:
        selected = []
    else:
        start = pd.Timestamp(base[0]["signal_time"])
        end = pd.Timestamp(base[-1]["signal_time"])
        selected = [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]
    base_summary = _summary(base)
    summary = _summary(selected)
    return {"summary": summary, "delta_net_bps": float(summary["net_return_bps"] - base_summary["net_return_bps"]), "delta_loss_bps": float(summary["loss_bps_abs"] - base_summary["loss_bps_abs"])}


def _stress_alternatives(
    frames: dict[str, pd.DataFrame],
    base_rows: list[dict[str, Any]],
    *,
    latency_bars: int = 4,
) -> dict[tuple[str, int, int], dict[str, Any]]:
    output: dict[tuple[str, int, int], dict[str, Any]] = {}
    for symbol in SYMBOLS:
        signal_indices = [int(row["signal_index"]) for row in base_rows if str(row["symbol"]) == symbol]
        frame = frames[symbol]
        for horizon in (HORIZON_BARS, *HORIZONS):
            for alternative in _replay_many(frame, signal_indices, symbol, horizon, "stress", latency_bars=int(latency_bars)):
                output[(symbol, int(alternative["signal_index"]), int(horizon))] = alternative
    return output


def run(*, save_path: Path = SAVE_DEFAULT, top: int = 30, per_symbol: bool = False) -> dict[str, Any]:
    source_path = _resolve_archived_source(SOURCE_REPORT)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    masks = _choice_masks(frames, source)
    base_rows, alternatives, contexts_by_key = _make_events(frames, masks)
    stress_alternatives = _stress_alternatives(frames, base_rows)
    stress_base_rows = []
    for row in base_rows:
        stress_row = stress_alternatives.get((str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS))
        if stress_row is not None:
            stress_base_rows.append(stress_row)
    stress_base_rows.sort(key=lambda row: str(row["signal_time"]))
    base_rows.sort(key=lambda row: str(row["signal_time"]))
    context_order = [(str(row["symbol"]), int(row["signal_index"])) for row in base_rows]
    symbol_order = [str(row["symbol"]) for row in base_rows]
    contexts = [contexts_by_key.get(key, {}) for key in context_order]
    n = len(base_rows)
    train_end = int(n * 0.60)
    tune_end = int(n * 0.80)
    splits = {"train": (0, train_end), "tune": (train_end, tune_end), "lockbox": (tune_end, n)}
    base_by_split = {name: _summary(base_rows[start:end]) for name, (start, end) in splits.items()}

    # Quantiles are computed on the training window only.
    conditions: list[dict[str, Any]] = []
    train_contexts = contexts[:train_end]
    scopes = list(SYMBOLS) if per_symbol else ["ALL"]
    for scope in scopes:
        scope_rows = [index for index, symbol in enumerate(symbol_order[:train_end]) if scope == "ALL" or symbol == scope]
        for feature in FEATURES:
            values = np.asarray([float(train_contexts[index][feature]) for index in scope_rows if train_contexts[index].get(feature) is not None and math.isfinite(float(train_contexts[index][feature]))], dtype=float)
            if len(values) < 12:
                continue
            for quantile in QUANTILES:
                threshold = float(np.quantile(values, quantile))
                for operator in ("ge", "le"):
                    conditions.append({"scope": scope, "feature": feature, "operator": operator, "threshold": threshold, "quantile": quantile})

    candidates: list[dict[str, Any]] = []
    # Keep pair search bounded and deterministic: score all singles on the
    # train window, then pair the strongest causal conditions.
    single_scored: list[tuple[float, dict[str, Any]]] = []
    for condition in conditions:
        for horizon in HORIZONS:
            rule = [condition]
            rows = _dynamic_rows(base_rows, alternatives, contexts_by_key, horizon, rule)
            train = _stats(base_rows, rows, splits["train"])
            selected = sum(1 for index, context in enumerate(train_contexts) if (condition.get("scope", "ALL") == "ALL" or symbol_order[index] == condition["scope"]) and _condition_mask([context], condition["feature"], condition["operator"], float(condition["threshold"]))[0])
            if selected < 12:
                continue
            item = {"horizon": horizon, "conditions": rule, "train": train, "selected_train": int(selected)}
            candidates.append(item)
            single_scored.append((float(train["delta_net_bps"]), item))
    single_scored.sort(key=lambda x: x[0], reverse=True)
    strong = [item for _, item in single_scored[: min(80, len(single_scored))]]
    pair_specs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for left, right in itertools.combinations(strong, 2):
        if int(left["horizon"]) != int(right["horizon"]):
            continue
        lcond, rcond = left["conditions"][0], right["conditions"][0]
        if lcond.get("scope", "ALL") != rcond.get("scope", "ALL"):
            continue
        if lcond["feature"] == rcond["feature"] and lcond["operator"] == rcond["operator"] and abs(float(lcond["threshold"]) - float(rcond["threshold"])) < 1e-12:
            continue
        pair_specs.append((lcond, rcond, int(left["horizon"])))
    for lcond, rcond, horizon in pair_specs:
        rule = [lcond, rcond]
        rows = _dynamic_rows(base_rows, alternatives, contexts_by_key, horizon, rule)
        train = _stats(base_rows, rows, splits["train"])
        selected = sum(1 for index, context in enumerate(train_contexts) if all((c.get("scope", "ALL") == "ALL" or symbol_order[index] == c["scope"]) and _condition_mask([context], c["feature"], c["operator"], float(c["threshold"]))[0] for c in rule))
        if selected >= 8:
            candidates.append({"horizon": horizon, "conditions": rule, "train": train, "selected_train": int(selected)})

    # Evaluate only rules selected from train; tune/lockbox remain untouched.
    candidates.sort(key=lambda item: (float(item["train"]["delta_net_bps"]), float(-item["train"]["delta_loss_bps"])), reverse=True)
    evaluated: list[dict[str, Any]] = []
    for candidate in candidates[: max(1, int(top) * 4)]:
        rows = _dynamic_rows(base_rows, alternatives, contexts_by_key, int(candidate["horizon"]), candidate["conditions"])
        stress_rows = _dynamic_rows(stress_base_rows, stress_alternatives, contexts_by_key, int(candidate["horizon"]), candidate["conditions"])
        exact = {name: _stats(base_rows, rows, span) for name, span in splits.items()}
        full_summary = _summary(rows)
        stress_summary = _summary(stress_rows)
        exact["full"] = {
            "summary": full_summary,
            "delta_net_bps": float(full_summary["net_return_bps"] - _summary(base_rows)["net_return_bps"]),
            "delta_loss_bps": float(full_summary["loss_bps_abs"] - _summary(base_rows)["loss_bps_abs"]),
        }
        stress_base_summary = _summary(stress_base_rows)
        exact["stress"] = {"summary": stress_summary, "delta_net_bps": float(stress_summary["net_return_bps"] - stress_base_summary["net_return_bps"]), "delta_loss_bps": float(stress_summary["loss_bps_abs"] - stress_base_summary["loss_bps_abs"])}
        evaluated.append({"horizon": candidate["horizon"], "conditions": candidate["conditions"], "selected_train": candidate["selected_train"], "train_selection": candidate["train"], "exact": exact})

    evaluated.sort(key=lambda item: float(item["exact"]["tune"]["delta_net_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_dynamic_horizon_search_v1",
        "report": "LONG_50K_DYNAMIC_HORIZON_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(source_path.relative_to(ROOT)).replace("\\", "/"), "declared_baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "contract": {"profile_id": _profile(4).profile_id, "signal_candle": "closed", "entry_latency_bars": 4, "base_horizon_bars": HORIZON_BARS, "extension_horizons": list(HORIZONS), "decision_checkpoint": "base_exit_bar_48_close", "non_overlap": True},
        "split": {"method": "baseline trade chronology", "fractions": {"train": 0.60, "tune": 0.20, "lockbox": 0.20}, "counts": {name: end - start for name, (start, end) in splits.items()}},
        "baseline": base_by_split,
        "search": {"feature_count": len(FEATURES), "condition_count": len(conditions), "candidate_count": len(candidates), "returned": len(evaluated), "thresholds_from": "train_only", "scope_mode": "per_symbol" if per_symbol else "pooled", "controls": "not_run"},
        "results": evaluated[: max(1, int(top))],
        "interpretation": "Conditional extension is exploratory. Full, tune, and lockbox deltas are evaluated on fixed canonical events with overlap blocking; no result is a promotion or shadow approval.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "split": report["split"], "baseline": report["baseline"], "results": report["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--per-symbol", action="store_true")
    args = parser.parse_args()
    report = run(save_path=Path(args.save), top=max(5, int(args.top)), per_symbol=bool(args.per_symbol))
    print("BASE", report["baseline"])
    for index, result in enumerate(report["results"][:20], start=1):
        tune = result["exact"]["tune"]["summary"]
        lock = result["exact"]["lockbox"]["summary"]
        print(index, "h=", result["horizon"], "conditions=", result["conditions"], "train_delta=", round(result["train_selection"]["delta_net_bps"], 2), "tune_delta=", round(result["exact"]["tune"]["delta_net_bps"], 2), "lock_delta=", round(result["exact"]["lockbox"]["delta_net_bps"], 2), "lock_net=", round(lock["net_return_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
