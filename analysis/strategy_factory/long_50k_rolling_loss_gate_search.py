# -*- coding: utf-8 -*-
"""Causal rolling loss-gate research for the frozen 50k LONG family.

This is deliberately a research-only diagnostic.  It asks a stricter question
than a full-sample loss screen: when a negative pocket is discovered using
only trades available *before* a chronological fold, does the same pocket
remove loss in the following fold?  Both signal-candle and entry-candle fields
are eligible because the latter are known at the actual next-open entry.

No future-path field is used to form a rule.  Exact replay is done from the
original signal masks after a shortlisted gate is applied, so removing a signal
cannot silently create a non-executable overlap result.
"""

from __future__ import annotations

import argparse
import itertools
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
from analysis.strategy_factory.long_50k_trade_autopsy import (  # noqa: E402
    SOURCE_REPORT,
    _choice_masks,
    _load_frames,
    _summary,
)
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _replay  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    SYMBOLS,
    _feature_arrays,
)


VERSION = "long_50k_rolling_loss_gate_search_v1"
CSV_DEFAULT = ROOT / "analysis/reports/long_50k_trade_autopsy_730d_20260828.csv"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_rolling_loss_gate_search_730d_20260828.json"

# Fields known no later than the entry candle.  Prices are omitted because a
# raw BTC/ETH/SOL price threshold is not cross-symbol portable.  Constant
# bookkeeping fields and the diagnostic future_path_* fields are excluded.
BASE_FEATURES = (
    "range", "ret24", "close_ema", "slope", "flow", "flow_z", "rvol",
    "peer", "relative", "oi6", "oi24", "funding_z", "shock", "atr_rank",
    "compression", "loc", "upper", "lower", "body", "return6", "return12",
)
PREFIXES = ("signal", "entry")
FEATURES = tuple(f"{prefix}_{name}" for prefix in PREFIXES for name in BASE_FEATURES) + ("signal_hour_utc",)
QUANTILES = (0.10, 0.20, 0.30, 0.70, 0.80, 0.90)
ENTRY_OFFSET = 5  # signal candle N -> next-open after latency=4, N+1+4


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _summary_values(values: pd.Series | np.ndarray) -> dict[str, Any]:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    pos = arr[arr > 0]
    neg = arr[arr < 0]
    return {
        "trade_count": int(len(arr)),
        "positive_trades": int(len(pos)),
        "negative_trades": int(len(neg)),
        "net_return_bps": float(arr.sum()) if len(arr) else 0.0,
        "loss_bps_abs": float(-neg.sum()) if len(neg) else 0.0,
        "gross_winner_bps": float(pos.sum()) if len(pos) else 0.0,
        "profit_factor": float(pos.sum() / abs(neg.sum())) if len(neg) else None,
        "worst_loss_bps": float(arr.min()) if len(arr) else None,
    }


def _condition_mask(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    values = pd.to_numeric(frame[spec["feature"]], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(values)
    threshold = float(spec["threshold"])
    if spec["operator"] == "ge":
        return finite & (values >= threshold)
    return finite & (values <= threshold)


def _candidate_key(candidate: dict[str, Any]) -> str:
    return canonical_hash({
        "scope": candidate["scope"],
        "mode": candidate["mode"],
        "conditions": [
            {"feature": x["feature"], "operator": x["operator"], "threshold": round(float(x["threshold"]), 12)}
            for x in candidate["conditions"]
        ],
    })


def _candidate_summary(data: pd.DataFrame, selected: np.ndarray) -> dict[str, Any]:
    values = pd.to_numeric(data.loc[selected, "net_return_bps"], errors="coerce").dropna()
    result = _summary_values(values)
    result["deep_loss_count"] = int((values <= -300.0).sum())
    return result


def _make_candidates(train: pd.DataFrame, *, max_candidates: int = 36) -> list[dict[str, Any]]:
    """Discover interpretable negative pockets without looking at the fold."""

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    groups = [("ALL", train)] + [(symbol, train[train["symbol"].eq(symbol)]) for symbol in SYMBOLS]
    for scope, group in groups:
        if len(group) < 25:
            continue
        conditions: list[tuple[dict[str, Any], np.ndarray, dict[str, Any]]] = []
        for feature in FEATURES:
            if feature not in group:
                continue
            vals = pd.to_numeric(group[feature], errors="coerce")
            clean = vals.dropna()
            if len(clean) < 20 or clean.nunique() < 4:
                continue
            for q in QUANTILES:
                threshold = float(clean.quantile(q))
                for operator in ("le", "ge"):
                    spec = {"feature": feature, "operator": operator, "threshold": threshold, "quantile": q}
                    selected = _condition_mask(group, spec)
                    summary = _candidate_summary(group, selected)
                    if summary["trade_count"] < 8 or summary["trade_count"] > len(group) - 5:
                        continue
                    conditions.append((spec, selected, summary))

        # Keep the train-negative pockets with the largest loss/winner
        # separation.  The held-out fold is not involved in this ranking.
        negative = [x for x in conditions if x[2]["net_return_bps"] < 0]
        negative.sort(key=lambda x: (-x[2]["loss_bps_abs"], -x[2]["deep_loss_count"], x[2]["trade_count"]))
        negative = negative[: max(24, int(max_candidates))]
        for spec, selected, summary in negative[: max_candidates]:
            candidate = {
                "scope": scope,
                "mode": "single",
                "conditions": [spec],
                "train": summary,
            }
            candidate["candidate_key"] = _candidate_key(candidate)
            if candidate["candidate_key"] not in seen:
                seen.add(candidate["candidate_key"])
                candidates.append(candidate)

        # Pairs must not require each leg to be negative in isolation.  A
        # mechanism-like gate such as OI expansion + upper-range location can
        # have two harmless/positive marginal legs but a negative intersection.
        # Keep a loss-heavy pool of *all* conditions, not just negative ones,
        # while bounding the pair count.
        pair_pool = sorted(
            conditions,
            key=lambda x: (-x[2]["loss_bps_abs"], -x[2]["deep_loss_count"], x[2]["trade_count"]),
        )[: min(60, len(conditions))]
        for left, right in itertools.combinations(pair_pool, 2):
            if left[0]["feature"] == right[0]["feature"]:
                continue
            selected = left[1] & right[1]
            summary = _candidate_summary(group, selected)
            if summary["trade_count"] < 8 or summary["trade_count"] > len(group) - 5 or summary["net_return_bps"] >= 0:
                continue
            candidate = {
                "scope": scope,
                "mode": "and",
                "conditions": [left[0], right[0]],
                "train": summary,
            }
            candidate["candidate_key"] = _candidate_key(candidate)
            if candidate["candidate_key"] not in seen:
                seen.add(candidate["candidate_key"])
                candidates.append(candidate)

    # Select only from train statistics; the later fold is held out.
    candidates.sort(key=lambda x: (-float(x["train"]["loss_bps_abs"]), -int(x["train"]["deep_loss_count"]), int(x["train"]["trade_count"])))
    return candidates[: max(1, int(max_candidates))]


def _build_arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        frame = frames[symbol]
        signal = dict(_feature_arrays(frame))
        close = pd.to_numeric(frame["close"], errors="coerce")
        signal.update({
            "return6": close.pct_change(6).to_numpy(dtype=float),
            "return12": close.pct_change(12).to_numpy(dtype=float),
            "hour_utc": np.asarray(pd.DatetimeIndex(frame.index).hour, dtype=float),
        })
        entry = {}
        for key, values in signal.items():
            shifted = np.full(len(values), np.nan, dtype=float)
            if len(values) > ENTRY_OFFSET:
                shifted[:-ENTRY_OFFSET] = np.asarray(values[ENTRY_OFFSET:], dtype=float)
            entry[key] = shifted
        arrays[symbol] = {**signal, **{f"entry_{key}": values for key, values in entry.items()}}
        # ``signal_*`` is implicit in the condition mapper; retain a direct
        # signal alias for clarity and avoid modifying the source arrays.
    return arrays


def _array_condition(arrays: dict[str, np.ndarray], spec: dict[str, Any]) -> np.ndarray:
    feature = str(spec["feature"])
    if feature.startswith("signal_"):
        key = feature.removeprefix("signal_")
    elif feature.startswith("entry_"):
        key = feature
    elif feature == "signal_hour_utc":
        key = "hour_utc"
    else:
        raise KeyError(feature)
    values = arrays.get(key)
    if values is None:
        raise KeyError(f"{feature} -> {key}")
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if spec["operator"] == "ge":
        return finite & (values >= float(spec["threshold"]))
    return finite & (values <= float(spec["threshold"]))


def _apply_candidate(masks: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], candidate: dict[str, Any]) -> None:
    scope = str(candidate["scope"])
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        parts = [_array_condition(arrays[symbol], spec) for spec in candidate["conditions"]]
        excluded = parts[0]
        for part in parts[1:]:
            excluded = excluded & part if candidate["mode"] == "and" else excluded | part
        masks[symbol] &= ~excluded


def _row_level_eval(data: pd.DataFrame, candidate: dict[str, Any], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    scope = candidate["scope"]
    scoped = data if scope == "ALL" else data[data["symbol"].eq(scope)]
    scoped = scoped[(scoped["signal_time"] >= start) & (scoped["signal_time"] < end)]
    if scoped.empty:
        return {"selected": _summary_values([]), "delta_net_bps": 0.0, "delta_loss_bps": 0.0}
    parts = []
    for spec in candidate["conditions"]:
        vals = pd.to_numeric(scoped[spec["feature"]], errors="coerce")
        parts.append((vals >= float(spec["threshold"])) if spec["operator"] == "ge" else (vals <= float(spec["threshold"])))
    selected = parts[0]
    for part in parts[1:]:
        selected = selected & part if candidate["mode"] == "and" else selected | part
    selected = selected.fillna(False)
    vals = scoped.loc[selected, "net_return_bps"]
    summary = _summary_values(vals)
    return {
        "selected": summary,
        "delta_net_bps": float(-summary["net_return_bps"]),
        "delta_loss_bps": float(-summary["loss_bps_abs"]),
    }


def _slice_rows(rows: list[dict[str, Any]], start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        ts = pd.Timestamp(row["signal_time"])
        if start <= ts < end:
            output.append(row)
    return output


def run(*, csv_path: Path = CSV_DEFAULT, save_path: Path = SAVE_DEFAULT, folds: int = 6, max_candidates: int = 36, exact_per_fold: int = 3) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    data = pd.read_csv(csv_path, parse_dates=["signal_time"]).sort_values("signal_time").reset_index(drop=True)
    data["net_return_bps"] = pd.to_numeric(data["net_return_bps"], errors="coerce")
    data = data.dropna(subset=["net_return_bps", "signal_time", "symbol"]).reset_index(drop=True)
    timestamps = data["signal_time"]
    boundaries = np.linspace(0, len(data), max(2, int(folds)) + 1, dtype=int)

    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    arrays = _build_arrays(frames)
    baseline_rows = _replay(frames, base_masks, "base")

    fold_results: list[dict[str, Any]] = []
    recurring: dict[str, dict[str, Any]] = {}
    for fold_index in range(1, len(boundaries) - 1):
        train_end = int(boundaries[fold_index])
        val_end = int(boundaries[fold_index + 1])
        train = data.iloc[:train_end].copy()
        validation = data.iloc[train_end:val_end].copy()
        start = pd.Timestamp(validation["signal_time"].min())
        end = pd.Timestamp(validation["signal_time"].max()) + pd.Timedelta(microseconds=1)
        candidates = _make_candidates(train, max_candidates=max_candidates)
        candidate_results: list[dict[str, Any]] = []
        for candidate in candidates:
            row_eval = _row_level_eval(data, candidate, start, end)
            result = {
                "candidate": candidate,
                "validation_row_level": row_eval,
            }
            key = candidate["candidate_key"]
            agg = recurring.setdefault(key, {"candidate": candidate, "folds": [], "row_oos_delta_net_bps": 0.0, "row_oos_delta_loss_bps": 0.0})
            agg["folds"].append(fold_index)
            agg["row_oos_delta_net_bps"] += row_eval["delta_net_bps"]
            agg["row_oos_delta_loss_bps"] += row_eval["delta_loss_bps"]
            candidate_results.append(result)

        # Exact replay is intentionally limited to the top train-ranked rules
        # per fold.  The fold itself remains untouched by candidate discovery.
        exact_results: list[dict[str, Any]] = []
        for result in candidates[: max(1, int(exact_per_fold))]:
            gated = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
            _apply_candidate(gated, arrays, result)
            exact_rows = _replay(frames, gated, "base")
            base_fold = _slice_rows(baseline_rows, start, end)
            gated_fold = _slice_rows(exact_rows, start, end)
            base_sum = _summary(base_fold)
            gate_sum = _summary(gated_fold)
            exact_results.append({
                "candidate": result,
                "validation_exact": gate_sum,
                "baseline_exact": base_sum,
                "delta_net_bps": float(gate_sum["net_return_bps"] - base_sum["net_return_bps"]),
                "delta_loss_bps": float(gate_sum["loss_bps_abs"] - base_sum["loss_bps_abs"]),
            })
        fold_results.append({
            "fold": fold_index,
            "train": {"start": pd.Timestamp(train["signal_time"].min()).isoformat(), "end": pd.Timestamp(train["signal_time"].max()).isoformat(), "count": len(train)},
            "validation": {"start": start.isoformat(), "end": end.isoformat(), "count": len(validation)},
            "candidate_count": len(candidates),
            "candidate_screen": candidate_results,
            "exact_top": exact_results,
        })

    recurring_list = sorted(
        recurring.values(),
        key=lambda x: (-float(x["row_oos_delta_net_bps"]), -float(x["row_oos_delta_loss_bps"]), -len(x["folds"])),
    )
    # Keep the JSON useful and reproducible; full fold screens remain in the
    # report, while the recurring index is compact.
    recurring_list = recurring_list[:50]
    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_ROLLING_LOSS_GATE_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "trade_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
            "source_report_hash": source.get("report_hash"),
        },
        "contract": {"entry_latency_bars": 4, "entry_offset_from_signal": ENTRY_OFFSET, "exit": "fixed_48", "feature_scope": "signal and entry candle only"},
        "folds": {"method": "expanding train, next chronological fold validation", "count": len(boundaries) - 2, "boundaries": [int(x) for x in boundaries]},
        "baseline": _summary(baseline_rows),
        "recurring_candidates": recurring_list,
        "fold_results": fold_results,
        "interpretation": "A positive row-level OOS delta is only a screen. Exact replay, controls, and independent confirmation remain required; no candidate is promoted or shadowed.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "folds": report["folds"], "baseline": report["baseline"], "recurring_candidates": report["recurring_candidates"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(CSV_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--max-candidates", type=int, default=36)
    parser.add_argument("--exact-per-fold", type=int, default=3)
    args = parser.parse_args()
    report = run(csv_path=Path(args.csv), save_path=Path(args.save), folds=max(3, int(args.folds)), max_candidates=max(8, int(args.max_candidates)), exact_per_fold=max(1, int(args.exact_per_fold)))
    print("BASE", report["baseline"])
    print("RECURRING")
    for item in report["recurring_candidates"][:20]:
        c = item["candidate"]
        print(item["folds"], c["scope"], c["mode"], [(x["feature"], x["operator"], round(float(x["threshold"]), 6)) for x in c["conditions"]], "oos_delta=", round(float(item["row_oos_delta_net_bps"]), 2), "oos_loss_delta=", round(float(item["row_oos_delta_loss_bps"]), 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
