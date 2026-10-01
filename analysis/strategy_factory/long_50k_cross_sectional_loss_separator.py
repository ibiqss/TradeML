# -*- coding: utf-8 -*-
"""Research-only cross-sectional loss separator for the frozen LONG family.

The original loss screens use only the symbol's own signal candle.  This lab
adds a small, causal breadth layer (the other symbols' return/slope/OI/flow at
the same closed candle) and looks for negative pockets that can be excluded
without changing the execution contract.  Thresholds are learned on the
chronological development slice; every shortlisted rule is replayed from the
raw masks so removing a signal cannot silently expose an overlapping trade.

This file is deliberately diagnostic.  It never writes a candidate, shadow
bundle, active config or live state.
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
from analysis.strategy_factory.long_50k_loss_separator_deep_search import _replay_candidate  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS, _feature_arrays  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_cross_sectional_loss_separator_730d_20260829.json"
QUANTILES = (0.10, 0.20, 0.30, 0.70, 0.80, 0.90)


def _arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    """Build local and same-timestamp breadth arrays for each symbol."""
    local: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        x = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        x["return6"] = close.pct_change(6).to_numpy(dtype=float)
        x["return12"] = close.pct_change(12).to_numpy(dtype=float)
        local[symbol] = x

    # All three hourly loaders use UTC indexes.  Reindexing keeps the join
    # causal and makes missing context an explicit NaN rather than a forward
    # fill.
    common = pd.DatetimeIndex(frames[SYMBOLS[0]].index)
    for symbol in SYMBOLS[1:]:
        common = common.intersection(pd.DatetimeIndex(frames[symbol].index))
    cross_specs = {
        "return6": "ret6",
        "slope": "slope",
        "oi6": "oi6",
        "flow": "flow",
        "shock": "shock",
        "loc": "loc",
    }
    for symbol in SYMBOLS:
        idx = pd.DatetimeIndex(frames[symbol].index)
        out = local[symbol]
        for source_key, suffix in cross_specs.items():
            matrix = []
            for peer in SYMBOLS:
                values = local[peer][source_key] if source_key in local[peer] else np.full(len(frames[peer]), np.nan)
                series = pd.Series(values, index=pd.DatetimeIndex(frames[peer].index)).reindex(idx)
                matrix.append(series.to_numpy(dtype=float))
            matrix_np = np.asarray(matrix, dtype=float)
            finite = np.isfinite(matrix_np)
            count = finite.sum(axis=0)
            safe = np.where(finite, matrix_np, np.nan)
            out[f"breadth_{suffix}_mean"] = np.nanmean(safe, axis=0)
            out[f"breadth_{suffix}_min"] = np.nanmin(safe, axis=0)
            out[f"breadth_{suffix}_max"] = np.nanmax(safe, axis=0)
            out[f"breadth_{suffix}_neg_count"] = np.where(count, np.nansum(safe < 0.0, axis=0), np.nan)
            # A symbol's own value is removed from the peer mean.  This gives
            # the model an explicit cross-asset confirmation feature.
            own = matrix_np[SYMBOLS.index(symbol)]
            own_finite = np.isfinite(own)
            peer_sum = np.nansum(np.where(finite, matrix_np, np.nan), axis=0) - np.where(own_finite, own, 0.0)
            peer_count = finite.sum(axis=0) - own_finite.astype(int)
            out[f"peer_{suffix}_mean"] = np.where(peer_count > 0, peer_sum / peer_count, np.nan)
        # Use the canonical names below in the condition grid.  ``ret6`` is
        # intentionally kept short so it is easy to read in the report.
        out["breadth_ret6_mean"] = out.pop("breadth_ret6_mean")
    return local


FEATURES = (
    "breadth_ret6_mean", "breadth_ret6_min", "breadth_ret6_max", "breadth_ret6_neg_count", "peer_ret6_mean",
    "breadth_slope_mean", "breadth_slope_min", "breadth_slope_max", "breadth_slope_neg_count", "peer_slope_mean",
    "breadth_oi6_mean", "breadth_oi6_min", "breadth_oi6_max", "breadth_oi6_neg_count", "peer_oi6_mean",
    "breadth_flow_mean", "breadth_flow_min", "breadth_flow_max", "breadth_flow_neg_count", "peer_flow_mean",
    "breadth_shock_mean", "breadth_shock_min", "breadth_shock_max", "breadth_loc_mean", "breadth_loc_min",
)


def _condition(values: pd.Series, operator: str, threshold: float) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    return values.le(threshold) if operator == "le" else values.ge(threshold)


def _stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    pos, neg = values[values > 0], values[values < 0]
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(pos)),
        "negative_trades": int(len(neg)),
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "gross_winner_bps": float(pos.sum()) if len(pos) else 0.0,
        "gross_loser_bps": float(neg.sum()) if len(neg) else 0.0,
        "loss_bps_abs": float(-neg.sum()) if len(neg) else 0.0,
        "profit_factor": float(pos.sum() / -neg.sum()) if len(neg) else None,
    }


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _make_feature_frame(rows: list[dict[str, Any]], arrays: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in rows:
        symbol = str(row["symbol"])
        idx = int(row["signal_index"])
        values = arrays[symbol]
        record = {"symbol": symbol, "signal_time": row["signal_time"], "signal_index": idx, "net_return_bps": float(row.get("net_return_bps", 0.0))}
        for feature in FEATURES:
            value = values.get(feature, np.full(len(values["range"]), np.nan))[idx]
            record[feature] = float(value) if np.isfinite(value) else np.nan
        records.append(record)
    return pd.DataFrame(records).sort_values("signal_time").reset_index(drop=True)


def _candidate_key(scope: str, mode: str, conditions: list[dict[str, Any]]) -> str:
    return canonical_hash({"scope": scope, "mode": mode, "conditions": conditions})


def _discover(data: pd.DataFrame, max_candidates: int) -> list[dict[str, Any]]:
    """Find development-only negative pockets and interpretable pairs."""
    ordered = data.sort_values("signal_time").reset_index(drop=True)
    train = ordered.iloc[: max(1, int(len(ordered) * 0.50))]
    candidates: list[dict[str, Any]] = []
    for scope in ("ALL", *SYMBOLS):
        group = train if scope == "ALL" else train[train["symbol"] == scope]
        if len(group) < 25:
            continue
        values = pd.to_numeric(group["net_return_bps"], errors="coerce").to_numpy(dtype=float)
        rows: list[tuple[dict[str, Any], pd.Series, float, float]] = []
        for feature in FEATURES:
            clean = pd.to_numeric(group[feature], errors="coerce").dropna()
            if len(clean) < 20 or clean.nunique() < 4:
                continue
            for q in QUANTILES:
                threshold = float(clean.quantile(q))
                for operator in ("le", "ge"):
                    spec = {"feature": f"signal_{feature}", "operator": operator, "threshold": threshold, "quantile": q}
                    mask = _condition(group[feature], operator, threshold).fillna(False).to_numpy(dtype=bool)
                    selected = values[mask]
                    if len(selected) < 8 or len(selected) > len(values) - 5:
                        continue
                    net = float(selected.sum())
                    if net >= 0:
                        continue
                    loss = float(-selected[selected < 0].sum())
                    win = float(selected[selected > 0].sum())
                    rows.append((spec, mask, loss, win))
        rows.sort(key=lambda item: (-(item[2] + item[0].get("threshold", 0.0) * 0.0), item[3]))
        rows = rows[:80]
        for spec, mask, loss, win in rows:
            item = {"scope": scope, "mode": "single", "conditions": [spec], "loss_saved_bps": loss, "winner_cost_bps": win}
            item["candidate_key"] = _candidate_key(scope, "single", [spec])
            candidates.append(item)
        # Pairing the tail-heavy conditions is enough for a bounded screen.
        for left, right in itertools.combinations(rows[:45], 2):
            if left[0]["feature"] == right[0]["feature"]:
                continue
            for mode, mask in (("and", left[1] & right[1]), ("or", left[1] | right[1])):
                selected = values[mask]
                if len(selected) < 8 or len(selected) > len(values) - 5:
                    continue
                net = float(selected.sum())
                if net >= 0:
                    continue
                loss = float(-selected[selected < 0].sum())
                win = float(selected[selected > 0].sum())
                cond = [left[0], right[0]]
                candidates.append({"scope": scope, "mode": mode, "conditions": cond, "loss_saved_bps": loss, "winner_cost_bps": win, "candidate_key": _candidate_key(scope, mode, cond)})
    unique = {item["candidate_key"]: item for item in candidates}
    return sorted(unique.values(), key=lambda item: (float(item["loss_saved_bps"]) - float(item["winner_cost_bps"]), float(item["loss_saved_bps"])), reverse=True)[: max(1, int(max_candidates))]


def run(*, save_path: Path = SAVE_DEFAULT, max_candidates: int = 120) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    no_gate = {"scope": "ALL", "mode": "single", "conditions": [{"feature": "signal_oi24", "operator": "ge", "threshold": float("inf")}]}
    base_rows = _replay_candidate(frames, base_masks, no_gate, arrays, scenario="base")
    base_rows.sort(key=lambda row: str(row["signal_time"]))
    data = _make_feature_frame(base_rows, arrays)
    candidates = _discover(data, max_candidates=max_candidates)
    end = max(pd.Timestamp(row["signal_time"]) for row in base_rows)
    ordered_times = pd.to_datetime(data["signal_time"], utc=True)
    train_cut = ordered_times.iloc[int(len(data) * 0.50)]
    tune_cut = ordered_times.iloc[int(len(data) * 0.70)]
    def split(rows: list[dict[str, Any]], start: pd.Timestamp, stop: pd.Timestamp | None = None) -> list[dict[str, Any]]:
        return [row for row in rows if pd.Timestamp(row["signal_time"]) >= start and (stop is None or pd.Timestamp(row["signal_time"]) < stop)]
    baseline = {"full": _summary(base_rows), "train": _summary(split(base_rows, ordered_times.min(), train_cut)), "tune": _summary(split(base_rows, train_cut, tune_cut)), "lockbox": _summary(split(base_rows, tune_cut))}
    results: list[dict[str, Any]] = []
    for candidate in candidates:
        rows = _replay_candidate(frames, base_masks, candidate, arrays, scenario="base")
        rows.sort(key=lambda row: str(row["signal_time"]))
        train = _summary(split(rows, ordered_times.min(), train_cut))
        tune = _summary(split(rows, train_cut, tune_cut))
        lock = _summary(split(rows, tune_cut))
        full = _summary(rows)
        results.append({"candidate": candidate, "full": full, "recent_120d": _summary(_period(rows, end, 120)), "holdout_219d": _summary(_period(rows, end, 219)), "train": train, "tune": tune, "lockbox": lock, "delta": {"train_net_bps": train["net_return_bps"] - baseline["train"]["net_return_bps"], "tune_net_bps": tune["net_return_bps"] - baseline["tune"]["net_return_bps"], "lockbox_net_bps": lock["net_return_bps"] - baseline["lockbox"]["net_return_bps"], "full_net_bps": full["net_return_bps"] - baseline["full"]["net_return_bps"], "full_loss_bps": full["loss_bps_abs"] - baseline["full"]["loss_bps_abs"]}})
    results.sort(key=lambda item: (float(item["delta"]["tune_net_bps"]), float(item["delta"]["train_net_bps"])), reverse=True)
    report = {"schema_version": "long_50k_cross_sectional_loss_separator_v1", "report": "LONG_50K_CROSS_SECTIONAL_LOSS_SEPARATOR", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": {"baseline": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")}, "contract": {"signal_candle": "closed", "entry_latency_bars": 4, "horizon_bars": 48, "features": list(FEATURES), "selection": "50% development negative pockets; tune ranking; lockbox untouched"}, "baseline": baseline, "search": {"candidate_count": len(candidates), "replayed_count": len(results), "quantiles": QUANTILES}, "results": results, "interpretation": "Cross-sectional breadth is causal context only. Results are a screen and require fresh chronological validation plus all controls; no candidate or shadow state is modified."}
    report["report_hash"] = canonical_hash({"source": report["source"], "baseline": baseline, "results": results})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--max-candidates", type=int, default=120)
    args = parser.parse_args()
    report = run(save_path=Path(args.save), max_candidates=max(20, int(args.max_candidates)))
    print("BASE", report["baseline"]["full"])
    for item in report["results"][:20]:
        c = item["candidate"]
        print(c["scope"], c["mode"], [(x["feature"], x["operator"], round(float(x["threshold"]), 5)) for x in c["conditions"]], "full", round(item["full"]["net_return_bps"], 2), "tune", round(item["delta"]["tune_net_bps"], 2), "lock", round(item["delta"]["lockbox_net_bps"], 2), "loss", round(item["delta"]["full_loss_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
