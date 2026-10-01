# -*- coding: utf-8 -*-
"""Purged out-of-fold context ranker for long and short research.

Unlike the earlier rankers, score thresholds are calibrated from chronological
out-of-fold predictions inside the training segment.  A horizon-length purge
is applied before every validation block.  The final model is then refit on
the complete pre-lockbox segment and replayed through the canonical evaluator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
)
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = ("SIDEWAYS_LOWVOL", "TRANSITION", "HIGH_VOL_TREND")
HORIZONS = (48, 96, 144)
QUANTILES = (0.60, 0.70, 0.80, 0.90)
COST_BPS = 20.0
VERSION = "oof_context_ranker_v1"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    value = pd.DataFrame(index=frame.index)
    for name in BASE_FEATURES:
        value[name] = pd.to_numeric(frame.get(name, np.nan), errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    value["close_ema24_gap"] = close / pd.to_numeric(frame["ema24"], errors="coerce") - 1.0
    value["ema24_ema96_gap"] = pd.to_numeric(frame["ema24"], errors="coerce") / pd.to_numeric(frame["ema96"], errors="coerce") - 1.0
    value["range_ratio"] = value["range"] / value["range20_mean"].replace(0.0, np.nan)
    return value.replace([np.inf, -np.inf], np.nan)


def _target(frame: pd.DataFrame, horizon: int, side: str) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    close = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    signed = (close - entry) / entry * 10_000.0
    return (signed if side == "LONG" else -signed) - COST_BPS


def _stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(arr[arr > 0].sum())
    neg = float(-arr[arr < 0].sum())
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(arr.mean())}


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int, side: str) -> list[float]:
    out: list[float] = []
    for timestamp in events:
        i = int(frame.index.get_loc(timestamp))
        if i + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1]); close = float(frame["close"].iloc[i + int(horizon)])
        if not (np.isfinite(entry) and entry > 0 and np.isfinite(close)):
            continue
        signed = (close - entry) / entry * 10_000.0
        out.append((signed if side == "LONG" else -signed) - COST_BPS)
    return out


def _model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=180,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=8.0,
        random_state=20260907,
    )


def _profile(side: str, horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"oof_{side.lower()}_h{horizon}_closed_next_open_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = 730, lockbox_days: int = 219, random_runs: int = 10, folds: int = 4) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    tables = {symbol: frames[symbol].attrs["_contract_regime_table"] for symbol in SYMBOLS}
    feature_frames = {symbol: _features(frame) for symbol, frame in frames.items()}
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = end - pd.Timedelta(days=int(lockbox_days))
    results: list[dict[str, Any]] = []
    calibration: dict[str, Any] = {}
    for side in ("LONG", "SHORT"):
        for regime in REGIMES:
            for horizon in HORIZONS:
                rows: list[pd.DataFrame] = []
                regime_masks: dict[str, pd.Series] = {}
                for symbol, frame in frames.items():
                    regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                    target = _target(frame, horizon, side)
                    mask = regime_mask & (frame.index >= start) & (frame.index < split) & target.notna()
                    regime_masks[symbol] = regime_mask
                    chunk = feature_frames[symbol].loc[mask].copy()
                    chunk["timestamp"] = chunk.index
                    chunk["symbol"] = symbol
                    chunk["target"] = target.loc[mask].to_numpy(dtype=float)
                    rows.append(chunk.reset_index(drop=True))
                pooled = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
                if len(pooled) < 160:
                    continue
                pooled = pooled.sort_values("timestamp").reset_index(drop=True)
                timestamps = pd.DatetimeIndex(pooled["timestamp"].drop_duplicates().sort_values())
                if len(timestamps) < max(80, int(folds) * 20):
                    continue
                boundaries = np.linspace(0, len(timestamps), num=int(folds) + 1, dtype=int)
                oof_parts: list[pd.DataFrame] = []
                fold_audit: list[dict[str, Any]] = []
                feature_cols = list(feature_frames[SYMBOLS[0]].columns)
                for fold in range(1, len(boundaries) - 1):
                    val_start = timestamps[boundaries[fold]]
                    end_position = int(boundaries[fold + 1])
                    # The last validation block is half-open and therefore
                    # needs a sentinel just beyond the final timestamp.
                    val_end = (timestamps[end_position] if end_position < len(timestamps) else timestamps[-1] + pd.Timedelta(hours=1))
                    purge_start = val_start - pd.Timedelta(hours=int(horizon))
                    train_part = pooled[(pooled["timestamp"] >= start) & (pooled["timestamp"] < purge_start)]
                    valid_part = pooled[(pooled["timestamp"] >= val_start) & (pooled["timestamp"] < val_end)]
                    if len(train_part) < 100 or len(valid_part) < 10:
                        fold_audit.append({"fold": fold, "status": "SKIPPED", "train_rows": len(train_part), "validation_rows": len(valid_part), "purge_bars": horizon})
                        continue
                    medians = train_part[feature_cols].median().fillna(0.0)
                    model = _model()
                    model.fit(train_part[feature_cols].fillna(medians).fillna(0.0), train_part["target"].to_numpy(dtype=float))
                    valid_part = valid_part.copy()
                    valid_part["score"] = model.predict(valid_part[feature_cols].fillna(medians).fillna(0.0))
                    oof_parts.append(valid_part[["timestamp", "symbol", "target", "score"]])
                    fold_audit.append({"fold": fold, "status": "PASS", "train_rows": len(train_part), "validation_rows": len(valid_part), "purge_bars": horizon, "validation_start": val_start.isoformat(), "validation_end": val_end.isoformat()})
                if not oof_parts:
                    continue
                oof = pd.concat(oof_parts, ignore_index=True)
                score_cutoffs = {str(q): float(oof["score"].quantile(q)) for q in QUANTILES}
                choices: list[dict[str, Any]] = []
                for q in QUANTILES:
                    threshold = score_cutoffs[str(q)]
                    train_values: list[float] = []
                    for symbol, frame in frames.items():
                        # OOF scores are only used to calibrate the cutoff;
                        # replay uses the refit model below.
                        selected = oof[(oof["symbol"] == symbol) & (oof["score"] >= threshold)]
                        train_values.extend(selected["target"].astype(float).tolist())
                    choices.append({"quantile": float(q), "threshold": threshold, "oof": _stats(train_values), "oof_rows": int((oof["score"] >= threshold).sum())})
                eligible = [choice for choice in choices if int(choice["oof"]["trades"]) >= 20]
                chosen = max(eligible or choices, key=lambda item: float(item["oof"].get("net_bps") or -1e18))
                feature_cols = list(feature_frames[SYMBOLS[0]].columns)
                all_train = pooled
                medians = all_train[feature_cols].median().fillna(0.0)
                model = _model()
                model.fit(all_train[feature_cols].fillna(medians).fillna(0.0), all_train["target"].to_numpy(dtype=float))
                scores = {symbol: pd.Series(model.predict(feature_frames[symbol].fillna(medians).fillna(0.0)), index=frames[symbol].index, dtype=float) for symbol in SYMBOLS}
                signals: dict[str, pd.Series] = {}
                for symbol, frame in frames.items():
                    signals[symbol] = regime_masks[symbol] & (scores[symbol] >= float(chosen["threshold"])) & (frame.index >= start) & (frame.index < end)
                key = f"{side}:{regime}:H{horizon}"
                calibration[key] = {"chosen": {k: v for k, v in chosen.items() if k != "signals"}, "choices": choices, "folds": fold_audit, "oof_rows": len(oof), "purge_bars": horizon}
                spec = ExperimentSpec(
                    experiment_id=f"oof_context_{side.lower()}_{regime}_h{horizon}",
                    candidate_id="OOF_CONTEXT_RANKER",
                    candidate_version=VERSION,
                    sleeve="regime_long_short_research",
                    side=side,
                    timeframe="1h",
                    regime_id=regime,
                    symbols=SYMBOLS,
                    execution_profile=_profile(side, horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=canonical_hash({symbol: {"rows": len(frames[symbol]), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS}),
                    context_snapshot_id=canonical_hash({"features": feature_cols, "model": "hgb", "calibration": "purged_oof"}),
                    recent_days=120,
                    holdout_days=int(lockbox_days),
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260907,
                    base_latency_bars=0,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {"family": "purged_oof_context_ranker", "side": side, "regime": regime, "horizon_bars": horizon, "selection": "purged_chronological_oof_score_quantile_then_refit", "quantile": chosen["quantile"], "target_bps": 70_000.0, "target_is_not_acceptance_gate": True}
                results.append(result)
    return {"schema_version": VERSION, "report": "PURGED_OOF_CONTEXT_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "LONG_AND_SHORT", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "lockbox_days": int(lockbox_days), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "folds": int(folds), "purge": "horizon_bars", "quantiles": list(QUANTILES), "selection": "train_only_purged_oof", "no_promotion": True}, "calibration": calibration, "canonical_validation": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--lockbox-days", type=int, default=219)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--save", default="analysis/reports/regime_mechanism_ls_730d_219d_v1_oof_context_ranker.json")
    args = parser.parse_args()
    report = _jsonable(run(scope_days=max(180, args.scope_days), lockbox_days=max(1, args.lockbox_days), random_runs=max(10, args.random_runs), folds=max(3, args.folds)))
    report["report_hash"] = canonical_hash(report)
    path = ROOT / args.save
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for result in report["canonical_validation"]:
        pooled = result.get("pooled", {}); meta = result.get("mechanism_research", {})
        print(meta.get("side"), meta.get("regime"), meta.get("horizon_bars"), "full", round(float(pooled.get("full", {}).get("net_return_bps") or 0.0), 1), "lock", round(float(pooled.get("holdout", {}).get("net_return_bps") or 0.0), 1), result.get("status"))
    print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
