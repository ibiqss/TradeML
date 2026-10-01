# -*- coding: utf-8 -*-
"""Cross-sectional context ranker probe (research-only).

This is a deliberately bounded mechanism: a regime-pooled HGB model predicts
directional forward return, then a signal is admitted only when the symbol is
also among the strongest predicted symbols at that closed candle.  The
thresholds are selected on the pre-lockbox segment only; the canonical replay
is the source of all reported PnL.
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
SCORE_QUANTILES = (0.60, 0.70, 0.80, 0.90)
RANK_FLOORS = (0.34, 0.67, 1.00)
COST_BPS = 20.0
VERSION = "cross_sectional_context_ranker_v1"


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
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(array[array > 0].sum())
    neg = float(-array[array < 0].sum())
    return {"trades": int(len(array)), "net_bps": float(array.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(array.mean())}


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int, side: str) -> list[float]:
    values: list[float] = []
    for timestamp in events:
        index = int(frame.index.get_loc(timestamp))
        if index + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[index + 1])
        close = float(frame["close"].iloc[index + int(horizon)])
        if not (np.isfinite(entry) and entry > 0 and np.isfinite(close)):
            continue
        signed = (close - entry) / entry * 10_000.0
        values.append((signed if side == "LONG" else -signed) - COST_BPS)
    return values


def _profile(side: str, horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"cross_sectional_{side.lower()}_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = 730, lockbox_days: int = 219, random_runs: int = 10) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    tables = {symbol: frames[symbol].attrs["_contract_regime_table"] for symbol in SYMBOLS}
    feature_frames = {symbol: _features(frame) for symbol, frame in frames.items()}
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = end - pd.Timedelta(days=int(lockbox_days))
    results: list[dict[str, Any]] = []
    selections: dict[str, Any] = {}

    for side in ("LONG", "SHORT"):
        for regime in REGIMES:
            for horizon in HORIZONS:
                train_x: list[pd.DataFrame] = []
                train_y: list[pd.Series] = []
                regime_masks: dict[str, pd.Series] = {}
                for symbol, frame in frames.items():
                    regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                    target = _target(frame, horizon, side)
                    train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & target.notna()
                    regime_masks[symbol] = regime_mask
                    train_x.append(feature_frames[symbol].loc[train_mask])
                    train_y.append(target.loc[train_mask])
                pooled_x = pd.concat(train_x, ignore_index=True) if train_x else pd.DataFrame()
                pooled_y = pd.concat(train_y, ignore_index=True) if train_y else pd.Series(dtype=float)
                if len(pooled_x) < 120:
                    continue
                medians = pooled_x.median().fillna(0.0)
                model = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=8.0, random_state=20260907)
                model.fit(pooled_x.fillna(medians).fillna(0.0), pooled_y.to_numpy(dtype=float))
                scores = {symbol: pd.Series(model.predict(feature_frames[symbol].fillna(medians).fillna(0.0)), index=frames[symbol].index, dtype=float) for symbol in SYMBOLS}
                score_train = pd.concat([scores[symbol].loc[(frames[symbol].index >= start) & (frames[symbol].index < split) & regime_masks[symbol]] for symbol in SYMBOLS], ignore_index=True)
                cells: list[dict[str, Any]] = []
                for quantile in SCORE_QUANTILES:
                    threshold = float(score_train.quantile(quantile))
                    for rank_floor in RANK_FLOORS:
                        signals: dict[str, pd.Series] = {}
                        train_values: list[float] = []
                        for symbol, frame in frames.items():
                            # Cross-sectional rank is causal: only scores from
                            # this candle and symbols with the same regime are
                            # considered.
                            score_table = pd.concat([scores[s].rename(s) for s in SYMBOLS], axis=1)
                            regime_table = pd.concat([regime_masks[s].rename(s) for s in SYMBOLS], axis=1)
                            ranks = score_table.where(regime_table).rank(axis=1, pct=True, ascending=True)[symbol].reindex(frame.index)
                            signal = regime_masks[symbol] & (scores[symbol] >= threshold) & (ranks >= rank_floor) & (frame.index >= start) & (frame.index < end)
                            signals[symbol] = signal
                            train_values.extend(_values(frame, [event for event in _events(frame, signal, horizon, start, end) if event < split], horizon, side))
                        cells.append({"quantile": float(quantile), "rank_floor": float(rank_floor), "threshold": threshold, "train": _stats(train_values), "signals": signals})
                eligible = [cell for cell in cells if cell["train"]["trades"] >= 20]
                chosen = max(eligible or cells, key=lambda cell: float(cell["train"].get("net_bps") or -1e18))
                key = f"{side}:{regime}:H{horizon}"
                selections[key] = {key2: value for key2, value in chosen.items() if key2 != "signals"}
                signals = chosen["signals"]
                spec = ExperimentSpec(
                    experiment_id=f"cross_sectional_{side.lower()}_{regime}_h{horizon}",
                    candidate_id="CROSS_SECTIONAL_CONTEXT_RANKER",
                    candidate_version=VERSION,
                    sleeve="regime_long_short_research",
                    side=side,
                    timeframe="1h",
                    regime_id=regime,
                    symbols=SYMBOLS,
                    execution_profile=_profile(side, horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=canonical_hash({symbol: {"rows": len(frames[symbol]), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS}),
                    context_snapshot_id=canonical_hash({"features": list(feature_frames[SYMBOLS[0]].columns), "rank": "cross_sectional_same_candle"}),
                    recent_days=120,
                    holdout_days=int(lockbox_days),
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260907,
                    base_latency_bars=0,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {"family": "cross_sectional_context_ranker", "side": side, "regime": regime, "horizon_bars": horizon, "selection": "train_only_pooled_hgb_score_quantile_plus_same_candle_rank", "score_quantile": chosen["quantile"], "rank_floor": chosen["rank_floor"], "target_bps": 70_000.0, "target_is_not_acceptance_gate": True}
                results.append(result)
    return {"schema_version": VERSION, "report": "CROSS_SECTIONAL_CONTEXT_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "LONG_AND_SHORT", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "lockbox_days": int(lockbox_days), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "score_quantiles": list(SCORE_QUANTILES), "rank_floors": list(RANK_FLOORS), "selection": "train_only", "no_promotion": True}, "selections": selections, "canonical_validation": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--lockbox-days", type=int, default=219)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--save", default="analysis/reports/regime_mechanism_ls_730d_219d_v1_cross_sectional_ranker.json")
    args = parser.parse_args()
    report = _jsonable(run(scope_days=max(180, args.scope_days), lockbox_days=max(1, args.lockbox_days), random_runs=max(10, args.random_runs)))
    report["report_hash"] = canonical_hash(report)
    path = ROOT / args.save
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for result in report["canonical_validation"]:
        pooled = result.get("pooled", {})
        meta = result.get("mechanism_research", {})
        print(meta.get("side"), meta.get("regime"), meta.get("horizon_bars"), "full", round(float(pooled.get("full", {}).get("net_return_bps") or 0.0), 1), "lock", round(float(pooled.get("holdout", {}).get("net_return_bps") or 0.0), 1), result.get("status"))
    print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
