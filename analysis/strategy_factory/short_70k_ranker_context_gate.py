# -*- coding: utf-8 -*-
"""Causal short ranker with a small pre-registered context gate catalog.

The ranker score, quantile and one orthogonal market-context gate are all
selected on the train segment per symbol.  The complete three-coin signal is
then replayed through the canonical evaluator.  This is deliberately a
bounded research experiment: it does not create candidates, bundles or live
configuration and does not inspect holdout/recent returns during selection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import (  # noqa: E402
    BASE_FEATURES,
    HORIZONS,
    QUANTILES,
    SYMBOLS,
    _features,
    _scope,
    _target,
    _train_model,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = SHORT_ACTIVE_REGIMES
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
COST_BPS = 20.0

# These are deliberately few, directional context hypotheses.  The threshold
# itself is a train quantile; no full-sample threshold is fitted.
GATE_CATALOG = (
    ("none", None, None),
    ("rvol20_ge", "rvol20", "ge"),
    ("range_ratio_ge", "range_ratio", "ge"),
    ("range_position48_ge", "range_position48", "ge"),
    ("flow_z48_le", "flow_z48", "le"),
    ("funding_z_48_ge", "funding_z_48", "ge"),
    ("oi_pct_6_ge", "oi_pct_6", "ge"),
    ("z48_ge", "z48", "ge"),
    ("relative_strength_24_ge", "relative_strength_24", "ge"),
)
GATE_QUANTILES = (0.20, 0.40, 0.60, 0.80)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    marker = pd.Series(False, index=frame.index)
    positions = np.flatnonzero(mask.to_numpy())
    last = len(frame) - int(horizon) - 1
    valid = [int(position) for position in positions if int(position) <= last]
    if not valid:
        return []
    marker.iloc[valid] = True
    return list(non_overlapping_event_index(frame, marker, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    values: list[float] = []
    for timestamp in events:
        position = int(frame.index.get_loc(timestamp))
        if position + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[position + 1])
        exit_price = float(frame["close"].iloc[position + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            values.append((entry - exit_price) / entry * 10_000.0 - COST_BPS)
    return values


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_ranker_context_gate_h{int(horizon)}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _select(frame: pd.DataFrame, regime_mask: pd.Series, x: pd.DataFrame, *, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any] | None:
    y = _target(frame, horizon)
    train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
    try:
        _, scores, _ = _train_model(x, y, train_mask)
    except ValueError:
        return None
    options: list[dict[str, Any]] = []
    for quantile in QUANTILES:
        score_threshold = float(scores.loc[train_mask].quantile(quantile))
        score_signal = regime_mask & (scores >= score_threshold) & (frame.index >= start) & (frame.index < end)
        for gate_name, column, direction in GATE_CATALOG:
            if column is None:
                gate_threshold = None
                gate_signal = pd.Series(True, index=frame.index)
            else:
                if column not in x.columns:
                    continue
                gate_values = pd.to_numeric(x[column], errors="coerce")
                finite_train = gate_values.loc[train_mask].dropna()
                if len(finite_train) < 20:
                    continue
                for gate_quantile in GATE_QUANTILES:
                    threshold = float(finite_train.quantile(gate_quantile))
                    gate_signal = gate_values >= threshold if direction == "ge" else gate_values <= threshold
                    signal = score_signal & gate_signal.fillna(False)
                    events = _events(frame, signal, horizon, start, end)
                    train_events = [event for event in events if event < split]
                    values = _values(frame, train_events, horizon)
                    options.append({"quantile": float(quantile), "score_threshold": score_threshold, "gate": gate_name, "gate_column": column, "gate_direction": direction, "gate_quantile": float(gate_quantile), "gate_threshold": threshold, "train": summarize_rows([{"net_return_bps": value} for value in values])})
                continue
            events = _events(frame, score_signal & gate_signal, horizon, start, end)
            train_events = [event for event in events if event < split]
            values = _values(frame, train_events, horizon)
            options.append({"quantile": float(quantile), "score_threshold": score_threshold, "gate": gate_name, "gate_column": column, "gate_direction": direction, "gate_quantile": None, "gate_threshold": gate_threshold, "train": summarize_rows([{"net_return_bps": value} for value in values])})
    eligible = [item for item in options if int(item["train"]["trade_count"]) >= 20]
    return max(eligible, key=lambda item: float(item["train"].get("net_return_bps") or -1e18)) if eligible else None


def _build_signal(frame: pd.DataFrame, regime_mask: pd.Series, x: pd.DataFrame, choice: dict[str, Any], *, start: pd.Timestamp, end: pd.Timestamp, horizon: int) -> pd.Series:
    y = _target(frame, horizon)
    train_mask = regime_mask & (frame.index >= start) & (frame.index < end) & y.notna()
    # Refit on the declared training segment only; the selected threshold is
    # immutable evidence from _select and is never recalibrated on holdout.
    _, scores, _ = _train_model(x, y, train_mask & (frame.index < start + (end - start) * 0.70))
    signal = regime_mask & (scores >= float(choice["score_threshold"])) & (frame.index >= start) & (frame.index < end)
    column = choice.get("gate_column")
    if column:
        values = pd.to_numeric(x[column], errors="coerce")
        threshold = float(choice["gate_threshold"])
        signal &= (values >= threshold if choice.get("gate_direction") == "ge" else values <= threshold).fillna(False)
    return signal.fillna(False).astype(bool)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 1000) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    validations: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}
    for regime in REGIMES:
        selected[regime] = {}
        for horizon in HORIZONS:
            choices: dict[str, dict[str, Any]] = {}
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                x = _features(frame)
                choice = _select(frame, mask, x, horizon=horizon, start=start, split=split, end=end)
                if not choice:
                    continue
                choices[symbol] = choice
                signals[symbol] = _build_signal(frame, mask, x, choice, start=start, end=end, horizon=horizon)
            if len(choices) != len(SYMBOLS):
                continue
            selected[regime][str(horizon)] = {symbol: {key: value for key, value in choice.items() if key != "train"} | {"train_net_bps": choice["train"].get("net_return_bps"), "train_trades": choice["train"].get("trade_count")} for symbol, choice in choices.items()}
            spec = ExperimentSpec(
                experiment_id=f"short_70k_ranker_context_gate_{regime}_{horizon}",
                candidate_id="SHORT_70K_RANKER_CONTEXT_GATE",
                candidate_version="short_70k_ranker_context_gate_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=regime,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()}),
                context_snapshot_id=canonical_hash({"features": list(BASE_FEATURES), "gate_catalog": [item[0] for item in GATE_CATALOG]}),
                recent_days=120,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
                random_seed=20260901,
                base_latency_bars=0,
                latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_ml_ranker_context_gate", "regime": regime, "horizon_bars": int(horizon), "selected_by_symbol": {symbol: {key: value for key, value in choice.items() if key != "train"} for symbol, choice in choices.items()}, "selection": "train_only_score_quantile_plus_one_preregistered_context_gate", "features": list(BASE_FEATURES) + ["close_ema24_gap", "ema24_ema96_gap", "range_ratio"], "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
            validations.append(result)
    return {"schema_version": "short_70k_ranker_context_gate_v1", "report": "SHORT_70K_RANKER_CONTEXT_GATE", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "gates": [item[0] for item in GATE_CATALOG], "gate_quantiles": list(GATE_QUANTILES), "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "selection": "train_only", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(item.get("status"), item.get("mechanism_research", {}).get("regime"), item.get("mechanism_research", {}).get("horizon_bars")) for item in validations]})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--save", default="analysis/reports/short_70k_ranker_context_gate_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for item in report["canonical_validation"]:
        full = item.get("pooled", {}).get("full", {}); meta = item["mechanism_research"]
        print(meta["regime"], meta["horizon_bars"], full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), round(float(item.get("pooled", {}).get("recent_120d", {}).get("net_return_bps") or 0.0), 1), round(float(item.get("pooled", {}).get("holdout", {}).get("net_return_bps") or 0.0), 1), item.get("status"), item.get("hard_failures"))


if __name__ == "__main__":
    main()
