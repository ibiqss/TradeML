# -*- coding: utf-8 -*-
"""Regime-aware SHORT ranker with causal context normalization.

The ordinary ranker learned absolute feature levels from an older market
distribution.  This bounded experiment converts only unstable context fields
to trailing percentiles (closed candles only), so a low-volatility/down-drift
episode is compared with its own recent context rather than with 2024--25
levels.  Thresholds and model selection still use train only.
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
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import (  # noqa: E402
    BASE_FEATURES,
    QUANTILES,
    SYMBOLS,
    _features,
    _scope,
    _target,
    _train_model,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES)
HORIZONS = (48, 96)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
ROLLING_WINDOW = 240
ROLLING_MIN_PERIODS = 120
ADAPTIVE_CONTEXT = (
    "atr_pct", "atr_rank_240", "shock_ratio", "flow_z48", "z48", "oi_pct_6",
    "oi_pct_24", "funding_z_48", "relative_strength_24", "peer_basket_return_24",
    "large_delta_ratio_50k", "large_sell_p95_240", "return24", "rvol20", "range",
)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_adaptive_context_h{int(horizon)}_v1",
        timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _adaptive_features(frame: pd.DataFrame) -> pd.DataFrame:
    value = _features(frame)
    for column in ADAPTIVE_CONTEXT:
        if column not in value.columns:
            continue
        series = pd.to_numeric(value[column], errors="coerce")
        # Rolling rank is causal: the current closed candle is ranked only
        # against itself and preceding candles.  It removes stale absolute
        # scale assumptions without looking into the validation window.
        value[column] = series.rolling(ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).rank(pct=True)
    return value.replace([np.inf, -np.inf], np.nan)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _select(frame: pd.DataFrame, x: pd.DataFrame, regime_mask: pd.Series, *, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, dict[str, Any]]:
    y = _target(frame, horizon)
    train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
    _, scores, medians = _train_model(x, y, train_mask)
    options: list[dict[str, Any]] = []
    for quantile in QUANTILES:
        threshold = float(scores.loc[train_mask].quantile(quantile))
        signal = regime_mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
        events = _events(frame, signal, horizon, start, split)
        vals: list[float] = []
        for ts in events:
            position = int(frame.index.get_loc(ts)); entry = float(frame["open"].iloc[position + 1]); close = float(frame["close"].iloc[position + horizon])
            if np.isfinite(entry) and entry > 0 and np.isfinite(close):
                vals.append((entry - close) / entry * 10_000.0 - 20.0)
        positive = float(sum(v for v in vals if v > 0)); negative = float(-sum(v for v in vals if v < 0))
        options.append({"quantile": float(quantile), "threshold": threshold, "train_trades": len(vals), "train_net_bps": float(sum(vals)), "train_pf": float(positive / negative) if negative else None})
    eligible = [item for item in options if item["train_trades"] >= 20]
    choice = max(eligible or options, key=lambda item: item["train_net_bps"])
    signal = regime_mask & (scores >= float(choice["threshold"])) & (frame.index >= start) & (frame.index < end)
    return signal.fillna(False).astype(bool), {"selected": choice, "medians": medians, "rolling_window": ROLLING_WINDOW, "rolling_min_periods": ROLLING_MIN_PERIODS}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 1000) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    validations: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}
    for regime in REGIMES:
        selected[regime] = {}
        for horizon in HORIZONS:
            signals: dict[str, pd.Series] = {}
            choices: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                signal, meta = _select(frame, _adaptive_features(frame), mask, horizon=horizon, start=start, split=split, end=end)
                signals[symbol] = signal; choices[symbol] = meta
            spec = ExperimentSpec(
                experiment_id=f"short_70k_adaptive_context_ranker_{regime}_{horizon}",
                candidate_id="SHORT_70K_ADAPTIVE_CONTEXT_RANKER", candidate_version="short_70k_adaptive_context_ranker_v1",
                sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS,
                execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=snapshot, context_snapshot_id=canonical_hash({"adaptive_context": list(ADAPTIVE_CONTEXT), "window": ROLLING_WINDOW, "min_periods": ROLLING_MIN_PERIODS}),
                recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(100, int(random_runs)), random_seed=20260901,
                base_latency_bars=0, latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_adaptive_context_ranker", "regime": regime, "horizon_bars": horizon, "adaptive_context": list(ADAPTIVE_CONTEXT), "selection": "train_only_per_symbol_ranker_with_trailing_percentile_context", "selected_by_symbol": choices, "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
            validations.append(result); selected[regime][str(horizon)] = choices
    return {"schema_version": "short_70k_adaptive_context_ranker_v1", "report": "SHORT_70K_ADAPTIVE_CONTEXT_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "adaptive_context": list(ADAPTIVE_CONTEXT), "rolling_window": ROLLING_WINDOW, "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "selection": "train_only", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(v.get("status"), v.get("mechanism_research", {}).get("regime"), v.get("mechanism_research", {}).get("horizon_bars")) for v in validations], "snapshot": snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=1000); parser.add_argument("--save", default="analysis/reports/short_70k_adaptive_context_ranker_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(180, int(args.scope_days)), random_runs=max(100, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(v['mechanism_research']['regime'],v['mechanism_research']['horizon_bars'],v['pooled']['full']['trade_count'],round(float(v['pooled']['full']['net_return_bps']),1),round(float(v['pooled']['recent_120d']['net_return_bps']),1),round(float(v['pooled']['holdout']['net_return_bps']),1),v['status'],v.get('hard_failures')) for v in report['canonical_validation']]


if __name__ == "__main__": main()
