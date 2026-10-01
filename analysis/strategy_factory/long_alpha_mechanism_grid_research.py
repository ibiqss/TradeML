# -*- coding: utf-8 -*-
"""Causal LONG alpha/mechanism grid with chronological selection.

This is deliberately a research-only scanner.  It searches entry-time
structure/context hypotheses, rather than optimising an exit against future
path labels.  A cheap fixed-horizon screen is used to rank candidates; the
selected candidates are then re-run through the canonical replay contract,
including holdout, stress, latency and random controls.

The screen is split into development/validation/test chronologically.  The
test segment is never used for selection; it is reported as an untouched
generalisation check.  No shifted signal is accepted here: latency changes
the actual entry price while the signal is re-evaluated at the same closed
candle.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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
    evaluate_experiment,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "ALL_CONTEXT"
HORIZON_BARS = 48
REPORT_VERSION = "long_alpha_mechanism_grid_research_v1"
FEE_AND_SLIP_BPS = 20.0


@dataclass(frozen=True)
class Candidate:
    name: str
    description: str
    signal_fn: Callable[[pd.DataFrame], pd.Series]
    latency: int


def _scope_frames(frames: dict[str, pd.DataFrame], start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < start, "regime_id"] = "OUT_OF_SCOPE"
        table.loc[table.index >= start, "regime_id"] = REGIME
        frame.attrs["_contract_regime_table"] = table


def _features(frame: pd.DataFrame) -> dict[str, pd.Series]:
    cached = frame.attrs.get("_long_alpha_features")
    if isinstance(cached, dict) and "range" in cached:
        return cached
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    opn = pd.to_numeric(frame["open"], errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    rng = (high - low).replace(0.0, np.nan)
    body = (close - opn).abs() / rng
    upper = high - pd.concat([opn, close], axis=1).max(axis=1)
    lower = pd.concat([opn, close], axis=1).min(axis=1) - low
    slope = pd.to_numeric(frame["ema24"], errors="coerce") / pd.to_numeric(frame["ema24"], errors="coerce").shift(12) - 1.0
    features = {
        "range": pd.to_numeric(frame["range_position48"], errors="coerce"),
        "ret24": pd.to_numeric(frame["return24"], errors="coerce"),
        "close_ema": close / pd.to_numeric(frame["ema24"], errors="coerce") - 1.0,
        "slope": slope,
        "flow": pd.to_numeric(frame["flow_delta"], errors="coerce"),
        "flow_z": pd.to_numeric(frame.get("flow_z48"), errors="coerce"),
        "rvol": pd.to_numeric(frame["rvol20"], errors="coerce"),
        "peer": pd.to_numeric(frame["peer_basket_return_24"], errors="coerce"),
        "relative": pd.to_numeric(frame["relative_strength_24"], errors="coerce"),
        "oi6": pd.to_numeric(frame["oi_pct_6"], errors="coerce"),
        "oi24": pd.to_numeric(frame["oi_pct_24"], errors="coerce"),
        "funding_z": pd.to_numeric(frame["funding_z_48"], errors="coerce"),
        "shock": pd.to_numeric(frame["shock_ratio"], errors="coerce"),
        "atr_rank": pd.to_numeric(frame["atr_rank_240"], errors="coerce"),
        "compression": pd.to_numeric(frame["compression_ratio96"], errors="coerce"),
        "loc": pd.to_numeric(frame["close_location"], errors="coerce"),
        "upper": pd.to_numeric(upper / rng, errors="coerce"),
        "lower": pd.to_numeric(lower / rng, errors="coerce"),
        "body": pd.to_numeric(body, errors="coerce"),
    }
    # Feature construction is independent of the hypothesis.  Keeping it on
    # the frame makes the broad screen minutes faster without changing any
    # values or introducing a future-looking cache.
    frame.attrs["_long_alpha_features"] = features
    return features


def _mask_from_config(frame: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    x = _features(frame)
    mask = (
        (x["range"] >= float(config["range_floor"]))
        & (x["ret24"] >= float(config["ret_floor"]))
        & (x["close_ema"] > 0.0 if config["ema_gate"] else pd.Series(True, index=frame.index))
        & (x["slope"] >= float(config["slope_floor"]))
        & (x["flow"] >= float(config["flow_floor"]))
        & (x["rvol"] >= float(config["rvol_floor"]))
        & (x["peer"] >= float(config["peer_floor"]))
    )
    candle = config["candle"]
    if candle == "mild_upper_failure":
        mask &= (x["upper"] >= 0.25) | (x["loc"] <= 0.75)
    elif candle == "upper_failure":
        mask &= (x["upper"] >= 0.35) | (x["loc"] <= 0.65)
    elif candle == "rejection":
        mask &= (x["upper"] >= 0.45) | (x["loc"] < 0.50)
    elif candle == "balanced_rejection":
        mask &= x["loc"].between(0.45, 0.75) & (x["upper"] >= 0.25)
    elif candle == "lower_wick":
        mask &= (x["lower"] >= 0.20) & (x["loc"] >= 0.45)
    elif candle == "two_sided_wick":
        mask &= (x["lower"] >= 0.10) & (x["upper"] >= 0.20)
    elif candle == "positive_body":
        mask &= (pd.to_numeric(frame["close"], errors="coerce") > pd.to_numeric(frame["open"], errors="coerce")) & (x["loc"] >= 0.55)
    elif candle == "close_high":
        mask &= x["loc"] >= 0.75
    elif candle == "close_low":
        mask &= x["loc"] <= 0.55
    vol = config["vol"]
    if vol == "atr_high":
        mask &= x["atr_rank"] >= 0.65
    elif vol == "atr_extreme":
        mask &= x["atr_rank"] >= 0.80
    elif vol == "shock":
        mask &= x["shock"] >= 1.20
    elif vol == "shock_extreme":
        mask &= x["shock"] >= 1.50
    elif vol == "expansion":
        mask &= (x["atr_rank"] >= 0.65) | (x["shock"] >= 1.20)
    elif vol == "compression":
        mask &= x["compression"] <= 0.90
    context = config["context"]
    if context == "oi_nonnegative":
        mask &= x["oi6"] >= 0.0
    elif context == "oi_contracting":
        mask &= x["oi6"] <= 0.0
    elif context == "oi24_nonnegative":
        mask &= x["oi24"] >= 0.0
    elif context == "flow_z_positive":
        mask &= x["flow_z"] >= 0.0
    elif context == "flow_z_strong":
        mask &= x["flow_z"] >= 0.50
    elif context == "funding_negative":
        mask &= x["funding_z"] <= 0.0
    elif context == "funding_positive":
        mask &= x["funding_z"] >= 0.0
    elif context == "relative_leader":
        mask &= x["relative"] >= 0.0
    elif context == "relative_laggard":
        mask &= x["relative"] <= 0.0
    return mask.fillna(False).astype(bool)


def _feature_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return cached numpy feature arrays for the high-volume screen."""
    cached = frame.attrs.get("_long_alpha_feature_arrays")
    if isinstance(cached, dict) and "range" in cached:
        return cached
    arrays = {key: value.to_numpy(dtype=float, na_value=np.nan) for key, value in _features(frame).items()}
    arrays["close"] = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    arrays["open"] = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    frame.attrs["_long_alpha_feature_arrays"] = arrays
    return arrays


def _mask_array(arrays: dict[str, np.ndarray], config: dict[str, Any]) -> np.ndarray:
    finite = np.ones(len(arrays["range"]), dtype=bool)
    mask = finite & (arrays["range"] >= float(config["range_floor"])) & (arrays["ret24"] >= float(config["ret_floor"]))
    if config["ema_gate"]:
        mask &= arrays["close_ema"] > 0.0
    mask &= (arrays["slope"] >= float(config["slope_floor"])) & (arrays["flow"] >= float(config["flow_floor"])) & (arrays["rvol"] >= float(config["rvol_floor"])) & (arrays["peer"] >= float(config["peer_floor"]))
    candle = config["candle"]
    if candle == "mild_upper_failure": mask &= (arrays["upper"] >= 0.25) | (arrays["loc"] <= 0.75)
    elif candle == "upper_failure": mask &= (arrays["upper"] >= 0.35) | (arrays["loc"] <= 0.65)
    elif candle == "rejection": mask &= (arrays["upper"] >= 0.45) | (arrays["loc"] < 0.50)
    elif candle == "balanced_rejection": mask &= (arrays["loc"] >= 0.45) & (arrays["loc"] <= 0.75) & (arrays["upper"] >= 0.25)
    elif candle == "lower_wick": mask &= (arrays["lower"] >= 0.20) & (arrays["loc"] >= 0.45)
    elif candle == "two_sided_wick": mask &= (arrays["lower"] >= 0.10) & (arrays["upper"] >= 0.20)
    elif candle == "positive_body": mask &= (arrays["close"] > arrays["open"]) & (arrays["loc"] >= 0.55)
    elif candle == "close_high": mask &= arrays["loc"] >= 0.75
    elif candle == "close_low": mask &= arrays["loc"] <= 0.55
    vol = config["vol"]
    if vol == "atr_high": mask &= arrays["atr_rank"] >= 0.65
    elif vol == "atr_extreme": mask &= arrays["atr_rank"] >= 0.80
    elif vol == "shock": mask &= arrays["shock"] >= 1.20
    elif vol == "shock_extreme": mask &= arrays["shock"] >= 1.50
    elif vol == "expansion": mask &= (arrays["atr_rank"] >= 0.65) | (arrays["shock"] >= 1.20)
    elif vol == "compression": mask &= arrays["compression"] <= 0.90
    context = config["context"]
    if context == "oi_nonnegative": mask &= arrays["oi6"] >= 0.0
    elif context == "oi_contracting": mask &= arrays["oi6"] <= 0.0
    elif context == "oi24_nonnegative": mask &= arrays["oi24"] >= 0.0
    elif context == "flow_z_positive": mask &= arrays["flow_z"] >= 0.0
    elif context == "flow_z_strong": mask &= arrays["flow_z"] >= 0.50
    elif context == "funding_negative": mask &= arrays["funding_z"] <= 0.0
    elif context == "funding_positive": mask &= arrays["funding_z"] >= 0.0
    elif context == "relative_leader": mask &= arrays["relative"] >= 0.0
    elif context == "relative_laggard": mask &= arrays["relative"] <= 0.0
    # NaNs must never become signals, matching pandas fillna(False).
    for key in ("range", "ret24", "slope", "flow", "rvol", "peer"):
        mask &= np.isfinite(arrays[key])
    return mask


def _candidate_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    # A small, pre-registered base family.  The family deliberately includes
    # relaxed variants so we can test whether the slope/peer gates are
    # suppressing useful events rather than treating the frozen control as
    # sacred.
    for range_floor in (0.50, 0.55, 0.60, 0.65):
        for ret_floor in (-0.02, 0.0, 0.005):
            for slope_floor in (-0.005, 0.0, 0.005):
                for flow_floor in (0.0, 0.02, 0.05):
                    for rvol_floor in (0.8, 1.0, 1.2):
                        if len(configs) >= 180:
                            break
                        configs.append({"range_floor": range_floor, "ret_floor": ret_floor, "ema_gate": True, "slope_floor": slope_floor, "flow_floor": flow_floor, "rvol_floor": rvol_floor, "peer_floor": 0.0, "candle": "none", "vol": "none", "context": "none", "family": "base_relax"})
                    if len(configs) >= 180:
                        break
                if len(configs) >= 180:
                    break
            if len(configs) >= 180:
                break
        if len(configs) >= 180:
            break
    # Canonical base plus one mechanism/context dimension.  This is more
    # interpretable than a blind Cartesian product and keeps the search
    # reproducible.
    base = {"range_floor": 0.60, "ret_floor": 0.0, "ema_gate": True, "slope_floor": 0.005, "flow_floor": 0.02, "rvol_floor": 1.0, "peer_floor": 0.0}
    candles = ("none", "mild_upper_failure", "upper_failure", "rejection", "balanced_rejection", "lower_wick", "two_sided_wick", "positive_body", "close_high", "close_low")
    vols = ("none", "atr_high", "atr_extreme", "shock", "shock_extreme", "expansion", "compression")
    contexts = ("none", "oi_nonnegative", "oi_contracting", "oi24_nonnegative", "flow_z_positive", "flow_z_strong", "funding_negative", "funding_positive", "relative_leader", "relative_laggard")
    for candle in candles:
        c = dict(base, candle=candle, vol="none", context="none", family="canonical_candle")
        configs.append(c)
    for vol in vols[1:]:
        configs.append(dict(base, candle="none", vol=vol, context="none", family="canonical_vol"))
    for context in contexts[1:]:
        configs.append(dict(base, candle="none", vol="none", context=context, family="canonical_context"))
    for candle in ("mild_upper_failure", "rejection", "balanced_rejection", "lower_wick", "positive_body"):
        for vol in ("atr_high", "shock", "expansion"):
            configs.append(dict(base, candle=candle, vol=vol, context="none", family="candle_vol_pair"))
    for candle in ("mild_upper_failure", "rejection", "balanced_rejection", "lower_wick", "positive_body"):
        for context in ("oi_nonnegative", "oi_contracting", "flow_z_positive", "funding_negative", "relative_leader", "relative_laggard"):
            configs.append(dict(base, candle=candle, vol="none", context=context, family="candle_context_pair"))
    # A relaxed trend/flow family with the strongest causal candle and volume
    # states.  It is capped to avoid turning this lab into an optimizer.
    for range_floor in (0.50, 0.55, 0.65):
        for slope_floor in (-0.005, 0.0, 0.01):
            for flow_floor in (-0.02, 0.0, 0.05):
                for candle in ("mild_upper_failure", "rejection", "balanced_rejection"):
                    for vol in ("atr_high", "shock", "expansion"):
                        configs.append(dict(base, range_floor=range_floor, slope_floor=slope_floor, flow_floor=flow_floor, candle=candle, vol=vol, context="none", family="relaxed_structure_vol"))
    # De-duplicate by canonical config representation.
    unique: dict[str, dict[str, Any]] = {}
    for item in configs:
        unique[json.dumps(item, sort_keys=True)] = item
    return list(unique.values())


def _fast_rows(frame: pd.DataFrame, signal: pd.Series, latency: int) -> list[dict[str, Any]]:
    values = frame
    # Match the canonical evaluator's event selection: first signal wins and
    # the non-overlap horizon includes the entry latency.
    regime = pd.Series(True, index=values.index)
    raw = np.flatnonzero(signal.reindex(values.index).fillna(False).to_numpy())
    if not len(raw):
        return []
    eligible = non_overlapping_event_index(values, pd.Series(signal, index=values.index), HORIZON_BARS + latency)
    rows: list[dict[str, Any]] = []
    for ts in eligible:
        i = int(values.index.get_loc(ts))
        entry_i = i + 1 + int(latency)
        exit_i = entry_i + HORIZON_BARS - 1
        if entry_i >= len(values) or exit_i >= len(values):
            continue
        entry = float(values["open"].iloc[entry_i])
        exit_price = float(values["close"].iloc[exit_i])
        if not (math.isfinite(entry) and entry > 0 and math.isfinite(exit_price)):
            continue
        gross = (exit_price - entry) / entry * 10000.0
        rows.append({"signal_time": ts, "symbol": str(values.attrs.get("symbol", "UNKNOWN")), "gross_return_bps": gross, "net_return_bps": gross - FEE_AND_SLIP_BPS, "signal_index": i, "entry_index": entry_i, "exit_index": exit_i})
    return rows


def _fast_rows_array(frame: pd.DataFrame, mask: np.ndarray, latency: int, scope_start: pd.Timestamp) -> list[dict[str, Any]]:
    """Vectorised fixed-horizon replay used only for candidate screening."""
    indices = np.flatnonzero(mask & np.asarray(frame.index >= scope_start, dtype=bool))
    last_exit = -1
    selected: list[int] = []
    max_signal = len(frame) - (HORIZON_BARS + latency + 1)
    for i in indices:
        i = int(i)
        if i > max_signal:
            break
        if i <= last_exit:
            continue
        selected.append(i); last_exit = i + HORIZON_BARS + latency
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for i in selected:
        entry_i = i + 1 + latency; exit_i = entry_i + HORIZON_BARS - 1
        entry = opens[entry_i]; out = closes[exit_i]
        if not (math.isfinite(entry) and entry > 0 and math.isfinite(out)):
            continue
        gross = (out - entry) / entry * 10000.0
        rows.append({"signal_time": frame.index[i], "symbol": str(frame.attrs.get("symbol", "UNKNOWN")), "gross_return_bps": gross, "net_return_bps": gross - FEE_AND_SLIP_BPS, "signal_index": i, "entry_index": entry_i, "exit_index": exit_i})
    return rows


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(x["net_return_bps"]) for x in rows], dtype=float)
    if not len(values):
        return {"trade_count": 0, "net_return_bps": 0.0, "pf": None, "max_dd_bps": 0.0}
    pos = float(values[values > 0].sum()); neg = float(-values[values < 0].sum())
    eq = np.cumsum(values); dd = float(abs((eq - np.maximum.accumulate(eq)).min()))
    return {"trade_count": int(len(values)), "net_return_bps": float(values.sum()), "pf": float(pos / neg) if neg else (float("inf") if pos else None), "max_dd_bps": dd}


def _split(rows: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda x: pd.Timestamp(x["signal_time"]))
    if not ordered:
        return {"development": [], "validation": [], "test": []}
    start = pd.Timestamp(ordered[0]["signal_time"]); span = pd.Timestamp(end) - start
    d1 = start + span * 0.60; d2 = start + span * 0.80
    return {"development": [x for x in ordered if pd.Timestamp(x["signal_time"]) < d1], "validation": [x for x in ordered if d1 <= pd.Timestamp(x["signal_time"]) < d2], "test": [x for x in ordered if pd.Timestamp(x["signal_time"]) >= d2]}


def _profile(latency: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_10x_long_alpha_grid_lat{latency}_v1", timeframe="1h", horizon_bars=HORIZON_BARS, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, leverage=10.0, sizing_mode="risk_budgeted_margin_projection", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=latency)


def run(*, scope_days: int = 730, random_runs: int = 100, top_n: int = 12) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash({symbol: str(frame.index.max()) for symbol, frame in frames.items()})
    rows_by_symbol: dict[str, list[dict[str, Any]]] = {}
    for symbol, frame in frames.items():
        value = frame.copy(); value.attrs["symbol"] = symbol
        rows_by_symbol[symbol] = []
    configs = _candidate_configs()
    screen_arrays = {symbol: _feature_arrays(frame) for symbol, frame in frames.items()}
    screen: list[dict[str, Any]] = []
    for idx, config in enumerate(configs):
        for latency in (0, 1, 2, 4):
            pooled: list[dict[str, Any]] = []
            for symbol, frame in frames.items():
                pooled.extend(_fast_rows_array(frame, _mask_array(screen_arrays[symbol], config), latency, scope_start))
            parts = _split(pooled, scope_end)
            dev = _summary(parts["development"]); val = _summary(parts["validation"]); test = _summary(parts["test"]); full = _summary(pooled)
            # Selection is based on development/validation only.  Requiring a
            # meaningful sample prevents a 5-trade lottery ticket from ranking.
            if dev["trade_count"] >= 35 and val["trade_count"] >= 15:
                score = float(dev["net_return_bps"] + val["net_return_bps"])
                screen.append({"config": config, "latency": latency, "full": full, "development": dev, "validation": val, "test": test, "selection_score": score})
    screen.sort(key=lambda x: (x["selection_score"], x["validation"]["net_return_bps"], x["development"]["pf"] or -999), reverse=True)
    shortlist: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for item in screen:
        key = json.dumps(item["config"], sort_keys=True) + f"|{item['latency']}"
        if key in seen_keys:
            continue
        seen_keys.add(key); shortlist.append(item)
        if len(shortlist) >= int(top_n):
            break
    exact_results: list[dict[str, Any]] = []
    for rank, item in enumerate(shortlist, 1):
        config = item["config"]; latency = int(item["latency"])
        signals = {symbol: _mask_from_config(frames[symbol], config) for symbol in SYMBOLS}
        for symbol in SYMBOLS:
            signals[symbol].loc[signals[symbol].index < scope_start] = False
        spec = ExperimentSpec(experiment_id=f"alpha_grid_{rank:02d}_h48_lat{latency}_{scope_days}d", candidate_id="LONG_ALPHA_MECHANISM_GRID", candidate_version=REPORT_VERSION, sleeve="regime_long_research", side="LONG", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=_profile(latency), exit_spec=ExitSpec("fixed_48", HORIZON_BARS), data_snapshot_id=data_snapshot, context_snapshot_id=canonical_hash({symbol: "all_context" for symbol in SYMBOLS}), base_latency_bars=latency, latency_grid=(0, 1, 2, 4), holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": config["family"], "config": config, "screen_rank": rank, "screen_metrics": item, "selection": "development_plus_validation_only", "test_was_not_used_for_selection": True}
        exact_results.append(result)
    return {"schema_version": REPORT_VERSION, "report": "LONG_ALPHA_MECHANISM_GRID_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "chronological_split": {"development": 0.60, "validation": 0.20, "test": 0.20}}, "execution_contract": {"horizon_bars": HORIZON_BARS, "latencies_tested": [0, 1, 2, 4], "base_and_stress_separate": True, "raw_alpha_is_unlevered": True, "test_selection_is_forbidden": True}, "search": {"config_count": len(configs), "eligible_screen_count": len(screen), "shortlist_count": len(shortlist), "screen_top": screen[: min(50, len(screen))]}, "results": exact_results, "report_hash": canonical_hash({"screen": screen, "results": exact_results, "scope_end": scope_end.isoformat()})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--save", default="analysis/reports/long_alpha_mechanism_grid_research_730d_20260828.json")
    args = parser.parse_args()
    report = run(scope_days=max(180, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_n=max(1, int(args.top_n)))
    save_report(report, args.save)
    print(f"{report['report']} | configs={report['search']['config_count']} eligible={report['search']['eligible_screen_count']} exact={len(report['results'])}")
    for result in report["results"]:
        p = result.get("pooled", {}); f = p.get("full", {}); h = p.get("holdout", {}); s = p.get("stress", {})
        r = result.get("mechanism_research", {})
        print(f"rank={r.get('screen_rank')} {r.get('config',{}).get('family')} lat={r.get('screen_metrics',{}).get('latency')} n={f.get('trade_count')} net={f.get('net_return_bps',0):.1f} pf={f.get('pf') or 0:.3f} dd={f.get('max_dd_bps',0):.1f} hold={h.get('net_return_bps',0):.1f} stress={s.get('net_return_bps',0):.1f} status={result.get('status')}")
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
