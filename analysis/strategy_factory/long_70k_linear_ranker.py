# -*- coding: utf-8 -*-
"""Low-capacity, train-only LONG context ranker durability probe.

This deliberately tests whether a simpler regularised linear score can keep
the long-side 730-day return band while remaining positive in the final
219-day window.  It is research-only and never promotes a strategy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
from analysis.strategy_factory.short_70k_causal_ranker import _features  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = ("SIDEWAYS_LOWVOL", "TRANSITION", "HIGH_VOL_TREND")
HORIZONS = (48, 96, 144)
QUANTILES = (0.60, 0.70, 0.80, 0.90)
COST_BPS = 20.0
VERSION = "long_70k_linear_ranker_v1"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if np.isfinite(x) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _target(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    return (exit_price - entry) / entry * 10_000.0 - COST_BPS


def _stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float); arr = arr[np.isfinite(arr)]
    if not len(arr): return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(arr[arr > 0].sum()); neg = float(-arr[arr < 0].sum())
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(arr.mean())}


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    out: list[float] = []
    for ts in events:
        i = int(frame.index.get_loc(ts))
        if i + int(horizon) >= len(frame): continue
        entry = float(frame.open.iloc[i + 1]); close = float(frame.close.iloc[i + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close): out.append((close - entry) / entry * 10_000.0 - COST_BPS)
    return out


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_long_linear_ranker_h{horizon}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = 730, lockbox_days: int = 219, random_runs: int = 10, top_per_regime: int = 2) -> dict[str, Any]:
    # ``_load_frames`` returns the canonical, feature-enriched frames and
    # attaches the already audited regime table.  Do not pass them through a
    # second preparation/classification step: that can drop attrs and make
    # the regime boundary differ from the research contract.
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    tables = {s: frames[s].attrs["_contract_regime_table"] for s in SYMBOLS}
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = end - pd.Timedelta(days=int(lockbox_days))
    models: dict[tuple[str, str, int], dict[str, Any]] = {}
    for regime in REGIMES:
        for symbol, frame in frames.items():
            x = _features(frame); regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            for horizon in HORIZONS:
                y = _target(frame, horizon); train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
                idx = x.index[train_mask]
                if len(idx) < 40: continue
                medians = x.loc[idx].median().fillna(0.0); model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                model.fit(x.loc[idx].fillna(medians).fillna(0.0), y.loc[idx].to_numpy(dtype=float))
                scores = pd.Series(model.predict(x.fillna(medians).fillna(0.0)), index=x.index)
                choices = []
                for q in QUANTILES:
                    threshold = float(scores.loc[train_mask].quantile(q)); signal = regime_mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
                    events = _events(frame, signal, horizon, start, end); train_e = [e for e in events if e < split]; lock_e = [e for e in events if e >= split]
                    choices.append({"quantile": q, "threshold": threshold, "train": _stats(_values(frame, train_e, horizon)), "lockbox": _stats(_values(frame, lock_e, horizon)), "full": _stats(_values(frame, events, horizon))})
                eligible = [c for c in choices if c["train"]["trades"] >= 20]
                chosen = max(eligible or choices, key=lambda c: float(c["train"].get("net_bps") or -1e18))
                models[(regime, symbol, horizon)] = {"regime_mask": regime_mask, "scores": scores, "threshold": float(chosen["threshold"]), "quantile": float(chosen["quantile"]), "choices": choices}

    shortlist: dict[str, list[dict[str, Any]]] = {}; results: list[dict[str, Any]] = []
    for regime in REGIMES:
        ranked = []
        for horizon in HORIZONS:
            signals: dict[str, pd.Series] = {}; selected: dict[str, Any] = {}; train_values: list[float] = []
            for symbol, frame in frames.items():
                item = models.get((regime, symbol, horizon))
                if not item: continue
                signal = item["regime_mask"] & (item["scores"] >= item["threshold"]) & (frame.index >= start) & (frame.index < end); signals[symbol] = signal; selected[symbol] = {"quantile": item["quantile"], "threshold": item["threshold"]}
                events = _events(frame, signal, horizon, start, end); train_values.extend(_values(frame, [e for e in events if e < split], horizon))
            ranked.append({"regime": regime, "horizon_bars": horizon, "selected_by_symbol": selected, "train": _stats(train_values), "selection_score": float(sum(train_values)) if len(train_values) >= 20 else -1e18})
        ranked.sort(key=lambda r: (-float(r["selection_score"]), int(r["horizon_bars"]))); shortlist[regime] = ranked[:max(1, int(top_per_regime))]
        for choice in shortlist[regime]:
            horizon = int(choice["horizon_bars"]); signals = {}
            for symbol, frame in frames.items():
                item = models.get((regime, symbol, horizon)); signal = pd.Series(False, index=frame.index)
                if item: signal = item["regime_mask"] & (item["scores"] >= item["threshold"]) & (frame.index >= start) & (frame.index < end)
                signals[symbol] = signal
            spec = ExperimentSpec(experiment_id=f"long_70k_linear_ranker_{regime}_{horizon}", candidate_id="LONG_70K_LINEAR_RANKER", candidate_version=VERSION, sleeve="regime_long_research", side="LONG", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=canonical_hash({s: {"rows": len(frames[s]), "start": frames[s].index.min().isoformat(), "end": frames[s].index.max().isoformat()} for s in SYMBOLS}), context_snapshot_id=canonical_hash({"features": list(_features(frames[SYMBOLS[0]]).columns), "model": "ridge_alpha_10"}), recent_days=120, holdout_days=int(lockbox_days), random_runs=max(10, int(random_runs)), random_seed=20260907, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "causal_linear_ranker_long", "regime": regime, "horizon_bars": horizon, "selected_by_symbol": choice["selected_by_symbol"], "selection": "train_only_ridge_score_quantile", "target_bps": 70_000.0, "target_is_not_acceptance_gate": True}; results.append(result)
    return {"schema_version": VERSION, "report": "LONG_70K_LINEAR_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "LONG_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "lockbox_days": lockbox_days, "regimes": list(REGIMES)}, "search_policy": {"model": "Ridge(alpha=10)", "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "selection": "train_only_per_symbol_model_and_score_quantile", "no_promotion": True}, "shortlist_by_regime": shortlist, "canonical_validation": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=730); parser.add_argument("--lockbox-days", type=int, default=219); parser.add_argument("--random-runs", type=int, default=10); parser.add_argument("--top-per-regime", type=int, default=2); parser.add_argument("--save", default="analysis/reports/regime_mechanism_ls_730d_219d_v1_long_linear_ranker.json"); args = parser.parse_args()
    report = _jsonable(run(scope_days=max(180, args.scope_days), lockbox_days=max(1, args.lockbox_days), random_runs=max(10, args.random_runs), top_per_regime=max(1, args.top_per_regime))); report["report_hash"] = canonical_hash(report); path = ROOT / args.save; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for item in report["canonical_validation"]:
        p = item.get("pooled", {}); meta = item.get("mechanism_research", {}); print(meta.get("regime"), meta.get("horizon_bars"), p.get("full", {}).get("trade_count"), round(float(p.get("full", {}).get("net_return_bps") or 0.0), 1), round(float(p.get("holdout", {}).get("net_return_bps") or 0.0), 1), item.get("status"))
    print(f"Saved: {path}"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
