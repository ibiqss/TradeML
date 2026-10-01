# -*- coding: utf-8 -*-
"""Train-only per-symbol setup-delay study for the SHORT ranker.

The canonical latency gate is intentionally strict: if the best execution
latency differs by coin, one global ``entry_latency_bars`` is not a valid
representation.  This study turns that observation into an explicit causal
setup rule: each coin may carry the closed-candle setup by 0/1/2/4 bars, with
the delay selected from the training segment only.  The final pooled replay
still must pass every canonical durability gate.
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
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _features, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import _build_signal, _select  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES)
HORIZONS = (48, 96)
DELAYS = (0, 1, 2, 4)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_symbol_setup_delay_h{int(horizon)}_v1",
        timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _shift(signal: pd.Series, regime_mask: pd.Series, delay: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    carried = signal.astype(bool).shift(int(delay), fill_value=False)
    return (carried & regime_mask.astype(bool) & (signal.index >= start) & (signal.index < end)).fillna(False).astype(bool)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _value(frame: pd.DataFrame, timestamp: pd.Timestamp, horizon: int) -> float | None:
    pos = int(frame.index.get_loc(timestamp))
    if pos + int(horizon) >= len(frame): return None
    entry = float(frame["open"].iloc[pos + 1]); close = float(frame["close"].iloc[pos + int(horizon)])
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(close): return None
    return float((entry - close) / entry * 10_000.0 - 20.0)


def _stats(values: list[float]) -> dict[str, Any]:
    a = np.asarray(values, dtype=float); a = a[np.isfinite(a)]
    if not len(a): return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(a[a > 0].sum()); neg = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(a.mean())}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    validations: list[dict[str, Any]] = []; selections: dict[str, Any] = {}
    for regime in REGIMES:
        selections[regime] = {}
        for horizon in HORIZONS:
            base_by_symbol: dict[str, pd.Series] = {}; mask_by_symbol: dict[str, pd.Series] = {}; ranker_choices: dict[str, Any] = {}; delay_rows: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); mask_by_symbol[symbol] = mask
                x = _features(frame); choice = _select(frame, mask, x, horizon=horizon, start=start, split=split, end=end)
                ranker_choices[symbol] = {key: value for key, value in (choice or {}).items() if key != "train"}
                base_by_symbol[symbol] = _build_signal(frame, mask, x, choice, start=start, end=end, horizon=horizon) if choice else pd.Series(False, index=frame.index)
                rows: list[dict[str, Any]] = []
                for delay in DELAYS:
                    sig = _shift(base_by_symbol[symbol], mask, delay, start, end); vals = [_value(frame, ts, horizon) for ts in _events(frame, sig, horizon, start, end) if ts < split]; vals = [v for v in vals if v is not None]
                    rows.append({"delay_bars": int(delay), "train": _stats(vals)})
                eligible = [row for row in rows if int(row["train"]["trades"]) >= 20]
                pick = max(eligible or rows, key=lambda row: float(row["train"].get("net_bps") or -1e18))
                delay_rows[symbol] = {"selected": pick, "tested": rows}
            selected_delays = {symbol: int(row["selected"]["delay_bars"]) for symbol, row in delay_rows.items()}
            signals = {symbol: _shift(base_by_symbol[symbol], mask_by_symbol[symbol], selected_delays[symbol], start, end) for symbol in frames}
            selections[regime][str(horizon)] = {"selected_delays": selected_delays, "ranker_choices": ranker_choices, "delay_selection": delay_rows}
            spec = ExperimentSpec(experiment_id=f"short_70k_symbol_setup_delay_ranker_{regime}_{horizon}", candidate_id="SHORT_70K_SYMBOL_SETUP_DELAY_RANKER", candidate_version="short_70k_symbol_setup_delay_ranker_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=canonical_hash({"base": "ranker_context_gate", "delays": list(DELAYS), "selection": "train_only_per_symbol"}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_ranker_per_symbol_setup_delay", "regime": regime, "horizon_bars": int(horizon), "selected_delays": selected_delays, "selection": "ranker/context train_only then one setup delay per symbol from train only", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
            validations.append(result)
    return {"schema_version": "short_70k_symbol_setup_delay_ranker_v1", "report": "SHORT_70K_SYMBOL_SETUP_DELAY_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"horizons": list(HORIZONS), "delays": list(DELAYS), "selection": "train_only_per_symbol", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selections, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selections, "validation": [(v.get("status"), v.get("mechanism_research", {}).get("regime"), v.get("mechanism_research", {}).get("horizon_bars")) for v in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--save", default="analysis/reports/short_70k_symbol_setup_delay_ranker_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars"), r.get("pooled", {}).get("full", {}).get("trade_count"), round(float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("recent_120d", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("holdout", {}).get("net_return_bps") or 0), 1), r.get("status"), r.get("hard_failures")) for r in report["canonical_validation"]]


if __name__ == "__main__": main()
