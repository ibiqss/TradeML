# -*- coding: utf-8 -*-
"""Research-only cross-asset leader-fade SHORT search.

The signal uses only closed-bar relative returns against the contemporaneous
peer basket.  It is tested as a SIDEWAYS_LOWVOL mechanism under the canonical
execution contract; no candidate or live configuration is written.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import Hypothesis, _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
REPORT_VERSION = "cross_asset_leader_fade_short_research_v1"

EXIT_GRID = (
    ExitSpec("fixed_4", 4),
    ExitSpec("fixed_8", 8),
    ExitSpec("fixed_12", 12),
    ExitSpec("fixed_24", 24),
    ExitSpec("fixed_48", 48),
    ExitSpec("protected_2atr_1r_12", 12, stop_atr_mult=2.0, target_rr=1.0),
    ExitSpec("trail_2atr_1p5r_24", 24, stop_atr_mult=2.0, target_rr=1.5, break_even_rr=1.0, trailing_activation_rr=1.0, trailing_atr_mult=1.5),
)


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_cross_asset_fade_short_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


@dataclass(frozen=True)
class LeaderHypothesis:
    family: str
    lookback: int
    threshold: float
    roll_bars: int
    range_position_floor: float | None

    @property
    def mechanism(self) -> str:
        return "A coin leading its peer basket rolls over in relative strength while balance remains low-volatility."


def _hypotheses() -> list[LeaderHypothesis]:
    out: list[LeaderHypothesis] = []
    for lookback, threshold in ((6, 0.006), (6, 0.010), (12, 0.010), (12, 0.015), (24, 0.015), (24, 0.020)):
        for floor in (None, 0.60):
            suffix = "wide" if floor is None else "upperhalf"
            out.append(LeaderHypothesis(f"leader_fade_{lookback}h_{int(threshold * 1000):02d}_{suffix}", lookback, threshold, 3, floor))
    return out


def _attach_relative_features(frames: dict[str, pd.DataFrame]) -> None:
    returns: dict[int, pd.DataFrame] = {}
    for h in (6, 12, 24):
        returns[h] = pd.DataFrame({s: frames[s]["close"].pct_change(h) for s in frames})
    for h, table in returns.items():
        peer = table.median(axis=1, skipna=True)
        for symbol, frame in frames.items():
            own = table[symbol].reindex(frame.index)
            frame[f"leader_own_return_{h}"] = own
            frame[f"leader_peer_return_{h}"] = peer.reindex(frame.index)
            frame[f"leader_relative_strength_{h}"] = own - peer.reindex(frame.index)


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table["regime_id"] = table["regime_id"].where(table["regime_id"].eq(REGIME), "OUT_OF_SCOPE")
        frame.attrs["_contract_regime_table"] = table


def _snapshot(frame: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(frame[["open", "high", "low", "close", "volume"]], index=True).to_numpy().tobytes()).hexdigest()


def run(*, symbols: tuple[str, ...] = SYMBOLS, scope_days: int = SCOPE_DAYS, random_runs: int = 250, exit_names: tuple[str, ...] | None = None) -> dict[str, Any]:
    frames = _load_frames(symbols, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    _attach_relative_features(frames)
    scope_end = min(frame.index.max() for frame in frames.values()); scope_start = scope_end - pd.Timedelta(days=int(scope_days)); _scope_frames(frames, scope_start)
    hypotheses = _hypotheses(); exits = tuple(e for e in EXIT_GRID if not exit_names or e.name in set(exit_names))
    data_snapshot = canonical_hash({s: _snapshot(frames[s]) for s in symbols})
    context_snapshot = canonical_hash({s: {"oi_source": frames[s].attrs.get("oi_source", "unknown"), "relative_features": True} for s in symbols})
    results: list[dict[str, Any]] = []
    for h in hypotheses:
        for ex in exits:
            spec = ExperimentSpec(
                experiment_id=f"cross_asset_fade_{h.family}_{ex.name}", candidate_id="CROSS_ASSET_LEADER_FADE_SHORT", candidate_version=REPORT_VERSION, sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=symbols, execution_profile=_profile(ex), exit_spec=ex, data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)),
            )
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                rs = frame[f"leader_relative_strength_{h.lookback}"]
                own = frame[f"leader_own_return_{h.lookback}"]
                rolled = rs.diff(h.roll_bars) < 0.0
                signal = rs >= h.threshold
                signal &= rolled
                signal &= own > 0.0
                signal &= frame["close"] >= frame["ema12"]
                if h.range_position_floor is not None:
                    signal &= frame["range_position48"] >= h.range_position_floor
                signals[symbol] = signal.fillna(False).astype(bool)
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": h.family, "hypothesis_id": h.family, "regime": REGIME, "mechanism": h.mechanism, "params": {"relative_lookback_hours": h.lookback, "relative_threshold": h.threshold, "rollover_bars": h.roll_bars, "range_position_floor": h.range_position_floor}, "selection": "pre_registered_cross_asset_leader_fade_grid", "target_net_return_bps": 20000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {"schema_version": REPORT_VERSION, "report": "CROSS_ASSET_LEADER_FADE_SHORT_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "symbols": list(symbols), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "recent_days": 120, "holdout_days": max(1, int(round(scope_days * 0.30))), "regime": REGIME, "regime_policy": "classifier regime_id == SIDEWAYS_LOWVOL", "families": [h.family for h in hypotheses], "exits": [e.name for e in exits]}, "execution_contract": {"profile_family": "closed_candle_next_open_10x_cross_asset_fade_short_v1", "non_overlapping_policy": "first_signal_wins_per_symbol", "base_and_stress_separate": True, "raw_alpha_is_unlevered": True}, "context_coverage": {s: {"bars": int((frames[s].index >= scope_start).sum()), "oi_non_null": int(frames[s].loc[frames[s].index >= scope_start, "open_interest"].notna().sum()), "funding_non_null": int(frames[s].loc[frames[s].index >= scope_start, "funding_rate"].notna().sum()), "oi_source": frames[s].attrs.get("oi_source", "unknown")} for s in symbols}, "hypotheses": [{"family": h.family, "regime": REGIME, "mechanism": h.mechanism, "params": {"relative_lookback_hours": h.lookback, "relative_threshold": h.threshold, "rollover_bars": h.roll_bars, "range_position_floor": h.range_position_floor}} for h in hypotheses], "results": results, "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS)); parser.add_argument("--exit", action="append", dest="exit_names"); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=250); parser.add_argument("--save", default="analysis/reports/cross_asset_leader_fade_short_research_v1.json"); args = parser.parse_args(); report = run(symbols=tuple(str(x).upper() for x in args.symbols), scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), exit_names=tuple(args.exit_names) if args.exit_names else None); path = save_report(report, args.save); print(f"{report['report']} | results={len(report['results'])}"); print(f"Saved: {path}")


if __name__ == "__main__":
    main()

