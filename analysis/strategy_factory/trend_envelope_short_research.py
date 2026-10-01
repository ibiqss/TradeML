# -*- coding: utf-8 -*-
"""Research-only SHORT continuation search in a wider trend envelope.

The canonical ``HIGH_VOL_TREND`` label is intentionally sparse.  This lab
tests whether the same causal continuation idea survives a wider, explicit
research state (efficiency >= .25 and ATR rank >= .70).  It does not change
the live classifier and never promotes or deploys a strategy.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import Hypothesis, _load_frames, _hypotheses  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, REGIME_SPECS, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TREND_ENVELOPE"
SOURCE_REGIME = "HIGH_VOL_TREND"
SCOPE_DAYS = 730
REPORT_VERSION = "trend_envelope_short_research_v1"

EXIT_GRID = (
    ExitSpec("fixed_4", 4),
    ExitSpec("fixed_8", 8),
    ExitSpec("fixed_12", 12),
    ExitSpec("fixed_24", 24),
    ExitSpec("protected_2atr_1r_12", 12, stop_atr_mult=2.0, target_rr=1.0),
    ExitSpec("trail_2atr_1p5r_24", 24, stop_atr_mult=2.0, target_rr=1.5, break_even_rr=1.0, trailing_activation_rr=1.0, trailing_atr_mult=1.5),
)


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_trend_envelope_short_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _hypotheses_for_envelope() -> list[Hypothesis]:
    out: list[Hypothesis] = []
    # Reuse the canonical trend-pullback causal definition, but test it in the
    # wider research state instead of silently pretending the strict label is
    # populated.
    for item in _hypotheses():
        if item.side == "SHORT" and item.regime == SOURCE_REGIME:
            out.append(Hypothesis(item.family, item.side, REGIME, item.mechanism + " (wider trend envelope)", item.params, item.signal_fn))

    for loc in (0.35, 0.50):
        for flow_max in (-0.005, -0.02):
            params = {
                "pullback_close_location_max": loc,
                "flow_max": flow_max,
                "return24_max": -0.005,
            }

            def signal(frame: pd.DataFrame, *, lc=loc, fm=flow_max, p=params) -> pd.Series:
                return (
                    (frame["ema24"] < frame["ema96"])
                    & (frame["high"] >= frame["ema24"])
                    & (frame["close"] < frame["ema24"])
                    & (frame["close_location"] <= lc)
                    & (frame["flow_delta"] <= fm)
                    & (frame["return24"] <= p["return24_max"])
                )

            out.append(Hypothesis(
                f"trend_impulse_pullback_short_loc{int(loc * 100):02d}_flow{int(abs(flow_max) * 1000):02d}",
                "SHORT", REGIME,
                "A directional downtrend pulls back to EMA24 and rejects with negative flow and negative 24h drift.",
                params, signal,
            ))

    for delay in (1, 2):
        params = {"confirmation_delay": float(delay), "close_location_max": 0.45, "flow_max": -0.01}

        def signal(frame: pd.DataFrame, *, d=delay, p=params) -> pd.Series:
            setup = (
                (frame["ema24"] < frame["ema96"])
                & (frame["close"] < frame["low20_prev"])
                & (frame["close_location"] <= p["close_location_max"])
                & (frame["flow_delta"] <= p["flow_max"])
            )
            return (
                setup.shift(d).fillna(False)
                & (frame["close"] < frame["low"].shift(1))
                & (frame["close_location"] <= p["close_location_max"])
                & (frame["flow_delta"] <= p["flow_max"])
            )

        out.append(Hypothesis(
            f"trend_breakdown_followthrough_short_d{delay}",
            "SHORT", REGIME,
            "A downtrend breakdown is entered only after a second lower close confirms continuation.",
            params, signal,
        ))

    for oi_floor in (0.0, 0.01):
        params = {"oi_floor": oi_floor, "flow_max": -0.005, "close_location_max": 0.45}

        def signal(frame: pd.DataFrame, *, of=oi_floor, p=params) -> pd.Series:
            return (
                (frame["ema24"] < frame["ema96"])
                & (frame["high"] >= frame["ema24"])
                & (frame["close"] < frame["ema24"])
                & (frame["flow_delta"] <= p["flow_max"])
                & (frame["oi_pct_6"] >= of)
                & (frame["close_location"] <= p["close_location_max"])
            )

        out.append(Hypothesis(
            f"trend_pullback_oi_supported_short_{int(oi_floor * 100):02d}",
            "SHORT", REGIME,
            "A downtrend pullback rejects EMA24 while negative flow is accompanied by non-declining OI.",
            params, signal,
        ))
    return out


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        envelope = (table["efficiency_96"] >= 0.25) & (table["atr_rank_240"] >= 0.70)
        table["regime_id"] = envelope.where(envelope, False).map(lambda ok: REGIME if bool(ok) else "OUT_OF_SCOPE")
        frame.attrs["_contract_regime_table"] = table


def _snapshot(frame: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(frame[["open", "high", "low", "close", "volume"]], index=True).to_numpy().tobytes()).hexdigest()


def run(*, symbols: tuple[str, ...] = SYMBOLS, scope_days: int = SCOPE_DAYS, families: tuple[str, ...] | None = None, random_runs: int = 250, exit_names: tuple[str, ...] | None = None) -> dict[str, Any]:
    if REGIME not in REGIME_SPECS:
        raise RuntimeError(f"missing research regime spec: {REGIME}")
    frames = _load_frames(symbols, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(f.index.max() for f in frames.values()); scope_start = scope_end - pd.Timedelta(days=int(scope_days)); _scope_frames(frames, scope_start)
    wanted = set(families or ())
    hypotheses = [h for h in _hypotheses_for_envelope() if not wanted or h.family in wanted]
    exits = tuple(e for e in EXIT_GRID if not exit_names or e.name in set(exit_names))
    if not hypotheses or not exits: raise ValueError("no hypotheses or exits selected")
    data_snapshot = canonical_hash({s: _snapshot(frames[s]) for s in symbols})
    context_snapshot = canonical_hash({s: {"oi_source": frames[s].attrs.get("oi_source", "unknown"), "required": ["ohlcv", "aggtrade_large_flow", "oi", "funding"]} for s in symbols})
    results: list[dict[str, Any]] = []
    for h in hypotheses:
        for ex in exits:
            spec = ExperimentSpec(
                experiment_id=f"trend_envelope_short_{h.hypothesis_id}_{ex.name}", candidate_id=f"TREND_ENVELOPE_SHORT_{h.family.upper()}", candidate_version=REPORT_VERSION, sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=symbols, execution_profile=_profile(ex), exit_spec=ex, data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)),
            )
            signals = {s: h.signal_fn(frames[s]).fillna(False).astype(bool) for s in symbols}
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": h.family, "hypothesis_id": h.hypothesis_id, "regime": REGIME, "mechanism": h.mechanism, "params": h.params, "selection": "pre_registered_trend_envelope_short_grid", "target_net_return_bps": 20000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {"schema_version": REPORT_VERSION, "report": "TREND_ENVELOPE_SHORT_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "symbols": list(symbols), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "recent_days": 120, "holdout_days": max(1, int(round(scope_days * 0.30))), "regime": REGIME, "regime_policy": "research-only envelope: efficiency>=0.25 and atr_rank>=0.70", "classifier_labels_preserved": False, "families": sorted(wanted) if wanted else sorted({h.family for h in hypotheses}), "exits": [e.name for e in exits]}, "execution_contract": {"profile_family": "closed_candle_next_open_10x_trend_envelope_short_v1", "non_overlapping_policy": "first_signal_wins_per_symbol", "base_and_stress_separate": True, "raw_alpha_is_unlevered": True}, "context_coverage": {s: {"bars": int((frames[s].index >= scope_start).sum()), "oi_non_null": int(frames[s].loc[frames[s].index >= scope_start, "open_interest"].notna().sum()), "funding_non_null": int(frames[s].loc[frames[s].index >= scope_start, "funding_rate"].notna().sum()), "oi_source": frames[s].attrs.get("oi_source", "unknown")} for s in symbols}, "hypotheses": [{"family": h.family, "hypothesis_id": h.hypothesis_id, "regime": REGIME, "mechanism": h.mechanism, "params": h.params} for h in hypotheses], "results": results, "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS)); parser.add_argument("--family", action="append", dest="families"); parser.add_argument("--exit", action="append", dest="exit_names"); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=250); parser.add_argument("--save", default="analysis/reports/trend_envelope_short_research_v1.json")
    args = parser.parse_args(); report = run(symbols=tuple(str(x).upper() for x in args.symbols), scope_days=max(60, int(args.scope_days)), families=tuple(args.families) if args.families else None, random_runs=max(10, int(args.random_runs)), exit_names=tuple(args.exit_names) if args.exit_names else None); path = save_report(report, args.save); print(f"{report['report']} | results={len(report['results'])}"); print(f"Saved: {path}")


if __name__ == "__main__":
    main()

