# -*- coding: utf-8 -*-
"""Research-only downside acceptance SHORT mechanisms using historical depth.

Unlike a post-hoc filter on the frozen router, these are pre-registered causal
setups: a closed candle accepts a prior range breakdown while flow and depth
show that bids are being consumed.  Every variant is replayed under the same
next-open/48-bar contract; no candidate, bundle, or runtime pointer is
written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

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
from analysis.strategy_factory.short_70k_router_orderbook_filter_search import _join_orderbook  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZON = 48
REGIMES = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND")


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_orderbook_downside_break_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding", "orderbook"),
    )


def _regime_mask(frame: pd.DataFrame, regime: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(regime).fillna(False)


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[(scoped.index < start) | (scoped.index > end), "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, start + (end - start) * 0.70, end


def _variants() -> tuple[tuple[str, str, Callable[[pd.DataFrame], pd.Series]], ...]:
    """Return a bounded mechanism family, not an unconstrained feature mine."""

    def breakdown_base(f: pd.DataFrame, level: str = "low48_prev") -> pd.Series:
        return (
            (f["close"] < f[level])
            & (f["close_location"] <= 0.40)
            & ((f["range"] / f["range20_mean"]) >= 1.05)
            & (f["flow_delta"] <= -0.03)
            & (f["rvol20"] >= 0.90)
        )

    return (
        (
            "book_bid_attack_48",
            "48h range acceptance with negative flow and bid depletion",
            lambda f: breakdown_base(f) & (f["book_bid_depletion_1_0"] <= -0.15),
        ),
        (
            "book_imbalance_break_48",
            "48h range acceptance with negative flow and bearish depth imbalance",
            lambda f: breakdown_base(f) & (f["book_imbalance_1_0_last"] <= -0.10),
        ),
        (
            "book_replenishment_break_48",
            "48h range acceptance with negative flow and bid replenishment context",
            lambda f: breakdown_base(f) & (f["book_bid_replenishment_1_0"] >= 0.15),
        ),
        (
            "multi_depth_bearish_break_48",
            "48h range acceptance with bearish near and wide depth",
            lambda f: breakdown_base(f)
            & (f["book_imbalance_1_0_last"] <= -0.05)
            & (f["book_imbalance_5_0_last"] <= 0.02),
        ),
        (
            "book_bid_attack_20",
            "20h range acceptance with negative flow and bid depletion",
            lambda f: breakdown_base(f, "low20_prev") & (f["book_bid_depletion_1_0"] <= -0.15),
        ),
        (
            "book_flow_acceleration_48",
            "48h range acceptance with increasingly negative flow and bid attack",
            lambda f: breakdown_base(f)
            & (f["flow_z48"] <= -0.50)
            & (f["book_bid_depletion_1_0"] <= -0.10),
        ),
    )


def _snapshot(frames: dict[str, pd.DataFrame]) -> tuple[str, str]:
    data = {
        symbol: {
            "rows": len(frame),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
        }
        for symbol, frame in frames.items()
    }
    context = {
        symbol: {
            "oi_source": frame.attrs.get("oi_source", "unknown"),
            "orderbook_source": frame.attrs.get("orderbook_source", "unknown"),
        }
        for symbol, frame in frames.items()
    }
    return canonical_hash(data), canonical_hash(context)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _join_orderbook(
        _load_frames(
            SYMBOLS,
            "data/historical",
            "data/microstructure",
            "data/futures_context",
            allow_derived_oi=True,
        )
    )
    scope_start, split, scope_end = _scope(frames, scope_days)
    data_snapshot, context_snapshot = _snapshot(frames)
    profile = _profile()
    rows: list[dict[str, Any]] = []
    for regime in REGIMES:
        for name, description, fn in _variants():
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                value = fn(frame).fillna(False).astype(bool)
                value &= _regime_mask(frame, regime)
                value &= frame.index.to_series().between(scope_start, scope_end)
                # Keep the event state explicit; the evaluator applies the
                # same one-position-per-symbol/non-overlap policy as all other
                # canonical experiments.
                signals[symbol] = value
            spec = ExperimentSpec(
                experiment_id=f"short_70k_orderbook_downside_{regime}_{name}",
                candidate_id="SHORT_70K_ORDERBOOK_DOWNSIDE_BREAK_RESEARCH",
                candidate_version="short_70k_orderbook_downside_break_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=regime,
                symbols=SYMBOLS,
                execution_profile=profile,
                exit_spec=ExitSpec("fixed_48", HORIZON),
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": name,
                "description": description,
                "regime": regime,
                "selection": "pre_registered_orderbook_downside_acceptance_variant",
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
                "scope_start": scope_start.isoformat(),
                "train_end": split.isoformat(),
                "scope_end": scope_end.isoformat(),
            }
            rows.append(result)
    return {
        "schema_version": "short_70k_orderbook_downside_break_search_v1",
        "report": "SHORT_70K_ORDERBOOK_DOWNSIDE_BREAK_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "train_end": split.isoformat(),
            "scope_end": scope_end.isoformat(),
            "holdout_days": max(1, int(round(scope_days * 0.30))),
        },
        "variants": [name for name, _, _ in _variants()],
        "regimes": list(REGIMES),
        "context_coverage": {
            symbol: int(frame["book_ready"].sum()) for symbol, frame in frames.items()
        },
        "results": rows,
        "report_hash": canonical_hash(
            {
                "scope": scope_days,
                "variants": [name for name, _, _ in _variants()],
                "statuses": [item.get("status") for item in rows],
                "full": [item.get("pooled", {}).get("full") for item in rows],
            }
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument(
        "--save",
        default="analysis/reports/short_70k_orderbook_downside_break_search_1h_730d_20260831.json",
    )
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path}")
    for item in report["results"]:
        full = item.get("pooled", {}).get("full", {})
        mr = item.get("mechanism_research", {})
        print(
            mr.get("regime"),
            mr.get("family"),
            "trades=", full.get("trade_count"),
            "net=", round(float(full.get("net_return_bps") or 0.0), 1),
            "PF=", round(float(full.get("pf") or 0.0), 2),
            "status=", item.get("status"),
        )


if __name__ == "__main__":
    main()
