# -*- coding: utf-8 -*-
"""Train-only cross-sectional SHORT family router (research-only).

This lab adds a small, pre-registered family set that treats the three coins
as a cross-section: a weak laggard can continue lower, or a temporary leader
can fade while the peer basket weakens.  It is deliberately separate from the
existing price/flow impulse router, so any improvement is attributable to a
different mechanism rather than a hidden threshold search.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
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
    replay_events,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZON = 48
REGIME = "SIDEWAYS_LOWVOL"


@dataclass(frozen=True)
class CrossFamily:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _cross_families() -> tuple[CrossFamily, ...]:
    """Return the fixed cross-sectional mechanism set."""

    return (
        CrossFamily(
            "weak_laggard_continuation_003",
            "Weak coin versus a weak peer basket, with downside flow and lower-half location.",
            lambda f: (
                (f["relative_strength_24"] <= -0.003)
                & (f["peer_basket_return_24"] <= 0.0)
                & (f["close"] < f["ema24"])
                & (f["flow_delta"] <= -0.02)
                & (f["range_position48"] <= 0.40)
                & (f["rvol20"] >= 0.90)
            ),
        ),
        CrossFamily(
            "weak_laggard_continuation_006",
            "More extreme cross-sectional weakness with the same causal downside confirmation.",
            lambda f: (
                (f["relative_strength_24"] <= -0.006)
                & (f["peer_basket_return_24"] <= 0.0)
                & (f["close"] < f["ema24"])
                & (f["flow_delta"] <= -0.02)
                & (f["range_position48"] <= 0.40)
                & (f["rvol20"] >= 0.90)
            ),
        ),
        CrossFamily(
            "leader_fade_peer_weak",
            "A temporary leader loses relative strength while its peer basket is negative.",
            lambda f: (
                (f["relative_strength_24"] >= 0.003)
                & (f["relative_strength_24"] < f["relative_strength_24"].shift(1))
                & (f["peer_basket_return_24"] < 0.0)
                & (f["close"] < f["ema12"])
                & (f["flow_delta"] <= 0.0)
            ),
        ),
        CrossFamily(
            "leader_fade_strong_peer",
            "A leader fades while the peer basket is still weak and the local range breaks down.",
            lambda f: (
                (f["relative_strength_24"] >= 0.006)
                & (f["relative_strength_24"] < f["relative_strength_24"].shift(1))
                & (f["peer_basket_return_24"] < 0.0)
                & (f["close"] < f["low48_prev"])
                & (f["close_location"] <= 0.45)
                & (f["flow_delta"] <= -0.02)
            ),
        ),
        CrossFamily(
            "basket_downside_synchrony",
            "All available peers are negative over 24h and the coin accepts a lower-half break.",
            lambda f: (
                (f["peer_basket_return_24"] <= -0.002)
                & (f["peer_count"] >= 2)
                & (f["return24"] <= 0.0)
                & (f["close"] < f["ema24"])
                & (f["close_location"] <= 0.45)
                & (f["flow_delta"] <= -0.02)
            ),
        ),
    )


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


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_cross_section_router_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _regime_mask(frame: pd.DataFrame) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)


def _rows(frame: pd.DataFrame, symbol: str, family: Any, profile: ExecutionProfile) -> list[dict[str, Any]]:
    signal = family.signal(frame).fillna(False).astype(bool) & _regime_mask(frame)
    positions = [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, signal, HORIZON)]
    rows = replay_events(
        frame,
        positions,
        side="SHORT",
        profile=profile,
        exit_spec=ExitSpec("fixed_48", HORIZON),
        timeframe="1h",
    )
    for row in rows:
        row.update({"symbol": symbol, "family": family.name, "regime_id": REGIME})
    return rows


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    scope_start, split, scope_end = _scope(frames, scope_days)
    profile = _profile()
    existing = list(_families())
    # Existing families are included as a frozen benchmark.  They are not
    # re-tuned; the new cross-sectional set is the only added mechanism.
    candidates: list[CrossFamily] = [
        CrossFamily(item.name, item.description, item.signal) for item in existing if item.regime == REGIME
    ] + list(_cross_families())
    rows_by_symbol_family: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for symbol, frame in frames.items():
        for family in candidates:
            rows_by_symbol_family[(symbol, family.name)] = _rows(frame, symbol, family, profile)

    selected: dict[str, str] = {}
    ranking: dict[str, list[dict[str, Any]]] = {}
    for symbol in SYMBOLS:
        ranked: list[dict[str, Any]] = []
        for family in candidates:
            rows = rows_by_symbol_family[(symbol, family.name)]
            train = [row for row in rows if pd.Timestamp(row["signal_time"]) < split]
            ranked.append(
                {
                    "family": family.name,
                    "train": summarize_rows(train),
                    "full": summarize_rows(rows),
                    "train_rows": len(train),
                    "description": family.description,
                }
            )
        eligible = [item for item in ranked if int(item["train"].get("trade_count") or 0) >= 20]
        winner = max(eligible or ranked, key=lambda item: float(item["train"].get("net_return_bps") or -1e18))
        selected[symbol] = str(winner["family"])
        ranking[symbol] = sorted(
            ranked,
            key=lambda item: float(item["train"].get("net_return_bps") or -1e18),
            reverse=True,
        )

    family_by_name = {item.name: item for item in candidates}
    signals: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        signal = family_by_name[selected[symbol]].signal(frame).fillna(False).astype(bool)
        signals[symbol] = signal
    data_snapshot = canonical_hash(
        {
            symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()}
            for symbol, frame in frames.items()
        }
    )
    context_snapshot = canonical_hash(
        {symbol: {"oi_source": frame.attrs.get("oi_source", "unknown")} for symbol, frame in frames.items()}
    )
    spec = ExperimentSpec(
        experiment_id="short_70k_cross_section_router_contract",
        candidate_id="SHORT_70K_CROSS_SECTION_ROUTER_RESEARCH",
        candidate_version="short_70k_cross_section_router_v1",
        sleeve="regime_short_research",
        side="SHORT",
        timeframe="1h",
        regime_id=REGIME,
        symbols=SYMBOLS,
        execution_profile=profile,
        exit_spec=ExitSpec("fixed_48", HORIZON),
        data_snapshot_id=data_snapshot,
        context_snapshot_id=context_snapshot,
        holdout_days=max(1, int(round(scope_days * 0.30))),
        random_runs=max(10, int(random_runs)),
    )
    validation = evaluate_experiment(frames, signals, spec)
    validation["mechanism_research"] = {
        "family": "cross_section_router",
        "selected_family_by_symbol": selected,
        "family_set": [item.name for item in candidates],
        "selection": "train_only_family_router_minimum_20_events",
        "target_net_return_bps": 70000.0,
        "target_is_not_acceptance_gate": True,
    }
    return {
        "schema_version": "short_70k_cross_section_router_search_v1",
        "report": "SHORT_70K_CROSS_SECTION_ROUTER_SEARCH",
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
        "selection_policy": {
            "family_set": [item.name for item in candidates],
            "train_fraction": 0.70,
            "minimum_train_trades": 20,
            "selection_key": "train_net_return_bps",
            "no_full_sample_selection": True,
        },
        "selected_family_by_symbol": selected,
        "train_rank_by_symbol": ranking,
        "contract_validation": validation,
        "report_hash": canonical_hash({"selected": selected, "validation": validation}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument(
        "--save",
        default="analysis/reports/short_70k_cross_section_router_search_1h_730d_20260831.json",
    )
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    full = report["contract_validation"].get("pooled", {}).get("full", {})
    print(
        f"Saved: {path} | full={full.get('trade_count')} net={round(float(full.get('net_return_bps') or 0.0), 1)} "
        f"status={report['contract_validation'].get('status')} selected={report['selected_family_by_symbol']}"
    )


if __name__ == "__main__":
    main()
