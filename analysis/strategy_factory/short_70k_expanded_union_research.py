# -*- coding: utf-8 -*-
"""Exploratory union ceiling for the 1H SHORT mechanism pool.

This is not a parameter optimizer and it does not promote a strategy.  It
measures whether an independent order-book event family adds non-overlapping
return to the already-tested 1H SHORT pool under one-position-per-symbol.
The output is intentionally labelled exploratory because family order can
change which overlapping event is retained.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.event_study_core import non_overlapping_event_index
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, save_report, summarize_rows
from analysis.strategy_factory.short_70k_orderbook_independent_search import _join_orderbook
from analysis.strategy_factory.short_70k_union_portfolio_research import _families as core_families
from analysis.strategy_factory.short_70k_symbol_adaptive_search import _variants as adaptive_variants


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZON = 48
TARGET_BPS = 70_000.0


def _book_family():
    def signal(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["close"] < f["low20_prev"])
            & (f["depth_imbalance"] <= -0.03)
            & (f["bid_depletion"] <= -0.05)
            & (f["ask_withdrawal"] <= 0.0)
            & (f["close_location"] <= 0.45)
        )
    return {
        "name": "book_downside_acceptance",
        "regime": "ALL_CONTEXT",
        "description": "Independent book-confirmed close below the prior range low.",
        "signal": signal,
    }


def _book_flip_family():
    def signal(f: pd.DataFrame) -> pd.Series:
        return (
            f["book_ready"]
            & (f["depth_imbalance"] <= -0.05)
            & (f["depth_imbalance_change6"] <= -0.10)
            & (f["depth_imbalance_mean"] <= 0.0)
        )
    return {
        "name": "book_flip_down",
        "regime": "ALL_CONTEXT",
        "description": "Independent six-hour negative depth-imbalance flip.",
        "signal": signal,
    }


def _regime_mask(frame: pd.DataFrame, regime: str) -> pd.Series:
    if regime == "ALL_CONTEXT":
        return pd.Series(True, index=frame.index)
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(regime).fillna(False)


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[scoped.index < start, "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, end


def _eligible(frame: pd.DataFrame, family: Any) -> list[int]:
    raw = family.signal(frame).fillna(False).astype(bool)
    regime = getattr(family, "regime", None)
    if regime is not None:
        raw &= _regime_mask(frame, regime)
    signal = pd.Series(False, index=frame.index)
    signal.loc[raw] = True
    selected = non_overlapping_event_index(frame, signal, HORIZON)
    return [int(frame.index.get_loc(ts)) for ts in selected]


def _replay(frames: dict[str, pd.DataFrame], families: dict[str, Any], profile: ExecutionProfile) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {name: [] for name in families}
    for name, family in families.items():
        for symbol, frame in frames.items():
            indices = _eligible(frame, family)
            rows = replay_events(frame, indices, side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
            for row in rows:
                row["symbol"] = symbol
                row["family"] = name
                row["regime_id"] = family.regime
            out[name].extend(rows)
        out[name].sort(key=lambda item: (pd.Timestamp(item["signal_time"]), str(item["symbol"])))
    return out


def _adaptive_core_rows(frames: dict[str, pd.DataFrame], profile: ExecutionProfile, scope_start: pd.Timestamp, scope_end: pd.Timestamp) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Reproduce the frozen train-only per-symbol selection without leakage."""
    variants = adaptive_variants()
    selected: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    split = scope_start + (scope_end - scope_start) * 0.70
    for symbol, frame in frames.items():
        ranked: list[tuple[float, str, list[dict[str, Any]]]] = []
        for variant in variants:
            indices = _eligible(frame, variant)
            replayed = replay_events(frame, indices, side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
            train = [r for r in replayed if pd.Timestamp(r["signal_time"]) < split]
            train_net = float(summarize_rows(train).get("net_return_bps") or -1e18)
            ranked.append((train_net, variant.name, replayed))
        eligible = [item for item in ranked if len([r for r in item[2] if pd.Timestamp(r["signal_time"]) < split]) >= 20]
        winner = max(eligible or ranked, key=lambda item: item[0])
        selected[symbol] = winner[1]
        for row in winner[2]:
            row["symbol"] = symbol
            row["family"] = "symbol_adaptive_core"
            row["source_variant"] = winner[1]
            rows.append(row)
    return sorted(rows, key=lambda r: pd.Timestamp(r["signal_time"])), selected


def _union(family_rows: dict[str, list[dict[str, Any]]], names: tuple[str, ...], *, priority: tuple[str, ...]) -> list[dict[str, Any]]:
    rank = {name: index for index, name in enumerate(priority)}
    rows: list[dict[str, Any]] = []
    for name in names:
        rows.extend(family_rows[name])
    selected: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        candidates = [r for r in rows if r["symbol"] == symbol]
        candidates.sort(key=lambda r: (pd.Timestamp(r["signal_time"]), rank.get(str(r["family"]), 999), str(r["family"])))
        last_exit = pd.Timestamp.min.tz_localize("UTC")
        for row in candidates:
            when = pd.Timestamp(row["signal_time"])
            if when.tzinfo is None:
                when = when.tz_localize("UTC")
            if when < last_exit:
                continue
            selected.append(row)
            last_exit = when + pd.Timedelta(hours=HORIZON)
    return sorted(selected, key=lambda r: pd.Timestamp(r["signal_time"]))


def _period_summary(rows: list[dict[str, Any]], end: pd.Timestamp, holdout_days: int) -> dict[str, Any]:
    recent = [r for r in rows if pd.Timestamp(r["signal_time"]) >= end - pd.Timedelta(days=120)]
    holdout = [r for r in rows if pd.Timestamp(r["signal_time"]) >= end - pd.Timedelta(days=holdout_days)]
    return {"full": summarize_rows(rows), "recent_120d": summarize_rows(recent), "holdout": summarize_rows(holdout)}


def run(*, scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    frames = _join_orderbook(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    start, end = _scope(frames, scope_days)
    base = {f.name: f for f in core_families()}
    book = _book_family()
    flip = _book_flip_family()
    # Use the same shape as the core Family dataclass for the small book-only
    # additions without coupling the scripts' class definitions.
    from types import SimpleNamespace
    additions = {
        book["name"]: SimpleNamespace(name=book["name"], regime=book["regime"], description=book["description"], signal=book["signal"]),
        flip["name"]: SimpleNamespace(name=flip["name"], regime=flip["regime"], description=flip["description"], signal=flip["signal"]),
    }
    families = {**base, **additions}
    profile = _profile()
    rows_by_family = _replay(frames, families, profile)
    adaptive_rows, adaptive_selected = _adaptive_core_rows(frames, profile, start, end)
    rows_by_family["symbol_adaptive_core"] = adaptive_rows
    core_names = tuple(base)
    unions = {
        "core_only": core_names,
        "core_plus_book_acceptance": core_names + ("book_downside_acceptance",),
        "core_plus_book_flip": core_names + ("book_flip_down",),
        "core_plus_both_books": core_names + ("book_downside_acceptance", "book_flip_down"),
        "adaptive_core_only": ("symbol_adaptive_core",),
        "adaptive_core_plus_book_acceptance": ("symbol_adaptive_core", "book_downside_acceptance"),
        "adaptive_core_plus_both_books": ("symbol_adaptive_core", "book_downside_acceptance", "book_flip_down"),
    }
    summaries = []
    for name, members in unions.items():
        selected = _union(rows_by_family, members, priority=members)
        summaries.append({"union": name, "families": list(members), "selection": "fixed_family_order_then_global_one_position_per_symbol", "selected_trade_count": len(selected), **_period_summary(selected, end, max(1, int(round(scope_days * 0.30))))})
    return {
        "schema_version": "short_70k_expanded_union_research_v1",
        "report": "SHORT_70K_EXPANDED_UNION_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed 48 bars", "base_cost_bps": 20.0, "one_position_per_symbol": True, "no_promotion": True},
        "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"},
        "families": [{"name": f.name, "regime": f.regime, "description": f.description} for f in families.values()] + [{"name": "symbol_adaptive_core", "regime": "SIDEWAYS_LOWVOL", "description": "Frozen train-only per-symbol downside-impulse selection."}],
        "adaptive_selection": adaptive_selected,
        "family_coverage": {name: {"trade_count": len(rows), "symbols": sorted({str(r["symbol"]) for r in rows})} for name, rows in rows_by_family.items()},
        "unions": summaries,
        "report_hash": canonical_hash(summaries),
    }


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_expanded_union_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--save", default="analysis/reports/short_70k_expanded_union_research_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"Saved: {path}")
    for item in report["unions"]:
        full, hold = item["full"], item["holdout"]
        print(item["union"], item["selected_trade_count"], round(float(full.get("net_return_bps") or 0.0), 1), round(float(full.get("pf") or 0.0), 2), round(float(hold.get("net_return_bps") or 0.0), 1))


if __name__ == "__main__":
    main()
