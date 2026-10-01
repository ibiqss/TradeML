# -*- coding: utf-8 -*-
"""Search explicit-exposure variants for a 500-600% current-regime target.

This is not an optimizer for live deployment. It is a research-only verifier
that reuses the existing trade-ledger backtest contract and asks a narrow
question:

Can the current upper-reversion sleeve family reach a 500-600% recent-regime
return without failing stress, walk-forward, Monte Carlo, sample-size, or
drawdown gates?

The search deliberately forbids selecting multiple filters for the same base
motif in one portfolio. Counting the same event twice would inflate return and
turn this into accounting fiction.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.per_coin_alpha_scout_lab import _prep as prep_scout, build_asset_frame  # noqa: E402
from analysis.strategy_factory.regime_portfolio_execution_lab import (  # noqa: E402
    HOLDOUT_DAYS,
    INITIAL_CAPITAL,
    RECENT_DAYS,
    SleeveSpec,
    _period_discipline,
    _period_summary,
    build_sleeve_trades,
)


@dataclass(frozen=True)
class SearchVariant:
    key: str
    base_key: str
    spec: SleeveSpec
    filter_name: str


BASE_SPECS: tuple[SleeveSpec, ...] = (
    SleeveSpec(
        name="sol_scout_quiet_upper_reversion_short_delay1_exit72",
        symbol="SOL",
        motif_name="quiet_upper_reversion_short",
        delay_bars=1,
        exit_bars=72,
        side="SHORT",
    ),
    SleeveSpec(
        name="eth_scout_quiet_upper_reversion_short_delay4_exit72",
        symbol="ETH",
        motif_name="quiet_upper_reversion_short",
        delay_bars=4,
        exit_bars=72,
        side="SHORT",
    ),
    SleeveSpec(
        name="eth_scout_upper_range_weak_close_short_delay7_exit72",
        symbol="ETH",
        motif_name="upper_range_weak_close_short",
        delay_bars=7,
        exit_bars=72,
        side="SHORT",
    ),
)

FILTERS: tuple[str, ...] = (
    "all",
    "close_location_le_0.66",
    "session_not_europe",
    "range_expansion_le_1.05",
    "rvol20_le_1.20",
)

_BASE_TRADE_CACHE: dict[str, pd.DataFrame] = {}
_FEATURE_CACHE: dict[str, pd.DataFrame] = {}


def _feature_frame(symbol: str) -> pd.DataFrame:
    if symbol in _FEATURE_CACHE:
        return _FEATURE_CACHE[symbol]
    frame = prep_scout(build_asset_frame(symbol))
    out = frame[
        [
            "session",
            "close_location",
            "range_expansion",
            "rvol20",
            "position20",
            "dist_mid_atr",
            "delta_ratio",
            "taker_buy_ratio",
            "large_delta_ratio_50k",
        ]
    ].copy()
    _FEATURE_CACHE[symbol] = out
    return out


def _variant_filter(frame: pd.DataFrame, filter_name: str) -> pd.Series:
    if filter_name == "all":
        return pd.Series(True, index=frame.index)
    if filter_name == "close_location_le_0.66":
        return pd.to_numeric(frame["close_location"], errors="coerce") <= 0.66
    if filter_name == "session_not_europe":
        return frame["session"] != "Europe"
    if filter_name == "range_expansion_le_1.05":
        return pd.to_numeric(frame["range_expansion"], errors="coerce") <= 1.05
    if filter_name == "rvol20_le_1.20":
        return pd.to_numeric(frame["rvol20"], errors="coerce") <= 1.20
    raise ValueError(f"unknown filter_name={filter_name}")


def build_variants() -> list[SearchVariant]:
    out: list[SearchVariant] = []
    for spec in BASE_SPECS:
        base_key = spec.name
        for filter_name in FILTERS:
            # The third motif had useful evidence only for all / close-location filters.
            if spec.motif_name == "upper_range_weak_close_short" and filter_name not in {
                "all",
                "close_location_le_0.66",
            }:
                continue
            key = f"{base_key}::{filter_name}"
            out.append(SearchVariant(key=key, base_key=base_key, spec=spec, filter_name=filter_name))
    return out


def collect_variant_trades(variant: SearchVariant) -> pd.DataFrame:
    if variant.base_key not in _BASE_TRADE_CACHE:
        _BASE_TRADE_CACHE[variant.base_key] = build_sleeve_trades(variant.spec)
    trades = _BASE_TRADE_CACHE[variant.base_key]
    if trades.empty:
        return trades
    features = _feature_frame(variant.spec.symbol)
    out = trades.merge(features, left_on=pd.to_datetime(trades["signal_time"]), right_index=True, how="left")
    out = out[_variant_filter(out, variant.filter_name)].copy()
    out["variant_key"] = variant.key
    out["variant_base_key"] = variant.base_key
    out["variant_filter"] = variant.filter_name
    return out.sort_values(["entry_time", "variant_key"]).reset_index(drop=True)


def replay_combo(
    trades: pd.DataFrame,
    *,
    scenario: str,
    leverage: float,
    extra_cost_bps: float = 0.0,
) -> pd.DataFrame:
    if trades.empty:
        return trades
    variants = sorted(trades["variant_key"].unique())
    weight = 1.0 / float(len(variants))
    out = trades.sort_values(["entry_time", "variant_key"]).copy()
    out["scenario"] = scenario
    out["accepted"] = True
    out["allocation_weight"] = weight
    out["gross_leverage"] = float(leverage)
    out["extra_cost_bps"] = float(extra_cost_bps)
    out["portfolio_pnl"] = (
        INITIAL_CAPITAL
        * weight
        * float(leverage)
        * (pd.to_numeric(out["net_return_bps"], errors="coerce") - float(extra_cost_bps))
        / 10000.0
    )
    out["portfolio_equity_after"] = INITIAL_CAPITAL + out["portfolio_pnl"].cumsum()
    return out


def _passes_hard_gates(base: dict[str, Any], stress: dict[str, Any], discipline: dict[str, Any]) -> bool:
    mc = discipline["monte_carlo"]
    wf = discipline["walk_forward"]
    return bool(
        base["accepted_trades"] >= 80
        and (base["profit_factor"] or 0.0) >= 1.20
        and base["total_pnl_pct"] >= 500.0
        and base["total_pnl_pct"] <= 650.0
        and stress["total_pnl_pct"] > 0.0
        and stress["max_drawdown_pct"] <= 30.0
        and base["max_drawdown_pct"] <= 30.0
        and wf["status"] == "PASS"
        and mc["status"] == "PASS"
        and mc["bootstrap_max_drawdown_pct"]["p95"] <= 30.0
    )


def evaluate_combo(
    combo: tuple[SearchVariant, ...],
    variant_trades: dict[str, pd.DataFrame],
    *,
    leverage: float,
    run_discipline: bool = True,
) -> dict[str, Any]:
    trades = pd.concat([variant_trades[item.key] for item in combo], ignore_index=True)
    base_trades = replay_combo(trades, scenario=f"lev_{leverage:g}", leverage=leverage)
    stress_trades = replay_combo(trades, scenario=f"lev_{leverage:g}_extra_20bps", leverage=leverage, extra_cost_bps=20.0)
    base = _period_summary(base_trades, RECENT_DAYS)
    holdout = _period_summary(base_trades, HOLDOUT_DAYS)
    stress = _period_summary(stress_trades, RECENT_DAYS)
    discipline = (
        _period_discipline(base_trades, RECENT_DAYS)
        if run_discipline
        else {
            "walk_forward": {"status": "NOT_RUN"},
            "monte_carlo": {"status": "NOT_RUN", "bootstrap_max_drawdown_pct": {"p95": None}},
        }
    )
    return {
        "variant_keys": [item.key for item in combo],
        "base_keys": [item.base_key for item in combo],
        "leverage": float(leverage),
        "recent_180d": base,
        "recent_120d": holdout,
        "stress_180d_extra_20bps": stress,
        "discipline_180d": discipline,
        "passes_500_600_hard_gates": (
            _passes_hard_gates(base, stress, discipline) if run_discipline else False
        ),
    }


def _needs_discipline(row: dict[str, Any]) -> bool:
    base = row["recent_180d"]
    stress = row["stress_180d_extra_20bps"]
    return bool(
        base["accepted_trades"] >= 80
        and (base["profit_factor"] or 0.0) >= 1.20
        and 450.0 <= base["total_pnl_pct"] <= 700.0
        and base["max_drawdown_pct"] <= 35.0
        and stress["total_pnl_pct"] > 0.0
        and stress["max_drawdown_pct"] <= 35.0
    )


def build_report() -> dict[str, Any]:
    variants = build_variants()
    variant_trades = {variant.key: collect_variant_trades(variant) for variant in variants}
    candidates: list[dict[str, Any]] = []
    discipline_runs = 0
    leverage_grid = [round(x, 2) for x in np.arange(3.0, 8.01, 0.25)]
    for size in range(2, 5):
        for combo in itertools.combinations(variants, size):
            base_keys = [item.base_key for item in combo]
            if len(set(base_keys)) != len(base_keys):
                continue
            if any(variant_trades[item.key].empty for item in combo):
                continue
            for leverage in leverage_grid:
                result = evaluate_combo(combo, variant_trades, leverage=leverage, run_discipline=False)
                if _needs_discipline(result):
                    result = evaluate_combo(combo, variant_trades, leverage=leverage, run_discipline=True)
                    discipline_runs += 1
                candidates.append(result)

    candidates.sort(
        key=lambda row: (
            bool(row["passes_500_600_hard_gates"]),
            float(row["recent_180d"]["total_pnl_pct"]),
            -float(row["recent_180d"]["max_drawdown_pct"]),
        ),
        reverse=True,
    )
    passing = [row for row in candidates if row["passes_500_600_hard_gates"]]
    top_near = [
        row
        for row in candidates
        if row["recent_180d"]["accepted_trades"] >= 80
        and row["recent_180d"]["total_pnl_pct"] >= 450.0
    ][:25]
    return {
        "schema_version": "regime_return_target_search_v1",
        "report": "REGIME_RETURN_TARGET_500_600_SEARCH",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target": {
            "recent_180d_pnl_pct_min": 500.0,
            "recent_180d_pnl_pct_max": 650.0,
            "min_recent_180d_trades": 80,
            "max_actual_drawdown_pct": 30.0,
            "max_mc_p95_drawdown_pct": 30.0,
            "stress_extra_bps": 20.0,
        },
        "variant_count": len(variants),
        "evaluated_candidates": len(candidates),
        "discipline_runs": discipline_runs,
        "passing_count": len(passing),
        "passing_candidates": passing[:20],
        "top_near_misses": top_near,
        "best_candidate": passing[0] if passing else (candidates[0] if candidates else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Search current-regime 500-600% target variants")
    parser.add_argument("--save", default="analysis/reports/regime_return_target_search_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    best = report.get("best_candidate") or {}
    best_recent = best.get("recent_180d", {}) if isinstance(best, dict) else {}
    print(
        f"{report['report']} passing={report['passing_count']} "
        f"best_pnl180={float(best_recent.get('total_pnl_pct', 0.0) or 0.0):.2f}% "
        f"best_trades={int(best_recent.get('accepted_trades', 0) or 0)}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
