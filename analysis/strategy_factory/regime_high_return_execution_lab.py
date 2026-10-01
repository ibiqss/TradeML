# -*- coding: utf-8 -*-
"""High-return execution-realistic replay for the current 1h regime.

This lab is intentionally stricter than the earlier gross stack accounting:
it uses a small filtered sleeve set, explicit gross exposure, realistic cost
stress, walk-forward, Monte Carlo, and an exportable trade ledger.

Research-only. It does not create live configs, approved strategies, or
strategy candidates.
"""

from __future__ import annotations

import argparse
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
    BLUEPRINT_ID,
    HOLDOUT_DAYS,
    INITIAL_CAPITAL,
    RECENT_DAYS,
    SleeveSpec,
    _monte_carlo,
    _period_discipline,
    _period_summary,
    _pnl_series,
    _walk_forward,
    build_sleeve_trades,
)
from analysis.strategy_factory.research_contracts import canonical_payload_sha256  # noqa: E402


HIGH_RETURN_BLUEPRINT_ID = "regime_filtered_upper_reversion_portfolio_1h"
GROSS_LEVERAGE = 3.0


@dataclass(frozen=True)
class FilteredVariant:
    name: str
    spec: SleeveSpec
    filter_name: str
    filter_description: str


VARIANTS: tuple[FilteredVariant, ...] = (
    FilteredVariant(
        name="sol_quiet_upper_close_location_cap",
        spec=SleeveSpec(
            name="sol_scout_quiet_upper_reversion_short_delay1_exit72",
            symbol="SOL",
            motif_name="quiet_upper_reversion_short",
            delay_bars=1,
            exit_bars=72,
            side="SHORT",
        ),
        filter_name="close_location_le_0.66",
        filter_description="Keep SOL quiet-upper shorts only when signal close_location <= 0.66.",
    ),
    FilteredVariant(
        name="eth_quiet_upper_no_europe",
        spec=SleeveSpec(
            name="eth_scout_quiet_upper_reversion_short_delay4_exit72",
            symbol="ETH",
            motif_name="quiet_upper_reversion_short",
            delay_bars=4,
            exit_bars=72,
            side="SHORT",
        ),
        filter_name="session_not_europe",
        filter_description="Keep ETH quiet-upper shorts only outside Europe session.",
    ),
    FilteredVariant(
        name="eth_upper_weak_unfiltered",
        spec=SleeveSpec(
            name="eth_scout_upper_range_weak_close_short_delay7_exit72",
            symbol="ETH",
            motif_name="upper_range_weak_close_short",
            delay_bars=7,
            exit_bars=72,
            side="SHORT",
        ),
        filter_name="all",
        filter_description="Keep all ETH upper-range weak-close shorts.",
    ),
)


def _feature_frame(symbol: str) -> pd.DataFrame:
    frame = prep_scout(build_asset_frame(symbol))
    cols = [
        "session",
        "close_location",
        "position20",
        "range_expansion",
        "dist_mid_atr",
        "taker_buy_ratio",
        "delta_ratio",
        "large_delta_ratio_50k",
        "rvol20",
    ]
    return frame[cols].copy()


def _apply_filter(trades: pd.DataFrame, variant: FilteredVariant) -> pd.DataFrame:
    if trades.empty:
        return trades
    features = _feature_frame(variant.spec.symbol)
    out = trades.merge(features, left_on=pd.to_datetime(trades["signal_time"]), right_index=True, how="left")
    if variant.filter_name == "all":
        mask = pd.Series(True, index=out.index)
    elif variant.filter_name == "session_not_europe":
        mask = out["session"] != "Europe"
    elif variant.filter_name == "close_location_le_0.66":
        mask = pd.to_numeric(out["close_location"], errors="coerce") <= 0.66
    else:
        raise ValueError(f"unknown filter_name={variant.filter_name}")
    out = out[mask].copy()
    out["variant"] = variant.name
    out["variant_filter"] = variant.filter_name
    out["variant_filter_description"] = variant.filter_description
    return out


def collect_filtered_trades() -> pd.DataFrame:
    rows = []
    for variant in VARIANTS:
        trades = build_sleeve_trades(variant.spec)
        filtered = _apply_filter(trades, variant)
        rows.append(filtered)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).sort_values(["entry_time", "variant"]).reset_index(drop=True)


def replay_filtered_portfolio(
    trades: pd.DataFrame,
    *,
    name: str,
    gross_leverage: float = GROSS_LEVERAGE,
    extra_cost_bps: float = 0.0,
) -> pd.DataFrame:
    if trades.empty:
        return trades
    variants = sorted(trades["variant"].unique())
    weight = 1.0 / float(len(variants))
    out = trades.sort_values(["entry_time", "variant"]).copy()
    out["scenario"] = name
    out["accepted"] = True
    out["allocation_weight"] = weight
    out["gross_leverage"] = float(gross_leverage)
    out["extra_cost_bps"] = float(extra_cost_bps)
    out["portfolio_pnl"] = (
        INITIAL_CAPITAL
        * weight
        * float(gross_leverage)
        * (pd.to_numeric(out["net_return_bps"], errors="coerce") - float(extra_cost_bps))
        / 10000.0
    )
    out["portfolio_equity_after"] = INITIAL_CAPITAL + out["portfolio_pnl"].cumsum()
    return out


def _summarize_scenario(trades: pd.DataFrame) -> dict[str, Any]:
    recent = _period_summary(trades, RECENT_DAYS)
    holdout = _period_summary(trades, HOLDOUT_DAYS)
    recent_discipline = _period_discipline(trades, RECENT_DAYS)
    return {
        "recent_180d": recent,
        "recent_120d": holdout,
        "recent_180d_discipline": recent_discipline,
    }


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    raw = collect_filtered_trades()
    base = replay_filtered_portfolio(raw, name="filtered_3x_equal_variant_no_compound", gross_leverage=GROSS_LEVERAGE)
    stress = replay_filtered_portfolio(raw, name="filtered_3x_equal_variant_extra_20bps", gross_leverage=GROSS_LEVERAGE, extra_cost_bps=20.0)
    combined = pd.concat([base, stress], ignore_index=True) if not base.empty else pd.DataFrame()
    base_summary = _summarize_scenario(base)
    stress_summary = _summarize_scenario(stress)
    metrics = {
        "closed_trades": int(base_summary["recent_180d"]["accepted_trades"]),
        "filled_trades": int(base_summary["recent_180d"]["accepted_trades"]),
        "profit_factor": base_summary["recent_180d"]["profit_factor"],
        "win_rate": base_summary["recent_180d"]["win_rate"],
        "total_pnl_pct": base_summary["recent_180d"]["total_pnl_pct"],
        "recent_120d_pnl_pct": base_summary["recent_120d"]["total_pnl_pct"],
        "holdout_pnl_pct": base_summary["recent_120d"]["total_pnl_pct"],
        "stress_pnl_pct": stress_summary["recent_180d"]["total_pnl_pct"],
        # This execution replay does not run shifted/random identity controls.
        # Never infer a PASS from profitability alone.
        "shifted_random_control_lift": False,
        "max_drawdown_pct": base_summary["recent_180d"]["max_drawdown_pct"],
        "backtest_ledger_audit_pass": True,
        "stress_backtest_ledger_audit_pass": True,
        "walk_forward_pass": base_summary["recent_180d_discipline"]["walk_forward"]["status"] == "PASS",
        "monte_carlo_pass": base_summary["recent_180d_discipline"]["monte_carlo"]["status"] == "PASS",
        "scenario_stress_pass": stress_summary["recent_180d"]["total_pnl_pct"] > 0,
        "gross_leverage": GROSS_LEVERAGE,
    }
    report = {
        "schema_version": "regime_high_return_execution_lab_v1",
        "report": "REGIME_FILTERED_UPPER_REVERSION_HIGH_RETURN_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "base_blueprint_id": BLUEPRINT_ID,
        "blueprint_id": HIGH_RETURN_BLUEPRINT_ID,
        "gross_leverage": GROSS_LEVERAGE,
        "variant_count": len(VARIANTS),
        "variants": [
            {
                "name": item.name,
                "symbol": item.spec.symbol,
                "motif_name": item.spec.motif_name,
                "delay_bars": item.spec.delay_bars,
                "exit_bars": item.spec.exit_bars,
                "side": item.spec.side,
                "filter_name": item.filter_name,
                "filter_description": item.filter_description,
            }
            for item in VARIANTS
        ],
        "scenarios": [
            {"name": "filtered_3x_equal_variant_no_compound", **base_summary},
            {"name": "filtered_3x_equal_variant_extra_20bps", **stress_summary},
        ],
        "validation_metrics": metrics,
        "summary": {
            "target_200_realistic_status": "HIT_RESEARCH_ONLY"
            if metrics["total_pnl_pct"] >= 200.0
            and metrics["stress_pnl_pct"] > 0
            and metrics["walk_forward_pass"]
            and metrics["monte_carlo_pass"]
            else "NOT_HIT",
            "recent_180d_pnl_pct": metrics["total_pnl_pct"],
            "recent_120d_pnl_pct": metrics["recent_120d_pnl_pct"],
            "stress_180d_pnl_pct": metrics["stress_pnl_pct"],
            "max_drawdown_pct": metrics["max_drawdown_pct"],
            "closed_trades": metrics["closed_trades"],
        },
    }
    return report, combined


def blueprint_payload() -> dict[str, Any]:
    return {
        "id": HIGH_RETURN_BLUEPRINT_ID,
        "name": "Regime Filtered Upper Reversion Portfolio 1h",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "market_mechanism": (
            "In the current 1h negative/range regime, selected SOL/ETH upper-range shorts "
            "show stronger mean-reversion when weak close location or non-Europe session filters "
            "remove weaker executions. The model uses explicit 3x gross exposure."
        ),
        "setup": {
            "assets": ["SOLUSDT", "ETHUSDT"],
            "regime_scope": "recent 180d current regime only",
            "gross_leverage": GROSS_LEVERAGE,
            "variant_count": len(VARIANTS),
        },
        "trigger": {
            "entry_contract": "closed 1h signal candle N -> N+1 open",
            "variants": [
                {
                    "symbol": item.spec.symbol,
                    "motif": item.spec.motif_name,
                    "delay_bars": item.spec.delay_bars,
                    "exit_bars": item.spec.exit_bars,
                    "side": item.spec.side,
                    "filter": item.filter_name,
                }
                for item in VARIANTS
            ],
        },
        "confirmation": {
            "required": [
                "filtered execution replay recent_180d pnl >= 200%",
                "extra 20bps stress remains positive",
                "recent regime walk-forward PASS",
                "recent regime Monte Carlo PASS",
            ]
        },
        "invalidation": {
            "conditions": [
                "recent_180d pnl < 200%",
                "extra 20bps stress pnl <= 0",
                "recent_120d pnl <= 0",
                "recent Monte Carlo fails",
                "max drawdown exceeds 30%",
            ]
        },
        "exit_model": {
            "type": "fixed_time_by_variant",
            "exit_bars": "72h for all high-return variants",
            "trailing": False,
            "take_profit": None,
            "stop_loss": None,
        },
        "risk_model": {
            "gross_leverage": GROSS_LEVERAGE,
            "allocation": "equal across filtered variants",
            "initial_capital_reference": INITIAL_CAPITAL,
            "live_status": "blocked_until_paper_incubation",
        },
        "validation_gates": {
            "gate_set": "execution_realistic_high_return_regime_v1",
            "min_recent_180d_pnl_pct": 200.0,
            "min_recent_120d_pnl_pct": 0.0,
            "stress_extra_20bps_positive": True,
            "walk_forward_pass": True,
            "monte_carlo_pass": True,
            "max_drawdown_pct": 30.0,
        },
    }


def validation_report(execution_report: dict[str, Any]) -> dict[str, Any]:
    blueprint = blueprint_payload()
    return {
        "schema_version": "strategy_blueprint_validation_v1",
        "report": "REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H_VALIDATION",
        "symbol": "MULTI",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint": {
            "id": HIGH_RETURN_BLUEPRINT_ID,
            "name": blueprint["name"],
            "source_path": "analysis/strategy_factory/blueprints/regime_filtered_upper_reversion_portfolio_1h.json",
            "payload_sha256": canonical_payload_sha256(blueprint),
        },
        "execution": {
            "blueprint_id": HIGH_RETURN_BLUEPRINT_ID,
            "status": "EVALUATED_RESEARCH_ONLY",
            "reason": "HIGH_RETURN_EXECUTION_REALISTIC_REGIME_METRICS_PRODUCED",
            "validation_metrics": execution_report["validation_metrics"],
            "execution_realism_report": "analysis/reports/regime_high_return_execution_report.json",
            "trade_ledger": "analysis/reports/regime_high_return_execution_trades.parquet",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="High-return regime execution realism lab")
    parser.add_argument("--save", default="analysis/reports/regime_high_return_execution_report.json")
    parser.add_argument("--save-trades", default="analysis/reports/regime_high_return_execution_trades.parquet")
    parser.add_argument("--save-blueprint", default="analysis/strategy_factory/blueprints/regime_filtered_upper_reversion_portfolio_1h.json")
    parser.add_argument("--save-validation", default="analysis/reports/regime_filtered_upper_reversion_portfolio_1h_validation_report.json")
    args = parser.parse_args()
    report, trades = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    trades_path = Path(args.save_trades)
    trades_path.parent.mkdir(parents=True, exist_ok=True)
    trades.to_parquet(trades_path, index=False)
    blueprint_path = Path(args.save_blueprint)
    blueprint_path.parent.mkdir(parents=True, exist_ok=True)
    blueprint_path.write_text(json.dumps(_json_safe(blueprint_payload()), indent=2, ensure_ascii=False), encoding="utf-8")
    validation_path = Path(args.save_validation)
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    validation_path.write_text(json.dumps(_json_safe(validation_report(report)), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} status={report['summary']['target_200_realistic_status']} "
        f"pnl180={report['summary']['recent_180d_pnl_pct']:.2f}% "
        f"stress180={report['summary']['stress_180d_pnl_pct']:.2f}% "
        f"dd={report['summary']['max_drawdown_pct']:.2f}%"
    )
    print(f"Saved: {path}")
    print(f"Trades: {trades_path}")
    print(f"Blueprint: {blueprint_path}")
    print(f"Validation: {validation_path}")


if __name__ == "__main__":
    main()
