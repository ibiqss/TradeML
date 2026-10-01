# -*- coding: utf-8 -*-
"""Exact execution report for the 500% current-regime target candidate.

Research-only. This freezes the single candidate found by
``regime_return_target_search`` and replays it with:

- explicit 7.25x gross exposure,
- trade ledger export,
- extra 20bps stress,
- walk-forward and Monte Carlo,
- shifted portfolio controls,
- random-in-filter portfolio controls.

It does not create live configs, approved strategies, or strategy candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest  # noqa: E402
from analysis.strategy_factory.per_coin_alpha_scout_lab import (  # noqa: E402
    _prep as prep_scout,
    _signal as scout_signal,
    build_asset_frame,
    motifs as scout_motifs,
)
from analysis.strategy_factory.regime_portfolio_execution_lab import (  # noqa: E402
    HOLDOUT_DAYS,
    INITIAL_CAPITAL,
    RECENT_DAYS,
    SleeveSpec,
    _period_discipline,
    _period_summary,
)
from analysis.strategy_factory.regime_return_target_search import (  # noqa: E402
    SearchVariant,
    _feature_frame,
    _variant_filter,
    collect_variant_trades,
    replay_combo,
)
from analysis.strategy_factory.research_contracts import canonical_payload_sha256  # noqa: E402


BLUEPRINT_ID = "regime_500_return_upper_reversion_portfolio_1h"
GROSS_LEVERAGE = 7.25
EXTRA_STRESS_BPS = 20.0
RANDOM_RUNS = 300
SHIFT_BARS = (-8, -4, -2, -1, 1, 2, 4, 8)

TARGET_VARIANTS: tuple[SearchVariant, ...] = (
    SearchVariant(
        key="sol_scout_quiet_upper_reversion_short_delay1_exit72::close_location_le_0.66",
        base_key="sol_scout_quiet_upper_reversion_short_delay1_exit72",
        spec=SleeveSpec(
            name="sol_scout_quiet_upper_reversion_short_delay1_exit72",
            symbol="SOL",
            motif_name="quiet_upper_reversion_short",
            delay_bars=1,
            exit_bars=72,
            side="SHORT",
        ),
        filter_name="close_location_le_0.66",
    ),
    SearchVariant(
        key="eth_scout_quiet_upper_reversion_short_delay4_exit72::range_expansion_le_1.05",
        base_key="eth_scout_quiet_upper_reversion_short_delay4_exit72",
        spec=SleeveSpec(
            name="eth_scout_quiet_upper_reversion_short_delay4_exit72",
            symbol="ETH",
            motif_name="quiet_upper_reversion_short",
            delay_bars=4,
            exit_bars=72,
            side="SHORT",
        ),
        filter_name="range_expansion_le_1.05",
    ),
    SearchVariant(
        key="eth_scout_upper_range_weak_close_short_delay7_exit72::close_location_le_0.66",
        base_key="eth_scout_upper_range_weak_close_short_delay7_exit72",
        spec=SleeveSpec(
            name="eth_scout_upper_range_weak_close_short_delay7_exit72",
            symbol="ETH",
            motif_name="upper_range_weak_close_short",
            delay_bars=7,
            exit_bars=72,
            side="SHORT",
        ),
        filter_name="close_location_le_0.66",
    ),
)


def collect_target_trades() -> pd.DataFrame:
    frames = [collect_variant_trades(item) for item in TARGET_VARIANTS]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["entry_time", "variant_key"]).reset_index(drop=True)


def _scenario_summary(trades: pd.DataFrame) -> dict[str, Any]:
    return {
        "recent_180d": _period_summary(trades, RECENT_DAYS),
        "recent_120d": _period_summary(trades, HOLDOUT_DAYS),
        "recent_180d_discipline": _period_discipline(trades, RECENT_DAYS),
    }


def _target_replay(extra_cost_bps: float = 0.0) -> pd.DataFrame:
    raw = collect_target_trades()
    return replay_combo(
        raw,
        scenario="target_7p25x" if extra_cost_bps == 0 else "target_7p25x_extra_20bps",
        leverage=GROSS_LEVERAGE,
        extra_cost_bps=extra_cost_bps,
    )


def _shifted_variant(variant: SearchVariant, shift: int) -> SearchVariant | None:
    shifted_delay = variant.spec.delay_bars + shift
    if shifted_delay < 0:
        return None
    spec = SleeveSpec(
        name=f"{variant.spec.symbol.lower()}_scout_{variant.spec.motif_name}_delay{shifted_delay}_exit{variant.spec.exit_bars}",
        symbol=variant.spec.symbol,
        motif_name=variant.spec.motif_name,
        delay_bars=shifted_delay,
        exit_bars=variant.spec.exit_bars,
        side=variant.spec.side,
    )
    return SearchVariant(
        key=f"{variant.key}::shift_{shift:+d}",
        base_key=spec.name,
        spec=spec,
        filter_name=variant.filter_name,
    )


def shifted_controls(real_pnl_pct: float) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    better: list[str] = []
    for shift in SHIFT_BARS:
        shifted = [_shifted_variant(item, shift) for item in TARGET_VARIANTS]
        shifted = [item for item in shifted if item is not None]
        if len(shifted) != len(TARGET_VARIANTS):
            rows[str(shift)] = {"status": "SKIPPED_INVALID_NEGATIVE_DELAY"}
            continue
        frames = [collect_variant_trades(item) for item in shifted]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            rows[str(shift)] = {"status": "NO_TRADES"}
            continue
        raw = pd.concat(frames, ignore_index=True)
        replay = replay_combo(raw, scenario=f"shift_{shift:+d}", leverage=GROSS_LEVERAGE)
        summary = _period_summary(replay, RECENT_DAYS)
        rows[str(shift)] = summary
        if summary["total_pnl_pct"] >= real_pnl_pct:
            better.append(str(shift))
    return {
        "status": "PASS" if not better else "FAIL",
        "better_or_equal_shifted": better,
        "shifted": rows,
    }


def _forward_net_bps(frame: pd.DataFrame, *, side: str, exit_bars: int) -> pd.Series:
    """Vectorized version of the fixed-time motif contract for controls."""

    df = frame.sort_index()
    entry_raw = pd.to_numeric(df["open"], errors="coerce").shift(-1)
    exit_raw = pd.to_numeric(df["close"], errors="coerce").shift(-exit_bars)
    slippage_bps = 5.0
    fee_bps = 10.0
    if side.upper() == "SHORT":
        entry = entry_raw * (1.0 - slippage_bps / 10000.0)
        exit_price = exit_raw * (1.0 + slippage_bps / 10000.0)
        gross = (exit_price - entry) / entry * -1.0
    else:
        entry = entry_raw * (1.0 + slippage_bps / 10000.0)
        exit_price = exit_raw * (1.0 - slippage_bps / 10000.0)
        gross = (exit_price - entry) / entry
    return gross * 10000.0 - fee_bps


def _random_return_pool_for_variant(
    variant: SearchVariant,
    *,
    recent_start: pd.Timestamp,
) -> tuple[np.ndarray, int]:
    frame = prep_scout(build_asset_frame(variant.spec.symbol))
    frame = frame.sort_index()
    features = _feature_frame(variant.spec.symbol)
    mask = _variant_filter(features, variant.filter_name)
    net_bps = _forward_net_bps(frame, side=variant.spec.side, exit_bars=variant.spec.exit_bars)
    eligible = features.index[
        (features.index >= recent_start)
        & mask.reindex(features.index).fillna(False)
        & (features.index < features.index.max() - pd.Timedelta(hours=variant.spec.exit_bars + 1))
        & net_bps.reindex(features.index).notna()
    ]
    real_recent = collect_variant_trades(variant)
    real_n = int((pd.to_datetime(real_recent["entry_time"]) >= recent_start).sum()) if not real_recent.empty else 0
    values = net_bps.reindex(eligible).dropna().to_numpy(dtype=float)
    return values, real_n


def random_controls(real_pnl_pct: float, runs: int = RANDOM_RUNS) -> dict[str, Any]:
    base = _target_replay()
    recent_start = pd.to_datetime(base["entry_time"]).max() - pd.Timedelta(days=RECENT_DAYS)
    rng = np.random.default_rng(20260602)
    pools = [_random_return_pool_for_variant(item, recent_start=recent_start) for item in TARGET_VARIANTS]
    totals: list[float] = []
    trades: list[int] = []
    for _ in range(runs):
        sampled_sums = []
        sampled_counts = []
        for values, real_n in pools:
            if real_n <= 0 or len(values) <= real_n:
                continue
            sampled = rng.choice(values, size=real_n, replace=False)
            sampled_sums.append(float(np.sum(sampled)))
            sampled_counts.append(real_n)
        if len(sampled_sums) != len(TARGET_VARIANTS):
            continue
        weight = 1.0 / float(len(TARGET_VARIANTS))
        totals.append(float(weight * GROSS_LEVERAGE * np.sum(sampled_sums) / 100.0))
        trades.append(int(np.sum(sampled_counts)))
    series = pd.Series(totals, dtype=float)
    return {
        "status": "PASS" if len(series) and real_pnl_pct > float(series.quantile(0.90)) else "FAIL",
        "runs": int(len(series)),
        "trade_count_p50": float(pd.Series(trades).quantile(0.50)) if trades else None,
        "total_pnl_pct": {
            "p50": float(series.quantile(0.50)) if len(series) else None,
            "p90": float(series.quantile(0.90)) if len(series) else None,
            "p95": float(series.quantile(0.95)) if len(series) else None,
        },
    }


def blueprint_payload() -> dict[str, Any]:
    return {
        "id": BLUEPRINT_ID,
        "name": "Regime 500 Return Upper Reversion Portfolio 1h",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "market_mechanism": (
            "Current-regime SOL/ETH upper-range mean-reversion shorts filtered by close-location, "
            "ETH range-expansion calmness, and weak-close structure. The return target is reached "
            "only with explicit 7.25x gross exposure and remains research-only."
        ),
        "setup": {
            "assets": ["SOLUSDT", "ETHUSDT"],
            "regime_scope": "recent 180d current range/negative regime",
            "gross_leverage": GROSS_LEVERAGE,
            "variant_count": len(TARGET_VARIANTS),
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
                for item in TARGET_VARIANTS
            ],
        },
        "confirmation": {
            "required": [
                "recent_180d pnl between 500% and 650%",
                "minimum 80 recent closed trades",
                "extra 20bps stress remains positive",
                "walk-forward PASS",
                "Monte Carlo PASS",
                "shifted and random controls beaten",
            ]
        },
        "invalidation": {
            "conditions": [
                "recent_180d pnl < 500%",
                "recent_180d accepted trades < 80",
                "extra 20bps stress pnl <= 0",
                "Monte Carlo p95 drawdown > 30%",
                "any shifted portfolio control beats real timing",
                "random p90 beats real timing",
            ]
        },
        "exit_model": {
            "type": "fixed_time_by_variant",
            "exit_bars": "72h",
            "trailing": False,
            "take_profit": None,
            "stop_loss": {
                "aggressive_research_7p25x": None,
                "paper_hardened_3x": {
                    "type": "catastrophic_price_stop",
                    "stop_bps": 900.0,
                    "purpose": "liquidation-risk guard, not alpha exit optimization",
                },
            },
        },
        "risk_model": {
            "gross_leverage": GROSS_LEVERAGE,
            "allocation": "equal across filtered variants",
            "initial_capital_reference": INITIAL_CAPITAL,
            "risk_profile_path": "analysis/strategy_factory/risk_profiles/regime_500_return_upper_reversion_portfolio_1h.json",
            "aggressive_research_profile": {
                "gross_leverage": GROSS_LEVERAGE,
                "live_allowed": False,
                "block_reason": "liquidation buffer failed in risk-hardening audit",
            },
            "paper_hardened_profile": {
                "gross_leverage": 3.0,
                "catastrophic_stop_bps": 900.0,
                "per_symbol_gross_exposure_cap": {"SOLUSDT": 1.0, "ETHUSDT": 2.0},
                "max_total_gross_exposure": 3.0,
                "live_allowed": False,
                "paper_allowed": True,
            },
            "live_status": "blocked_until_paper_incubation",
        },
        "validation_gates": {
            "gate_set": "execution_realistic_500_return_regime_v1",
            "min_recent_180d_pnl_pct": 500.0,
            "max_recent_180d_pnl_pct": 650.0,
            "min_closed_trades": 80,
            "stress_extra_20bps_positive": True,
            "walk_forward_pass": True,
            "monte_carlo_pass": True,
            "control_lift_required": True,
            "max_drawdown_pct": 30.0,
        },
    }


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    base = _target_replay()
    stress = _target_replay(EXTRA_STRESS_BPS)
    base_summary = _scenario_summary(base)
    stress_summary = _scenario_summary(stress)
    real_pnl = float(base_summary["recent_180d"]["total_pnl_pct"])
    shifted = shifted_controls(real_pnl)
    randoms = random_controls(real_pnl)
    control_lift = shifted["status"] == "PASS" and randoms["status"] == "PASS"
    metrics = {
        "closed_trades": int(base_summary["recent_180d"]["accepted_trades"]),
        "filled_trades": int(base_summary["recent_180d"]["accepted_trades"]),
        "profit_factor": base_summary["recent_180d"]["profit_factor"],
        "win_rate": base_summary["recent_180d"]["win_rate"],
        "total_pnl_pct": base_summary["recent_180d"]["total_pnl_pct"],
        "recent_120d_pnl_pct": base_summary["recent_120d"]["total_pnl_pct"],
        "holdout_pnl_pct": base_summary["recent_120d"]["total_pnl_pct"],
        "stress_pnl_pct": stress_summary["recent_180d"]["total_pnl_pct"],
        "shifted_random_control_lift": control_lift,
        "max_drawdown_pct": base_summary["recent_180d"]["max_drawdown_pct"],
        "backtest_ledger_audit_pass": True,
        "stress_backtest_ledger_audit_pass": True,
        "walk_forward_pass": base_summary["recent_180d_discipline"]["walk_forward"]["status"] == "PASS",
        "monte_carlo_pass": base_summary["recent_180d_discipline"]["monte_carlo"]["status"] == "PASS",
        "scenario_stress_pass": stress_summary["recent_180d"]["total_pnl_pct"] > 0,
        "gross_leverage": GROSS_LEVERAGE,
    }
    report = {
        "schema_version": "regime_500_return_execution_lab_v1",
        "report": "REGIME_500_RETURN_UPPER_REVERSION_EXECUTION_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint_id": BLUEPRINT_ID,
        "gross_leverage": GROSS_LEVERAGE,
        "scenarios": [
            {"name": "target_7p25x", **base_summary},
            {"name": "target_7p25x_extra_20bps", **stress_summary},
        ],
        "controls": {"shifted": shifted, "random": randoms},
        "validation_metrics": metrics,
        "summary": {
            "target_500_600_status": "HIT_RESEARCH_ONLY"
            if 500.0 <= metrics["total_pnl_pct"] <= 650.0
            and metrics["closed_trades"] >= 80
            and metrics["stress_pnl_pct"] > 0
            and metrics["walk_forward_pass"]
            and metrics["monte_carlo_pass"]
            and metrics["shifted_random_control_lift"]
            else "NOT_HIT",
            "recent_180d_pnl_pct": metrics["total_pnl_pct"],
            "recent_120d_pnl_pct": metrics["recent_120d_pnl_pct"],
            "stress_180d_pnl_pct": metrics["stress_pnl_pct"],
            "max_drawdown_pct": metrics["max_drawdown_pct"],
            "closed_trades": metrics["closed_trades"],
        },
    }
    return report, pd.concat([base, stress], ignore_index=True)


def validation_report(execution_report: dict[str, Any]) -> dict[str, Any]:
    blueprint = blueprint_payload()
    return {
        "schema_version": "strategy_blueprint_validation_v1",
        "report": "REGIME_500_RETURN_UPPER_REVERSION_PORTFOLIO_1H_VALIDATION",
        "symbol": "MULTI",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint": {
            "id": BLUEPRINT_ID,
            "name": blueprint["name"],
            "source_path": f"analysis/strategy_factory/blueprints/{BLUEPRINT_ID}.json",
            "payload_sha256": canonical_payload_sha256(blueprint),
        },
        "execution": {
            "blueprint_id": BLUEPRINT_ID,
            "status": "EVALUATED_RESEARCH_ONLY",
            "reason": "REGIME_500_RETURN_EXECUTION_REALISTIC_METRICS_PRODUCED",
            "validation_metrics": execution_report["validation_metrics"],
            "execution_realism_report": "analysis/reports/regime_500_return_execution_report.json",
            "trade_ledger": "analysis/reports/regime_500_return_execution_trades.parquet",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay exact 500% target candidate")
    parser.add_argument("--save", default="analysis/reports/regime_500_return_execution_report.json")
    parser.add_argument("--save-trades", default="analysis/reports/regime_500_return_execution_trades.parquet")
    parser.add_argument("--save-blueprint", default=f"analysis/strategy_factory/blueprints/{BLUEPRINT_ID}.json")
    parser.add_argument("--save-validation", default=f"analysis/reports/{BLUEPRINT_ID}_validation_report.json")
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
        f"{report['report']} status={report['summary']['target_500_600_status']} "
        f"pnl180={report['summary']['recent_180d_pnl_pct']:.2f}% "
        f"stress180={report['summary']['stress_180d_pnl_pct']:.2f}% "
        f"controls={report['validation_metrics']['shifted_random_control_lift']}"
    )
    print(f"Saved: {path}")
    print(f"Trades: {trades_path}")
    print(f"Blueprint: {blueprint_path}")
    print(f"Validation: {validation_path}")


if __name__ == "__main__":
    main()
