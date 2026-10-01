# -*- coding: utf-8 -*-
"""Cross-asset alpha stack lab for 1h research.

This is a research-only accounting layer. It combines already discovered
motif sleeves across SOL/BTC/ETH and makes a hard distinction between
capital-normalized returns and full-notional stacked sleeve returns.

It does not create blueprints, approved strategies, strategy candidates, or
live configs.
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

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    ASSET_DELAYS,
    _monte_carlo,
    _pnl_series,
    _scenario_stress,
    _signal_for,
    _walk_forward,
    summarize_pnl,
)
from analysis.strategy_factory.accepted_forced_flow_lab import _json_safe, build_frames as build_forced_flow_frames  # noqa: E402
from analysis.strategy_factory.event_study_core import EventStudyConfig, event_index, pnl_for_events  # noqa: E402
from analysis.strategy_factory.range_extreme_portfolio_lab import (  # noqa: E402
    _active_rules,
    _hidden_contextual_first_rules,
    _non_overlap_portfolio,
    _run_rule_set,
    _summarize,
    build_rules,
)
from analysis.strategy_factory.recent_regime_edge_search import (  # noqa: E402
    _motifs as recent_regime_motifs,
    _pnl as recent_regime_pnl,
    _signal as recent_regime_signal,
)
from analysis.strategy_factory.per_coin_alpha_scout_lab import (  # noqa: E402
    _pnl as scout_pnl,
    _prep as prep_scout,
    _signal as scout_signal,
    motifs as scout_motifs,
)
from analysis.strategy_factory.relative_failure_timing_repair import (  # noqa: E402
    _pnl as relative_pnl,
    _prep as prep_relative,
    variants as relative_variants,
)
from analysis.strategy_factory.new_mine_edge_search import build_frames as build_relative_frames  # noqa: E402
from analysis.strategy_factory.sniper_timing_diagnostics import build_asset_frame  # noqa: E402


RECENT_DAYS = 180
HOLDOUT_DAYS = 120
MIN_RECENT_TRADES = 80
MIN_RECENT_PF = 1.20
MIN_REGIME_TRADES = 40
MIN_REGIME_PF = 1.25


def _strict_gate(
    status: str,
    recent: dict[str, Any],
    holdout: dict[str, Any],
    pnl: pd.Series | None = None,
    recent_start: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Classify a sleeve before it is allowed into headline portfolio accounting."""
    reasons = []
    if recent.get("trades", 0) < MIN_RECENT_TRADES:
        reasons.append("recent_trades_lt_80")
    if recent.get("profit_factor", 0.0) < MIN_RECENT_PF:
        reasons.append("recent_pf_lt_1.20")
    if recent.get("return_pct_noncomp", 0.0) <= 0.0:
        reasons.append("recent_180d_not_positive")
    if holdout.get("return_pct_noncomp", 0.0) <= 0.0:
        reasons.append("recent_120d_not_positive")
    if "CONTROLS_FAIL" in status or "SHIFTED_CONTROL_FAIL" in status or "SHIFT_COMPETITIVE" in status:
        reasons.append("control_or_shift_gate_failed")
    if "CONTROLS_PASS" not in status and "SCOUT_EDGE_CONTROLS_PASS" not in status:
        reasons.append("controls_not_proven")
    gauntlet = {
        "walk_forward_recent": {"status": "NOT_RUN"},
        "monte_carlo_recent": {"status": "NOT_RUN"},
        "scenario_stress_recent": {"status": "NOT_RUN"},
    }
    if pnl is not None and recent_start is not None:
        recent_pnl = pnl[pnl.index >= recent_start].sort_index()
        gauntlet = {
            "walk_forward_recent": _walk_forward(recent_pnl, windows=6),
            "monte_carlo_recent": _monte_carlo(recent_pnl, runs=500),
            "scenario_stress_recent": _scenario_stress(recent_pnl),
        }
        if gauntlet["walk_forward_recent"]["status"] != "PASS":
            reasons.append("walk_forward_recent_failed")
        if gauntlet["monte_carlo_recent"]["status"] != "PASS":
            reasons.append("monte_carlo_recent_failed")
        if gauntlet["scenario_stress_recent"]["status"] != "PASS":
            reasons.append("scenario_stress_recent_failed")
    passed = not reasons
    return {
        "passed": passed,
        "tier": "STRICT_CORE" if passed else "REPAIR_OR_REJECT",
        "reasons": reasons,
        "gauntlet": gauntlet,
    }


def _regime_specialist_gate(strict_gate: dict[str, Any], status: str, recent: dict[str, Any], holdout: dict[str, Any]) -> dict[str, Any]:
    """Current-regime gate: narrower than all-weather, but still control/stress guarded."""
    reasons = []
    if recent.get("trades", 0) < MIN_REGIME_TRADES:
        reasons.append("regime_trades_lt_40")
    if recent.get("profit_factor", 0.0) < MIN_REGIME_PF:
        reasons.append("regime_pf_lt_1.25")
    if recent.get("return_pct_noncomp", 0.0) <= 0.0:
        reasons.append("regime_180d_not_positive")
    if holdout.get("return_pct_noncomp", 0.0) <= 0.0:
        reasons.append("regime_120d_not_positive")
    if "CONTROLS_FAIL" in status or "SHIFTED_CONTROL_FAIL" in status or "SHIFT_COMPETITIVE" in status:
        reasons.append("control_or_shift_gate_failed")
    if "CONTROLS_PASS" not in status and "SCOUT_EDGE_CONTROLS_PASS" not in status:
        reasons.append("controls_not_proven")

    gauntlet = strict_gate.get("gauntlet", {})
    wf = gauntlet.get("walk_forward_recent", {})
    mc = gauntlet.get("monte_carlo_recent", {})
    stress = gauntlet.get("scenario_stress_recent", {})
    if int(wf.get("positive_windows", 0) or 0) < 3:
        reasons.append("regime_walk_forward_lt_3_positive_windows")
    mc_p05 = (mc.get("bootstrap_final_total_bps") or {}).get("p05")
    if mc_p05 is None or mc_p05 <= 0:
        reasons.append("regime_monte_carlo_p05_not_positive")
    if stress.get("status") != "PASS":
        reasons.append("regime_stress_failed")

    passed = not reasons
    return {
        "passed": passed,
        "tier": "REGIME_SPECIALIST" if passed else "REGIME_REPAIR_OR_REJECT",
        "reasons": reasons,
        "criteria": {
            "recent_days": RECENT_DAYS,
            "holdout_days": HOLDOUT_DAYS,
            "min_trades": MIN_REGIME_TRADES,
            "min_profit_factor": MIN_REGIME_PF,
            "min_recent_wf_positive_windows": 3,
            "mc_bootstrap_p05_must_be_positive": True,
            "scenario_stress_must_pass": True,
            "shifted_random_controls_must_pass": True,
        },
    }


def _series_stats(pnl_bps: pd.Series, start: pd.Timestamp | None = None) -> dict[str, Any]:
    sub = pnl_bps.sort_index()
    if sub.empty:
        out = summarize_pnl(np.array([], dtype=float))
        out["return_pct_noncomp"] = 0.0
        out["max_dd_pct_noncomp"] = 0.0
        return out
    if start is not None:
        sub = sub[sub.index >= start]
    if sub.empty:
        out = summarize_pnl(np.array([], dtype=float))
        out["return_pct_noncomp"] = 0.0
        out["max_dd_pct_noncomp"] = 0.0
        return out
    out = summarize_pnl(sub.to_numpy(dtype=float))
    out["return_pct_noncomp"] = float(sub.sum() / 100.0) if len(sub) else 0.0
    if len(sub):
        equity = 1.0 + (sub / 10000.0).cumsum()
        dd = (equity.cummax() - equity) / equity.cummax()
        out["max_dd_pct_noncomp"] = float(dd.max() * 100.0)
    else:
        out["max_dd_pct_noncomp"] = 0.0
    return out


def _range_sleeve(name: str, contextual: bool) -> dict[str, Any]:
    frame = build_forced_flow_frames()["SOL"]
    rules = build_rules(frame)
    selected = _hidden_contextual_first_rules(rules) if contextual else _active_rules(rules)
    trades = _non_overlap_portfolio(_run_rule_set(frame, selected)).copy()
    pnl = pd.Series(dtype=float)
    if not trades.empty:
        pnl = pd.Series(
            trades["pnl"].astype(float).to_numpy(),
            index=pd.to_datetime(trades["signal_time"]),
        ).sort_index()
    return {
        "name": name,
        "symbol": "SOL",
        "family": "range_extreme",
        "validation_status": "RECENT_EDGE_RESEARCH_ONLY_SHIFT_COMPETITIVE",
        "pnl_bps": pnl,
    }


def _absorption_asset_sleeve(symbol: str) -> dict[str, Any]:
    frame = build_asset_frame(symbol)
    signal = _signal_for(symbol, frame)
    cfg = EventStudyConfig(horizon=16, side="LONG", cost_model="dynamic", random_runs=500)
    events = event_index(frame, signal, cfg.horizon)
    pnl = _pnl_series(frame, events, cfg).sort_index()
    return {
        "name": f"{symbol.lower()}_sell_absorption_reclaim_long_delayed",
        "symbol": symbol,
        "family": "cross_asset_absorption",
        "validation_status": "VALIDATION_READY_RESEARCH_ONLY" if symbol in {"SOL", "BTC"} else "RESEARCH_MORE",
        "pnl_bps": pnl,
    }


def _relative_sleeve(variant_name: str) -> dict[str, Any] | None:
    variants = {variant.name: variant for variant in relative_variants()}
    variant = variants.get(variant_name)
    if variant is None:
        return None
    frame = prep_relative(build_relative_frames()[variant.symbol])
    signal = variant.fn(frame).fillna(False).astype(bool)
    pnl = relative_pnl(frame, signal, variant.side, variant.exit_bars)
    return {
        "name": variant.name,
        "symbol": variant.symbol,
        "family": "relative_failure",
        "validation_status": "RESEARCH_MORE_CONTROLS_FAIL",
        "pnl_bps": pnl,
    }


def _recent_regime_sleeve(symbol: str, motif_name: str, delay: int, exit_bars: int, status: str) -> dict[str, Any] | None:
    motifs = {motif.name: motif for motif in recent_regime_motifs()}
    motif = motifs.get(motif_name)
    if motif is None:
        return None
    frame = build_asset_frame(symbol)
    signal = recent_regime_signal(frame, motif, delay)
    pnl = recent_regime_pnl(frame, signal, motif.side, exit_bars)
    return {
        "name": f"{symbol.lower()}_{motif_name}_delay{delay}_exit{exit_bars}",
        "symbol": symbol,
        "family": f"recent_regime::{motif_name}",
        "validation_status": status,
        "pnl_bps": pnl,
    }


def _scout_sleeve(symbol: str, motif_name: str, delay: int, exit_bars: int, status: str) -> dict[str, Any] | None:
    motifs = {motif.name: motif for motif in scout_motifs()}
    motif = motifs.get(motif_name)
    if motif is None:
        return None
    frame = prep_scout(build_asset_frame(symbol))
    signal = scout_signal(frame, motif, delay)
    pnl = scout_pnl(frame, signal, motif.side, exit_bars)
    return {
        "name": f"{symbol.lower()}_scout_{motif_name}_delay{delay}_exit{exit_bars}",
        "symbol": symbol,
        "family": f"per_coin_scout::{motif_name}",
        "validation_status": status,
        "pnl_bps": pnl,
    }


def build_sleeves() -> list[dict[str, Any]]:
    sleeves: list[dict[str, Any]] = [
        _range_sleeve("sol_range_extreme_base", contextual=False),
        _range_sleeve("sol_range_extreme_hidden_contextual", contextual=True),
    ]
    sleeves.extend(_absorption_asset_sleeve(symbol) for symbol in ASSET_DELAYS)
    for name in (
        "sol_precursor_relweak_higher_low_16h",
        "sol_precursor_relweak_recovery_close_20h",
        "eth_late_confirm_base_plus_8h_32h",
    ):
        sleeve = _relative_sleeve(name)
        if sleeve is not None:
            sleeves.append(sleeve)
    for args in (
        ("SOL", "sell_absorption_reclaim_long", 4, 12, "RECENT_EDGE_RESEARCH_ONLY_CONTROLS_PASS"),
        ("BTC", "upper_reject_no_asia_short", 4, 24, "RECENT_EDGE_RESEARCH_ONLY_CONTROLS_PASS"),
        ("BTC", "sell_absorption_reclaim_long", 3, 20, "RECENT_EDGE_RESEARCH_ONLY_CONTROLS_PASS"),
        ("ETH", "sell_absorption_reclaim_long", 0, 12, "RECENT_EDGE_RESEARCH_ONLY_CONTROLS_PASS"),
    ):
        sleeve = _recent_regime_sleeve(*args)
        if sleeve is not None:
            sleeves.append(sleeve)
    for args in (
        ("SOL", "upper_range_weak_close_short", 8, 72, "SCOUT_EDGE_CONTROLS_PASS"),
        ("SOL", "quiet_upper_reversion_short", 1, 72, "SCOUT_EDGE_CONTROLS_PASS"),
        ("SOL", "quiet_upper_reversion_short", 2, 20, "SCOUT_EDGE_CONTROLS_PASS"),
        ("SOL", "quiet_upper_reversion_short", 3, 24, "RESEARCH_MORE_SHIFTED_CONTROL_FAIL"),
        ("BTC", "upper_range_weak_close_short", 7, 72, "SCOUT_EDGE_CONTROLS_PASS"),
        ("BTC", "quiet_upper_reversion_short", 4, 48, "SCOUT_EDGE_CONTROLS_PASS"),
        ("BTC", "lower_flush_expansion_long", 1, 32, "SCOUT_EDGE_CONTROLS_PASS"),
        ("BTC", "delta_reversal_short", 5, 48, "SCOUT_EDGE_CONTROLS_PASS"),
        ("BTC", "trend_break_down_short", 7, 48, "SCOUT_EDGE_CONTROLS_PASS"),
        ("ETH", "quiet_upper_reversion_short", 4, 72, "SCOUT_EDGE_CONTROLS_PASS"),
        ("ETH", "upper_range_weak_close_short", 4, 72, "SCOUT_EDGE_CONTROLS_PASS"),
        ("ETH", "upper_range_weak_close_short", 7, 72, "SCOUT_EDGE_CONTROLS_PASS"),
        ("ETH", "quiet_upper_reversion_short", 4, 20, "SCOUT_EDGE_CONTROLS_PASS"),
        ("ETH", "quiet_upper_reversion_short", 1, 32, "RESEARCH_MORE_SHIFTED_CONTROL_FAIL"),
    ):
        sleeve = _scout_sleeve(*args)
        if sleeve is not None:
            sleeves.append(sleeve)
    return sleeves


def _combine(sleeves: list[dict[str, Any]], *, normalize: bool) -> pd.Series:
    rows = []
    divisor = float(len(sleeves)) if normalize and sleeves else 1.0
    for sleeve in sleeves:
        pnl = sleeve["pnl_bps"]
        for ts, value in pnl.items():
            rows.append({"timestamp": pd.Timestamp(ts), "pnl_bps": float(value) / divisor})
    if not rows:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="timestamp"))
    return pd.DataFrame(rows).groupby("timestamp")["pnl_bps"].sum().sort_index()


def _summarize_sleeve(sleeve: dict[str, Any], recent_start: pd.Timestamp, holdout_start: pd.Timestamp) -> dict[str, Any]:
    pnl = sleeve["pnl_bps"]
    recent = _series_stats(pnl, recent_start)
    holdout = _series_stats(pnl, holdout_start)
    return {
        "name": sleeve["name"],
        "symbol": sleeve["symbol"],
        "family": sleeve["family"],
        "validation_status": sleeve["validation_status"],
        "full": _series_stats(pnl),
        "recent_180d": recent,
        "recent_120d": holdout,
        "strict_gate": (strict_gate := _strict_gate(sleeve["validation_status"], recent, holdout, pnl, recent_start)),
        "regime_specialist_gate": _regime_specialist_gate(strict_gate, sleeve["validation_status"], recent, holdout),
    }


def _portfolio_block(name: str, sleeves: list[dict[str, Any]], recent_start: pd.Timestamp, holdout_start: pd.Timestamp) -> dict[str, Any]:
    full_notional = _combine(sleeves, normalize=False)
    normalized = _combine(sleeves, normalize=True)
    return {
        "name": name,
        "sleeves": [sleeve["name"] for sleeve in sleeves],
        "capital_normalized_equal_sleeves": {
            "full": _series_stats(normalized),
            "recent_180d": _series_stats(normalized, recent_start),
            "recent_120d": _series_stats(normalized, holdout_start),
            "walk_forward": _walk_forward(normalized),
        },
        "full_notional_sleeve_stack": {
            "full": _series_stats(full_notional),
            "recent_180d": _series_stats(full_notional, recent_start),
            "recent_120d": _series_stats(full_notional, holdout_start),
            "walk_forward": _walk_forward(full_notional),
        },
    }


def _per_symbol_portfolios(sleeves: list[dict[str, Any]], recent_start: pd.Timestamp, holdout_start: pd.Timestamp) -> dict[str, Any]:
    regime_by_symbol = {
        symbol: {
            sleeve["name"]
            for sleeve in _regime_specialist_sleeves(sleeves, recent_start, holdout_start)
            if sleeve["symbol"] == symbol
        }
        for symbol in ("SOL", "BTC", "ETH")
    }
    specs = {
        "SOL": {
            "regime_specialist": regime_by_symbol["SOL"],
            "robust": {
                "sol_range_extreme_hidden_contextual",
                "sol_sell_absorption_reclaim_long_delay4_exit12",
            },
            "stretch": {
                "sol_range_extreme_hidden_contextual",
                "sol_sell_absorption_reclaim_long_delay4_exit12",
                "sol_precursor_relweak_higher_low_16h",
                "sol_precursor_relweak_recovery_close_20h",
            },
            "max_research": {
                "sol_range_extreme_hidden_contextual",
                "sol_sell_absorption_reclaim_long_delay4_exit12",
                "sol_precursor_relweak_higher_low_16h",
                "sol_precursor_relweak_recovery_close_20h",
                "sol_scout_quiet_upper_reversion_short_delay3_exit24",
            },
        },
        "BTC": {
            "regime_specialist": regime_by_symbol["BTC"],
            "robust": {
                "btc_upper_reject_no_asia_short_delay4_exit24",
                "btc_sell_absorption_reclaim_long_delay3_exit20",
            },
            "stretch": {
                "btc_upper_reject_no_asia_short_delay4_exit24",
                "btc_sell_absorption_reclaim_long_delay3_exit20",
                "btc_sell_absorption_reclaim_long_delayed",
            },
            "max_research": {
                "btc_upper_reject_no_asia_short_delay4_exit24",
                "btc_sell_absorption_reclaim_long_delay3_exit20",
                "btc_sell_absorption_reclaim_long_delayed",
                "btc_scout_quiet_upper_reversion_short_delay4_exit48",
                "btc_scout_lower_flush_expansion_long_delay1_exit32",
                "btc_scout_delta_reversal_short_delay5_exit48",
                "btc_scout_trend_break_down_short_delay7_exit48",
            },
        },
        "ETH": {
            "regime_specialist": regime_by_symbol["ETH"],
            "robust": {
                "eth_sell_absorption_reclaim_long_delay0_exit12",
            },
            "stretch": {
                "eth_sell_absorption_reclaim_long_delay0_exit12",
                "eth_late_confirm_base_plus_8h_32h",
                "eth_sell_absorption_reclaim_long_delayed",
            },
            "max_research": {
                "eth_sell_absorption_reclaim_long_delay0_exit12",
                "eth_late_confirm_base_plus_8h_32h",
                "eth_sell_absorption_reclaim_long_delayed",
                "eth_scout_quiet_upper_reversion_short_delay1_exit32",
            },
        },
    }
    by_name = {sleeve["name"]: sleeve for sleeve in sleeves}
    out = {}
    for symbol, groups in specs.items():
        out[symbol] = {}
        for group_name, names in groups.items():
            selected = [by_name[name] for name in names if name in by_name]
            out[symbol][group_name] = _portfolio_block(
                f"{symbol.lower()}_{group_name}",
                selected,
                recent_start,
                holdout_start,
            )
            stack_ret = out[symbol][group_name]["full_notional_sleeve_stack"]["recent_180d"]["return_pct_noncomp"]
            out[symbol][group_name]["target_200_status"] = "HIT" if stack_ret >= 200.0 else "NOT_HIT"
    return out


def _strict_core_sleeves(sleeves: list[dict[str, Any]], recent_start: pd.Timestamp, holdout_start: pd.Timestamp) -> list[dict[str, Any]]:
    selected = []
    for sleeve in sleeves:
        recent = _series_stats(sleeve["pnl_bps"], recent_start)
        holdout = _series_stats(sleeve["pnl_bps"], holdout_start)
        gate = _strict_gate(sleeve["validation_status"], recent, holdout, sleeve["pnl_bps"], recent_start)
        if gate["passed"]:
            selected.append(sleeve)
    return selected


def _regime_specialist_sleeves(sleeves: list[dict[str, Any]], recent_start: pd.Timestamp, holdout_start: pd.Timestamp) -> list[dict[str, Any]]:
    selected = []
    for sleeve in sleeves:
        recent = _series_stats(sleeve["pnl_bps"], recent_start)
        holdout = _series_stats(sleeve["pnl_bps"], holdout_start)
        strict = _strict_gate(sleeve["validation_status"], recent, holdout, sleeve["pnl_bps"], recent_start)
        regime = _regime_specialist_gate(strict, sleeve["validation_status"], recent, holdout)
        if regime["passed"]:
            selected.append(sleeve)
    return selected


def build_report() -> dict[str, Any]:
    sleeves = build_sleeves()
    data_ends = [build_asset_frame(symbol).index.max() for symbol in ASSET_DELAYS]
    latest_end = max(data_ends) if data_ends else pd.Timestamp.now(tz="UTC")
    recent_start = latest_end - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = latest_end - pd.Timedelta(days=HOLDOUT_DAYS)
    sleeve_rows = [_summarize_sleeve(sleeve, recent_start, holdout_start) for sleeve in sleeves]

    strict_core = _strict_core_sleeves(sleeves, recent_start, holdout_start)
    regime_specialists = _regime_specialist_sleeves(sleeves, recent_start, holdout_start)
    robust = strict_core
    stretch = robust + [
        sleeve
        for sleeve in sleeves
        if sleeve["name"] in {
            "sol_precursor_relweak_higher_low_16h",
            "eth_late_confirm_base_plus_8h_32h",
        }
    ]
    portfolios = [
        _portfolio_block("strict_core_controls_pass_only", strict_core, recent_start, holdout_start),
        _portfolio_block("regime_specialist_current_regime_only", regime_specialists, recent_start, holdout_start),
        _portfolio_block("research_repair_watchlist_not_headline", stretch, recent_start, holdout_start),
    ]
    per_symbol = _per_symbol_portfolios(sleeves, recent_start, holdout_start)
    regime_goal_by_symbol = {
        symbol: groups["regime_specialist"]["full_notional_sleeve_stack"]["recent_180d"]["return_pct_noncomp"]
        for symbol, groups in per_symbol.items()
    }
    regime_goal_total = float(sum(regime_goal_by_symbol.values()))
    regime_goal_hit = all(value >= 200.0 for value in regime_goal_by_symbol.values()) and regime_goal_total >= 600.0
    strict_stack = portfolios[0]
    best_stack = strict_stack
    return {
        "schema_version": "cross_asset_alpha_stack_lab_v1",
        "report": "SOL_BTC_ETH_1H_CROSS_ASSET_ALPHA_STACK",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "accounting_warning": (
            "capital_normalized_equal_sleeves is account-normalized. "
            "full_notional_sleeve_stack assumes each sleeve can use full notional; "
            "that is gross exposure, not a free account return. "
            "Only strict_gate.passed sleeves are allowed in strict_core_controls_pass_only; "
            "failed or shifted-competitive sleeves are repair/watchlist only."
        ),
        "sleeves": sleeve_rows,
        "portfolios": portfolios,
        "per_symbol_portfolios": per_symbol,
        "summary": {
            "headline_stack": strict_stack["name"],
            "headline_full_notional_recent_180d_pct": strict_stack["full_notional_sleeve_stack"]["recent_180d"]["return_pct_noncomp"],
            "headline_capital_normalized_recent_180d_pct": strict_stack["capital_normalized_equal_sleeves"]["recent_180d"]["return_pct_noncomp"],
            "best_research_stack_not_headline": max(
                portfolios,
                key=lambda row: row["full_notional_sleeve_stack"]["recent_180d"]["return_pct_noncomp"],
            )["name"],
            "target_200_status": (
                "HIT_ONLY_AS_FULL_NOTIONAL_STACK"
                if strict_stack["full_notional_sleeve_stack"]["recent_180d"]["return_pct_noncomp"] >= 200.0
                else "NOT_HIT"
            ),
            "per_symbol_target_200": {
                symbol: {
                    group: block["target_200_status"]
                    for group, block in groups.items()
                }
                for symbol, groups in per_symbol.items()
            },
            "strict_core_sleeves": [sleeve["name"] for sleeve in strict_core],
            "strict_core_count": len(strict_core),
            "regime_specialist_sleeves": [sleeve["name"] for sleeve in regime_specialists],
            "regime_specialist_count": len(regime_specialists),
            "discarded_from_headline_count": len(sleeves) - len(strict_core),
            "regime_goal": {
                "definition": "Each symbol's regime_specialist basket must clear 200% recent_180d full-notional return; combined total must clear 600%.",
                "status": "HIT_RESEARCH_ONLY" if regime_goal_hit else "NOT_HIT",
                "per_symbol_recent_180d_full_notional_pct": regime_goal_by_symbol,
                "combined_recent_180d_full_notional_pct": regime_goal_total,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-asset alpha stack lab")
    parser.add_argument("--save", default="analysis/reports/cross_asset_alpha_stack_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} target={report['summary']['target_200_status']} "
        f"headline={report['summary']['headline_stack']} "
        f"full_notional_180d={report['summary']['headline_full_notional_recent_180d_pct']:.2f}% "
        f"normalized_180d={report['summary']['headline_capital_normalized_recent_180d_pct']:.2f}%"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
