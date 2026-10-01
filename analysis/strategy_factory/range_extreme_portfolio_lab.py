# -*- coding: utf-8 -*-
"""SOL 1h recent range-extreme portfolio lab.

This lab combines the strongest recent range-top short motifs with a
path-dependent lower-flush long that only contributes when the short motifs are
not already in a trade. The result is research-only and regime-conditional; it
does not create a strategy candidate, approved strategy, or live config.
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

from analysis.strategy_factory.accepted_forced_flow_lab import _json_safe, _motif_config, build_frames  # noqa: E402
from analysis.strategy_factory.motif_backtest import run_motif_backtest  # noqa: E402


RECENT_DAYS = 180
HOLDOUT_DAYS = 120
INITIAL_CAPITAL = 10_000.0
RANDOM_RUNS = 60
RANDOM_SEED = 20260531


def build_rules(frame: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    range20 = (frame["high20_prev"] - frame["low20_prev"]).replace(0.0, np.nan)
    position20 = ((frame["close"] - frame["low20_prev"]) / range20).astype(float)
    mid20 = (frame["high20_prev"] + frame["low20_prev"]) / 2.0
    dist_mid_atr = (frame["close"] - mid20) / frame["atr14"].replace(0.0, np.nan)
    accepted_down = frame["accepted_down"].fillna(False).astype(bool)
    accepted_up = frame["accepted_up"].fillna(False).astype(bool)
    no_sell_spike = frame["agg_large_sell_quote_50k"] <= frame["large_sell_p90_240"]
    no_multi_sell = ~frame["multi_bar_sell_pressure"].fillna(False).astype(bool)
    prior6_low = frame["low"].rolling(6, min_periods=4).min().shift(1)

    quiet_midrange_arm = (
        (~accepted_down)
        & no_sell_spike
        & no_multi_sell
        & (frame["range_expansion_ratio"] <= 1.20)
        & position20.between(0.25, 0.85)
        & frame["close_location"].between(0.35, 0.85)
    )
    armed_recently = pd.Series(False, index=frame.index)
    for lag in range(1, 7):
        armed_recently |= quiet_midrange_arm.shift(lag).fillna(False)

    upper_weak_not_asia = (
        (~accepted_down)
        & (dist_mid_atr >= 1.0)
        & (frame["close_location"] <= 0.35)
        & (frame["session"] != "Asia")
    )
    quiet_then_early = (
        (~accepted_down)
        & (frame["close"] <= prior6_low)
        & (frame["close_location"] <= 0.50)
        & (frame["large_delta_6"] <= -0.06)
        & armed_recently
    )
    # Standalone this is weak in recent data; it is retained only as an
    # incremental no-position gap filler in the non-overlap portfolio.
    lower_flush_expansion = (
        (~accepted_up)
        & (frame["range_expansion_ratio"] >= 1.0)
        & (position20 <= 0.20)
        & (frame["large_delta_6"] <= -0.06)
    )
    hidden_distribution = (
        (~accepted_down)
        & (frame["close"] > frame["open"])
        & (frame["close_location"] >= 0.50)
        & (frame["large_delta_ratio_50k"] <= -0.10)
        & (frame["taker_buy_ratio"] <= 0.48)
    )
    hidden_distribution_contextual = hidden_distribution & (
        (frame["session"] == "Asia") | (position20 > 0.60)
    )
    return {
        "upper_weak_not_asia_short": ("SHORT", upper_weak_not_asia),
        "quiet_midrange_arm_then_early6_short": ("SHORT", quiet_then_early),
        "lower_flush_expansion_long": ("LONG", lower_flush_expansion),
        "hidden_distribution_rally_fade_short": ("SHORT", hidden_distribution),
        "hidden_distribution_contextual_short": ("SHORT", hidden_distribution_contextual),
    }


def _active_rules(rules: dict[str, tuple[str, pd.Series]]) -> dict[str, tuple[str, pd.Series]]:
    return {
        "upper_weak_not_asia_short": rules["upper_weak_not_asia_short"],
        "quiet_midrange_arm_then_early6_short": rules["quiet_midrange_arm_then_early6_short"],
        "lower_flush_expansion_long": rules["lower_flush_expansion_long"],
    }


def _hidden_first_rules(rules: dict[str, tuple[str, pd.Series]]) -> dict[str, tuple[str, pd.Series]]:
    return {
        "hidden_distribution_rally_fade_short": rules["hidden_distribution_rally_fade_short"],
        **_active_rules(rules),
    }


def _hidden_contextual_first_rules(rules: dict[str, tuple[str, pd.Series]]) -> dict[str, tuple[str, pd.Series]]:
    return {
        "hidden_distribution_contextual_short": rules["hidden_distribution_contextual_short"],
        **_active_rules(rules),
    }


def _run_rule(frame: pd.DataFrame, name: str, side: str, signal: pd.Series) -> pd.DataFrame:
    _, trades = run_motif_backtest(
        frame,
        signal.fillna(False).astype(bool),
        default_side=side,
        config=_motif_config(24),
    )
    trades = trades.copy()
    trades["rule"] = name
    return trades


def _non_overlap_portfolio(rule_trades: list[pd.DataFrame]) -> pd.DataFrame:
    if not rule_trades:
        return pd.DataFrame()
    all_trades = pd.concat(rule_trades, ignore_index=True).sort_values("signal_time")
    selected = []
    last_exit = pd.Timestamp.min
    for _, row in all_trades.iterrows():
        signal_time = pd.to_datetime(row["signal_time"])
        exit_time = pd.to_datetime(row["exit_time"])
        if signal_time > last_exit:
            selected.append(row)
            last_exit = exit_time
    return pd.DataFrame(selected)


def _run_rule_set(frame: pd.DataFrame, rules: dict[str, tuple[str, pd.Series]], *, shift: int = 0) -> list[pd.DataFrame]:
    out = []
    for name, (side, signal) in rules.items():
        shifted = signal.shift(shift).fillna(False).astype(bool) if shift else signal
        out.append(_run_rule(frame, name, side, shifted))
    return out


def _summarize(trades: pd.DataFrame, start: pd.Timestamp | None = None) -> dict[str, Any]:
    sub = trades.copy()
    if start is not None and not sub.empty:
        sub = sub[pd.to_datetime(sub["signal_time"]) >= start]
    if sub.empty:
        return {
            "trades": 0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "mfe_mae_ratio": None,
            "avg_net_bps": None,
            "max_drawdown_pct": 0.0,
        }
    pnl = sub["pnl"].astype(float)
    losses = abs(float(pnl[pnl < 0].sum()))
    equity = INITIAL_CAPITAL + pnl.cumsum()
    dd = ((equity.cummax() - equity) / equity.cummax()).fillna(0.0)
    avg_mae = float(sub["mae_bps"].mean())
    return {
        "trades": int(len(sub)),
        "total_pnl_pct": float(pnl.sum() / INITIAL_CAPITAL * 100.0),
        "profit_factor": float(pnl[pnl > 0].sum() / losses) if losses > 0 else None,
        "win_rate": float((pnl > 0).mean()),
        "mfe_mae_ratio": float(sub["mfe_bps"].mean() / avg_mae) if avg_mae > 0 else None,
        "avg_net_bps": float(sub["net_return_bps"].mean()),
        "max_drawdown_pct": float(dd.max() * 100.0),
    }


def _monthly(trades: pd.DataFrame, start: pd.Timestamp) -> dict[str, Any]:
    sub = trades.copy()
    if sub.empty:
        return {}
    sub = sub[pd.to_datetime(sub["signal_time"]) >= start].copy()
    if sub.empty:
        return {}
    sub["month"] = pd.to_datetime(sub["signal_time"]).dt.to_period("M")
    out = {}
    for month, group in sub.groupby("month"):
        out[str(month)] = {
            **_summarize(group),
            "rule_counts": {str(k): int(v) for k, v in group["rule"].value_counts().items()},
        }
    return out


def _shift_controls(frame: pd.DataFrame, rules: dict[str, tuple[str, pd.Series]], recent_start: pd.Timestamp, real_pnl: float) -> dict[str, Any]:
    shifted = {}
    better = []
    for shift in (-4, -2, -1, 1, 2, 4):
        trades = _non_overlap_portfolio(_run_rule_set(frame, rules, shift=shift))
        summary = _summarize(trades, recent_start)
        shifted[str(shift)] = summary
        if summary["total_pnl_pct"] >= real_pnl:
            better.append(str(shift))
    return {"better_shifted": better, "shifted": shifted}


def _random_controls(frame: pd.DataFrame, portfolio: pd.DataFrame, recent_start: pd.Timestamp) -> dict[str, Any]:
    recent_portfolio = portfolio[pd.to_datetime(portfolio["signal_time"]) >= recent_start].copy()
    if recent_portfolio.empty:
        return {"runs": 0, "status": "FAIL", "total_pnl_pct": {"p90": None}}

    side_counts = recent_portfolio["side"].value_counts().to_dict()
    eligible = frame.index[
        (frame.index >= recent_start)
        & (frame.index < frame.index.max() - pd.Timedelta(hours=25))
    ]
    total_needed = int(sum(side_counts.values()))
    if len(eligible) <= total_needed:
        return {"runs": 0, "status": "FAIL", "total_pnl_pct": {"p90": None}}

    rng = np.random.default_rng(RANDOM_SEED)
    totals = []
    for _ in range(RANDOM_RUNS):
        used = set()
        random_rule_trades = []
        for side, count in sorted(side_counts.items()):
            available = np.array([ts for ts in eligible.to_numpy() if ts not in used], dtype="datetime64[ns]")
            if len(available) < count:
                continue
            sampled = rng.choice(available, size=int(count), replace=False)
            used.update(sampled.tolist())
            signal = pd.Series(False, index=frame.index)
            signal.loc[pd.DatetimeIndex(sampled)] = True
            _, trades = run_motif_backtest(
                frame,
                signal,
                default_side=str(side),
                config=_motif_config(24),
            )
            trades = trades.copy()
            trades["rule"] = "random_" + str(side).lower()
            random_rule_trades.append(trades)
        if not random_rule_trades:
            continue
        random_portfolio = _non_overlap_portfolio(random_rule_trades)
        totals.append(_summarize(random_portfolio, recent_start)["total_pnl_pct"])

    vals = pd.Series(totals, dtype=float).dropna()
    if vals.empty:
        return {"runs": 0, "status": "FAIL", "total_pnl_pct": {"p90": None}}
    real = _summarize(portfolio, recent_start)["total_pnl_pct"]
    p90 = float(vals.quantile(0.90))
    return {
        "runs": int(len(vals)),
        "same_recent_trade_side_counts": {str(k): int(v) for k, v in side_counts.items()},
        "status": "PASS" if real > p90 else "FAIL",
        "total_pnl_pct": {
            "p10": float(vals.quantile(0.10)),
            "p50": float(vals.quantile(0.50)),
            "p90": p90,
            "p95": float(vals.quantile(0.95)),
        },
    }


def build_report() -> dict[str, Any]:
    frame = build_frames()["SOL"]
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)

    rules = build_rules(frame)
    active_rules = _active_rules(rules)
    rule_trades = []
    individual = []
    for name, (side, signal) in rules.items():
        trades = _run_rule(frame, name, side, signal)
        rule_trades.append(trades)
        individual.append(
            {
                "rule": name,
                "side": side,
                "signals_recent": int((signal.fillna(False).astype(bool) & (frame.index >= recent_start)).sum()),
                "full": _summarize(trades),
                "recent_180d": _summarize(trades, recent_start),
                "recent_120d": _summarize(trades, holdout_start),
            }
        )

    portfolio = _non_overlap_portfolio(_run_rule_set(frame, active_rules))
    recent = _summarize(portfolio, recent_start)
    holdout = _summarize(portfolio, holdout_start)
    full = _summarize(portfolio)
    shift_controls = _shift_controls(frame, active_rules, recent_start, recent["total_pnl_pct"])
    random_controls = _random_controls(frame, portfolio, recent_start)
    hidden_first_rules = _hidden_first_rules(rules)
    hidden_first_portfolio = _non_overlap_portfolio(_run_rule_set(frame, hidden_first_rules))
    hidden_first_recent = _summarize(hidden_first_portfolio, recent_start)
    hidden_first_controls = _shift_controls(
        frame,
        hidden_first_rules,
        recent_start,
        hidden_first_recent["total_pnl_pct"],
    )
    hidden_first_random = _random_controls(frame, hidden_first_portfolio, recent_start)
    hidden_contextual_rules = _hidden_contextual_first_rules(rules)
    hidden_contextual_portfolio = _non_overlap_portfolio(_run_rule_set(frame, hidden_contextual_rules))
    hidden_contextual_recent = _summarize(hidden_contextual_portfolio, recent_start)
    hidden_contextual_controls = _shift_controls(
        frame,
        hidden_contextual_rules,
        recent_start,
        hidden_contextual_recent["total_pnl_pct"],
    )
    hidden_contextual_random = _random_controls(frame, hidden_contextual_portfolio, recent_start)
    decision = "RANGE_EXTREME_RECENT_EDGE_RESEARCH_ONLY"
    if recent["total_pnl_pct"] < 100.0:
        decision = "RESEARCH_MORE_BELOW_TARGET"
    if full["profit_factor"] is None or full["profit_factor"] < 1.0:
        decision += "_FULL_HISTORY_WEAK"
    if shift_controls["better_shifted"]:
        decision += "_SHIFT_COMPETITIVE"
    if random_controls["status"] != "PASS":
        decision += "_RANDOM_FAIL"

    return {
        "schema_version": "range_extreme_portfolio_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "contract": "motif-native: closed 1h signal N -> N+1 open, fixed 24h exit, no compounding, single-position non-overlap portfolio",
        "rules": individual,
        "portfolio": {
            "priority": [
                "upper_weak_not_asia_short",
                "quiet_midrange_arm_then_early6_short",
                "lower_flush_expansion_long",
            ],
            "full": full,
            "recent_180d": recent,
            "recent_120d": holdout,
            "shift_controls_recent": shift_controls,
            "random_controls_recent": random_controls,
            "timing_repair_variants": {
                "hidden_distribution_first": {
                    "priority": [
                        "hidden_distribution_rally_fade_short",
                        "upper_weak_not_asia_short",
                        "quiet_midrange_arm_then_early6_short",
                        "lower_flush_expansion_long",
                    ],
                    "recent_180d": hidden_first_recent,
                    "recent_120d": _summarize(hidden_first_portfolio, holdout_start),
                    "full": _summarize(hidden_first_portfolio),
                    "shift_controls_recent": hidden_first_controls,
                    "random_controls_recent": hidden_first_random,
                    "decision_note": (
                        "Improves 180d PnL and removes better shifted controls, "
                        "but weakens the 120d holdout versus the active base portfolio."
                    ),
                },
                "hidden_distribution_contextual_first": {
                    "priority": [
                        "hidden_distribution_contextual_short",
                        "upper_weak_not_asia_short",
                        "quiet_midrange_arm_then_early6_short",
                        "lower_flush_expansion_long",
                    ],
                    "recent_180d": hidden_contextual_recent,
                    "recent_120d": _summarize(hidden_contextual_portfolio, holdout_start),
                    "full": _summarize(hidden_contextual_portfolio),
                    "shift_controls_recent": hidden_contextual_controls,
                    "random_controls_recent": hidden_contextual_random,
                    "decision_note": (
                        "Hidden distribution is allowed only in Asia or above 60% of the prior 20h range. "
                        "This keeps the 120d holdout near the active base while improving 180d PnL, "
                        "but shifted -1 remains competitive."
                    ),
                }
            },
            "monthly_recent": _monthly(portfolio, recent_start),
            "decision": decision,
            "caveats": [
                "lower_flush_expansion_long is negative standalone in recent data; it is only positive as a no-position gap filler",
                "full-history edge is weak; this is a recent regime-conditioned result, not a universal strategy",
                "no live/promote/strategy-candidate output is produced",
            ],
        },
        "summary": {
            "target_100_200_status": "HIT_RECENT_180D_RESEARCH_ONLY" if recent["total_pnl_pct"] >= 100 else "NOT_HIT",
            "recent_180d_total_pnl_pct": recent["total_pnl_pct"],
            "recent_120d_total_pnl_pct": holdout["total_pnl_pct"],
            "full_total_pnl_pct": full["total_pnl_pct"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SOL range-extreme portfolio lab")
    parser.add_argument("--save", default="analysis/reports/range_extreme_portfolio_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    portfolio = report["portfolio"]
    recent = portfolio["recent_180d"]
    holdout = portfolio["recent_120d"]
    print(
        "RANGE_EXTREME_PORTFOLIO_LAB "
        f"decision={portfolio['decision']} "
        f"180d_trades={recent['trades']} 180d_pnl={recent['total_pnl_pct']:.2f}% "
        f"120d_pnl={holdout['total_pnl_pct']:.2f}%"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
