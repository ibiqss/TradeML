# -*- coding: utf-8 -*-
"""Entry-side loss pattern mining for the 1h regime 500% portfolio.

The stop autopsy showed that generic stops are not the edge lever for this
portfolio. This lab therefore asks a narrower, research-only question:

Which *entry-time* conditions are over-represented in losing trades, and do
simple pre-entry veto candidates improve the recent-regime backtest?

Important guardrail: MFE/MAE and realized PnL are used only for post-trade
autopsy labels. Candidate filters are built only from columns known at signal
time / entry time.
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
from analysis.strategy_factory.regime_500_return_execution_lab import (  # noqa: E402
    GROSS_LEVERAGE,
    collect_target_trades,
)
from analysis.strategy_factory.regime_portfolio_execution_lab import (  # noqa: E402
    HOLDOUT_DAYS,
    RECENT_DAYS,
    _period_discipline,
    _period_summary,
)
from analysis.strategy_factory.regime_return_target_search import replay_combo  # noqa: E402


EXTRA_STRESS_BPS = 20.0
MIN_CANDIDATE_RECENT_TRADES = 50
MIN_RESEARCH_GATE_TRADES = 80
TOP_DISCIPLINE_CANDIDATES = 24

ENTRY_NUMERIC_FEATURES: tuple[str, ...] = (
    "close_location",
    "range_expansion",
    "rvol20",
    "position20",
    "dist_mid_atr",
    "delta_ratio",
    "taker_buy_ratio",
    "large_delta_ratio_50k",
)

ENTRY_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "symbol",
    "session",
    "motif",
    "variant_base_key",
    "variant_filter",
)


def _recent_mask(trades: pd.DataFrame, days: int = RECENT_DAYS) -> pd.Series:
    entry = pd.to_datetime(trades["entry_time"])
    return entry >= entry.max() - pd.Timedelta(days=days)


def _profit_factor_from_series(pnl: pd.Series) -> float | None:
    wins = float(pnl[pnl > 0].sum())
    losses = abs(float(pnl[pnl < 0].sum()))
    if losses <= 0.0:
        return None
    return wins / losses


def _quantiles(series: pd.Series, qs: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)) -> dict[str, float | None]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {f"p{int(q * 100):02d}": None for q in qs}
    return {f"p{int(q * 100):02d}": float(clean.quantile(q)) for q in qs}


def _summarize_raw_trades(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": None,
            "net_return_bps_sum": 0.0,
            "profit_factor_bps": None,
        }
    pnl = pd.to_numeric(trades["net_return_bps"], errors="coerce")
    wins = pnl > 0
    losses = pnl < 0
    return {
        "trades": int(len(trades)),
        "wins": int(wins.sum()),
        "losses": int(losses.sum()),
        "win_rate": float(wins.mean()) if len(trades) else None,
        "net_return_bps_sum": float(pnl.sum()),
        "profit_factor_bps": _profit_factor_from_series(pnl),
        "avg_win_bps": float(pnl[wins].mean()) if wins.any() else None,
        "avg_loss_bps": float(pnl[losses].mean()) if losses.any() else None,
    }


def _summarize_replay(raw: pd.DataFrame, *, name: str, run_discipline: bool = True) -> dict[str, Any]:
    base = replay_combo(raw, scenario=name, leverage=GROSS_LEVERAGE)
    stress = replay_combo(raw, scenario=f"{name}_extra_20bps", leverage=GROSS_LEVERAGE, extra_cost_bps=EXTRA_STRESS_BPS)
    return {
        "recent_180d": _period_summary(base, RECENT_DAYS),
        "recent_120d": _period_summary(base, HOLDOUT_DAYS),
        "stress_180d_extra_20bps": _period_summary(stress, RECENT_DAYS),
        "discipline_180d": _period_discipline(base, RECENT_DAYS)
        if run_discipline
        else {
            "walk_forward": {"status": "NOT_RUN"},
            "monte_carlo": {"status": "NOT_RUN", "bootstrap_max_drawdown_pct": {"p95": None}},
        },
    }


def feature_loss_contrast(trades: pd.DataFrame) -> list[dict[str, Any]]:
    recent = trades[_recent_mask(trades)].copy()
    recent["is_win"] = pd.to_numeric(recent["net_return_bps"], errors="coerce") > 0.0
    rows: list[dict[str, Any]] = []
    for feature in ENTRY_NUMERIC_FEATURES:
        vals = pd.to_numeric(recent[feature], errors="coerce")
        wins = vals[recent["is_win"]].dropna()
        losses = vals[~recent["is_win"]].dropna()
        if wins.empty or losses.empty:
            continue
        pooled = float(vals.dropna().std(ddof=0) or 0.0)
        mean_gap = float(losses.mean() - wins.mean())
        rows.append(
            {
                "feature": feature,
                "winner_quantiles": _quantiles(wins),
                "loser_quantiles": _quantiles(losses),
                "winner_mean": float(wins.mean()),
                "loser_mean": float(losses.mean()),
                "loser_minus_winner_mean": mean_gap,
                "standardized_gap": float(mean_gap / pooled) if pooled > 0 else None,
                "interpretation": "losers_higher" if mean_gap > 0 else "losers_lower",
            }
        )
    return sorted(rows, key=lambda row: abs(row["standardized_gap"] or 0.0), reverse=True)


def categorical_breakdowns(trades: pd.DataFrame) -> list[dict[str, Any]]:
    recent = trades[_recent_mask(trades)].copy()
    rows: list[dict[str, Any]] = []
    for feature in ENTRY_CATEGORICAL_FEATURES:
        for value, sub in recent.groupby(feature, dropna=False):
            if len(sub) < 5:
                continue
            stats = _summarize_raw_trades(sub)
            rows.append(
                {
                    "feature": feature,
                    "value": None if pd.isna(value) else str(value),
                    **stats,
                }
            )
    return sorted(rows, key=lambda row: (row["net_return_bps_sum"], row["trades"]))


def loss_archetypes(trades: pd.DataFrame) -> dict[str, Any]:
    recent = trades[_recent_mask(trades)].copy()
    recent["is_loss"] = pd.to_numeric(recent["net_return_bps"], errors="coerce") < 0.0
    losses = recent[recent["is_loss"]].copy()
    if losses.empty:
        return {"loss_count": 0, "archetypes": {}}

    loss_mae_p75 = float(pd.to_numeric(losses["mae_bps"], errors="coerce").quantile(0.75))
    win_mfe_p25 = float(pd.to_numeric(recent.loc[~recent["is_loss"], "mfe_bps"], errors="coerce").quantile(0.25))
    no_response = losses[pd.to_numeric(losses["mfe_bps"], errors="coerce") < 150.0]
    violent_adverse = losses[pd.to_numeric(losses["mae_bps"], errors="coerce") >= loss_mae_p75]
    gave_back = losses[pd.to_numeric(losses["mfe_bps"], errors="coerce") >= max(250.0, win_mfe_p25)]
    immediate_wrong = losses[
        (pd.to_numeric(losses["mfe_bps"], errors="coerce") < 150.0)
        & (pd.to_numeric(losses["mae_bps"], errors="coerce") >= 350.0)
    ]

    def pack(name: str, sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "name": name,
            **_summarize_raw_trades(sub),
            "mae_bps": _quantiles(sub["mae_bps"]),
            "mfe_bps": _quantiles(sub["mfe_bps"]),
            "by_symbol": sub["symbol"].value_counts().to_dict(),
            "by_session": sub["session"].value_counts().to_dict(),
            "by_variant": sub["variant_base_key"].value_counts().head(10).to_dict(),
        }

    return {
        "loss_count": int(len(losses)),
        "loss_mae_p75": loss_mae_p75,
        "winner_mfe_p25": win_mfe_p25,
        "archetypes": {
            "no_response_loser": pack("no_response_loser", no_response),
            "violent_adverse_loser": pack("violent_adverse_loser", violent_adverse),
            "gave_back_loser": pack("gave_back_loser", gave_back),
            "immediate_wrong_loser": pack("immediate_wrong_loser", immediate_wrong),
        },
        "worst_recent_losses": losses.sort_values("net_return_bps").head(12)[
            [
                "symbol",
                "session",
                "variant_base_key",
                "entry_time",
                "net_return_bps",
                "mfe_bps",
                "mae_bps",
                *ENTRY_NUMERIC_FEATURES,
            ]
        ].to_dict(orient="records"),
    }


def _candidate_mask(trades: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    feature = str(spec["feature"])
    op = str(spec["operator"])
    if op == "not_all":
        mask = pd.Series(True, index=trades.index)
        for condition in spec["conditions"]:
            mask &= _candidate_mask(trades, condition)
        return ~mask
    if op in {"le", "ge"}:
        vals = pd.to_numeric(trades[feature], errors="coerce")
        threshold = float(spec["threshold"])
        return vals <= threshold if op == "le" else vals >= threshold
    if op == "ne":
        return trades[feature].astype("string") != str(spec["value"])
    if op == "eq":
        return trades[feature].astype("string") == str(spec["value"])
    raise ValueError(f"unknown operator={op}")


def _filter_description(spec: dict[str, Any]) -> str:
    op = str(spec["operator"])
    if op == "not_all":
        parts = [_filter_description(condition) for condition in spec["conditions"]]
        return "NOT(" + " AND ".join(parts) + ")"
    if op == "le":
        return f"{spec['feature']} <= {float(spec['threshold']):.6g}"
    if op == "ge":
        return f"{spec['feature']} >= {float(spec['threshold']):.6g}"
    if op == "ne":
        return f"{spec['feature']} != {spec['value']}"
    if op == "eq":
        return f"{spec['feature']} == {spec['value']}"
    return str(spec)


def _candidate_label(candidate: dict[str, Any], baseline: dict[str, Any]) -> str:
    recent = candidate["recent_180d"]
    stress = candidate["stress_180d_extra_20bps"]
    base_recent = baseline["recent_180d"]
    trades = int(recent["accepted_trades"])
    pnl = float(recent["total_pnl_pct"])
    base_pnl = float(base_recent["total_pnl_pct"])
    dd = float(recent["max_drawdown_pct"])
    base_dd = float(base_recent["max_drawdown_pct"])
    pf = float(recent["profit_factor"] or 0.0)
    base_pf = float(base_recent["profit_factor"] or 0.0)
    mc_status = candidate["discipline_180d"]["monte_carlo"]["status"]
    wf_status = candidate["discipline_180d"]["walk_forward"]["status"]
    if trades < MIN_CANDIDATE_RECENT_TRADES:
        return "OVERFIT_RISK_TOO_FEW_TRADES"
    if mc_status == "FAIL" or wf_status == "FAIL":
        return "RESEARCH_MORE_DISCIPLINE_FAIL"
    if stress["total_pnl_pct"] <= 0.0:
        return "REJECT_STRESS_NEGATIVE"
    improves = pnl > base_pnl and dd <= base_dd
    improves_dd = dd <= base_dd * 0.80 and pnl >= base_pnl * 0.80
    improves_pf = pf > base_pf and pnl >= base_pnl * 0.70
    if trades < MIN_RESEARCH_GATE_TRADES and (improves or improves_dd or improves_pf):
        return "PROMISING_BUT_BELOW_80_TRADE_GATE"
    if improves:
        return "IMPROVES_RETURN_AND_DD"
    if improves_dd:
        return "IMPROVES_DD_COSTS_RETURN"
    if improves_pf:
        return "POSSIBLE_LOSS_FILTER_REQUIRES_FORWARD_TEST"
    return "REJECT_WORSE_THAN_BASELINE"


def evaluate_filter_candidate(
    trades: pd.DataFrame,
    spec: dict[str, Any],
    baseline: dict[str, Any],
    *,
    run_discipline: bool,
) -> dict[str, Any]:
    mask = _candidate_mask(trades, spec)
    filtered = trades[mask].copy()
    replay = _summarize_replay(filtered, name=f"loss_filter_{spec['id']}", run_discipline=run_discipline)

    recent_raw = trades[_recent_mask(trades)].copy()
    recent_keep = _candidate_mask(recent_raw, spec)
    removed = recent_raw[~recent_keep].copy()
    removed_wins = removed[pd.to_numeric(removed["net_return_bps"], errors="coerce") > 0.0]
    removed_losses = removed[pd.to_numeric(removed["net_return_bps"], errors="coerce") < 0.0]
    base_recent = baseline["recent_180d"]
    recent = replay["recent_180d"]
    loss_removed_abs = abs(float(pd.to_numeric(removed_losses["net_return_bps"], errors="coerce").sum()))
    win_removed = float(pd.to_numeric(removed_wins["net_return_bps"], errors="coerce").sum())
    candidate = {
        "id": spec["id"],
        "filter": _filter_description(spec),
        "spec": spec,
        **replay,
        "recent_trade_retention": float(recent["accepted_trades"] / base_recent["accepted_trades"])
        if base_recent["accepted_trades"]
        else None,
        "recent_pnl_delta_pct_vs_baseline": float(recent["total_pnl_pct"] - base_recent["total_pnl_pct"]),
        "recent_drawdown_delta_pct_vs_baseline": float(recent["max_drawdown_pct"] - base_recent["max_drawdown_pct"]),
        "removed_recent": {
            "trades": int(len(removed)),
            "wins": int(len(removed_wins)),
            "losses": int(len(removed_losses)),
            "loss_bps_removed_abs": loss_removed_abs,
            "winner_bps_removed": win_removed,
            "loss_to_winner_bps_removed_ratio": float(loss_removed_abs / win_removed) if win_removed > 0 else None,
        },
    }
    candidate["decision"] = _candidate_label(candidate, baseline)
    candidate["pre_rank_score"] = float(
        candidate["recent_pnl_delta_pct_vs_baseline"]
        - candidate["recent_drawdown_delta_pct_vs_baseline"] * 4.0
        + min(loss_removed_abs, 2000.0) / 40.0
        - min(win_removed, 3000.0) / 80.0
    )
    return candidate


def _numeric_candidate_specs(trades: pd.DataFrame) -> list[dict[str, Any]]:
    recent = trades[_recent_mask(trades)].copy()
    specs: list[dict[str, Any]] = []
    quantiles = (0.10, 0.15, 0.20, 0.25, 0.33, 0.40, 0.50, 0.60, 0.67, 0.75, 0.80, 0.85, 0.90)
    for feature in ENTRY_NUMERIC_FEATURES:
        vals = pd.to_numeric(recent[feature], errors="coerce").dropna()
        if vals.nunique() < 5:
            continue
        for q in quantiles:
            threshold = float(vals.quantile(q))
            for op in ("le", "ge"):
                specs.append(
                    {
                        "id": f"{feature}_{op}_q{int(q * 100):02d}",
                        "feature": feature,
                        "operator": op,
                        "threshold": threshold,
                        "source": "entry_numeric_quantile",
                        "quantile": q,
                    }
                )
    return specs


def _categorical_candidate_specs(trades: pd.DataFrame) -> list[dict[str, Any]]:
    recent = trades[_recent_mask(trades)].copy()
    specs: list[dict[str, Any]] = []
    for feature in ENTRY_CATEGORICAL_FEATURES:
        counts = recent[feature].astype("string").value_counts()
        for value, count in counts.items():
            if int(count) < 8:
                continue
            specs.append(
                {
                    "id": f"{feature}_ne_{str(value).replace(' ', '_')[:64]}",
                    "feature": feature,
                    "operator": "ne",
                    "value": str(value),
                    "source": "entry_categorical_exclusion",
                }
            )
            specs.append(
                {
                    "id": f"{feature}_eq_{str(value).replace(' ', '_')[:64]}",
                    "feature": feature,
                    "operator": "eq",
                    "value": str(value),
                    "source": "entry_categorical_keep_only",
                }
            )
    return specs


def _session_interaction_candidate_specs() -> list[dict[str, Any]]:
    """Pre-specified Europe continuation-risk vetoes.

    These are not generic optimizer combinations. They encode the observed
    failure mode: Europe-session shorts with a high close/rejection failure can
    become continuation longs instead of fakeouts.
    """

    return [
        {
            "id": "veto_europe_close_gt_06225",
            "feature": "__composite__",
            "operator": "not_all",
            "conditions": [
                {"feature": "session", "operator": "eq", "value": "Europe"},
                {"feature": "close_location", "operator": "ge", "threshold": 0.622539},
            ],
            "source": "europe_continuation_risk_interaction",
        },
        {
            "id": "veto_europe_close_gt_06225_rvol_gt_1",
            "feature": "__composite__",
            "operator": "not_all",
            "conditions": [
                {"feature": "session", "operator": "eq", "value": "Europe"},
                {"feature": "close_location", "operator": "ge", "threshold": 0.622539},
                {"feature": "rvol20", "operator": "ge", "threshold": 1.0},
            ],
            "source": "europe_continuation_risk_interaction",
        },
        {
            "id": "veto_europe_close_gt_06225_positive_flow",
            "feature": "__composite__",
            "operator": "not_all",
            "conditions": [
                {"feature": "session", "operator": "eq", "value": "Europe"},
                {"feature": "close_location", "operator": "ge", "threshold": 0.622539},
                {"feature": "delta_ratio", "operator": "ge", "threshold": 0.0},
                {"feature": "taker_buy_ratio", "operator": "ge", "threshold": 0.50},
                {"feature": "large_delta_ratio_50k", "operator": "ge", "threshold": 0.0},
            ],
            "source": "europe_continuation_risk_interaction",
        },
        {
            "id": "veto_europe_dist_gt_2p71",
            "feature": "__composite__",
            "operator": "not_all",
            "conditions": [
                {"feature": "session", "operator": "eq", "value": "Europe"},
                {"feature": "dist_mid_atr", "operator": "ge", "threshold": 2.71097},
            ],
            "source": "europe_continuation_risk_interaction",
        },
    ]


def mine_filter_candidates(trades: pd.DataFrame, baseline: dict[str, Any]) -> list[dict[str, Any]]:
    specs = _numeric_candidate_specs(trades) + _categorical_candidate_specs(trades) + _session_interaction_candidate_specs()
    fast_rows = [
        evaluate_filter_candidate(trades, spec, baseline, run_discipline=False)
        for spec in specs
    ]
    fast_rows.sort(
        key=lambda row: (
            row["decision"] in {
                "IMPROVES_RETURN_AND_DD",
                "IMPROVES_DD_COSTS_RETURN",
                "PROMISING_BUT_BELOW_80_TRADE_GATE",
                "POSSIBLE_LOSS_FILTER_REQUIRES_FORWARD_TEST",
            },
            row["pre_rank_score"],
            row["recent_180d"]["total_pnl_pct"],
        ),
        reverse=True,
    )
    top_ids = {row["id"] for row in fast_rows[:TOP_DISCIPLINE_CANDIDATES]}
    final_rows = []
    for row in fast_rows:
        if row["id"] in top_ids and row["recent_180d"]["accepted_trades"] >= MIN_CANDIDATE_RECENT_TRADES:
            row = evaluate_filter_candidate(trades, row["spec"], baseline, run_discipline=True)
        final_rows.append(row)
    final_rows.sort(
        key=lambda row: (
            row["decision"] == "IMPROVES_RETURN_AND_DD",
            row["decision"] == "IMPROVES_DD_COSTS_RETURN",
            row["decision"] == "PROMISING_BUT_BELOW_80_TRADE_GATE",
            row["decision"] == "POSSIBLE_LOSS_FILTER_REQUIRES_FORWARD_TEST",
            row["discipline_180d"]["monte_carlo"]["status"] == "PASS",
            row["pre_rank_score"],
        ),
        reverse=True,
    )
    return final_rows


def build_report() -> dict[str, Any]:
    trades = collect_target_trades()
    baseline = _summarize_replay(trades, name="baseline_7p25x", run_discipline=True)
    candidates = mine_filter_candidates(trades, baseline)
    strongest = [
        row
        for row in candidates
        if row["decision"]
        in {
            "IMPROVES_RETURN_AND_DD",
            "IMPROVES_DD_COSTS_RETURN",
            "PROMISING_BUT_BELOW_80_TRADE_GATE",
            "POSSIBLE_LOSS_FILTER_REQUIRES_FORWARD_TEST",
        }
    ][:15]
    return {
        "schema_version": "regime_loss_pattern_mining_lab_v1",
        "report": "REGIME_500_RETURN_ENTRY_LOSS_PATTERN_MINING_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "gross_leverage": GROSS_LEVERAGE,
        "contract": {
            "purpose": "find entry-time loser patterns and pre-entry veto candidates",
            "post_trade_columns_not_used_as_filters": ["mfe_bps", "mae_bps", "pnl", "net_return_bps"],
            "candidate_status": "research_hypothesis_only_not_live_filter",
            "minimum_recent_candidate_trades": MIN_CANDIDATE_RECENT_TRADES,
            "minimum_research_gate_trades": MIN_RESEARCH_GATE_TRADES,
        },
        "baseline": baseline,
        "loss_archetypes": loss_archetypes(trades),
        "feature_loss_contrast": feature_loss_contrast(trades),
        "categorical_breakdowns_worst_first": categorical_breakdowns(trades)[:60],
        "candidate_count": len(candidates),
        "strongest_filter_candidates": strongest,
        "top_filter_candidates_all": candidates[:40],
        "conclusion": {
            "stop_loss_result": "generic stops are not the first lever; mine entry filters first",
            "filter_warning": "all candidates are mined on the same recent regime and require forward/paper validation before promotion",
            "next_step": "take only candidates that improve drawdown/PF without destroying sample size, then rerun shifted/random controls on the filtered portfolio",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Entry-side loss pattern mining for regime 500% portfolio")
    parser.add_argument("--save", default="analysis/reports/regime_500_return_loss_pattern_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    best = report["top_filter_candidates_all"][0] if report["top_filter_candidates_all"] else None
    if best:
        print(
            f"{report['report']} best={best['filter']} decision={best['decision']} "
            f"pnl180={best['recent_180d']['total_pnl_pct']:.2f}% "
            f"dd={best['recent_180d']['max_drawdown_pct']:.2f}% "
            f"trades={best['recent_180d']['accepted_trades']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
