# -*- coding: utf-8 -*-
"""Risk overlays for the research-only 2026 leveraged rotation.

This module deliberately does not create new alpha, change signal timestamps,
or tune entry/exit logic. It only tests causal sizing overlays on the frozen
rotation ledger produced by leveraged_rotation_2026.py.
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
from analysis.strategy_factory.leveraged_rotation_2026 import build_report as build_base_report  # noqa: E402


BASE_LEDGER_PATH = ROOT / "analysis" / "reports" / "leveraged_rotation_2026_ledger.parquet"
STRESS_BPS = 20.0
MC_RUNS = 1000
MC_SEED = 20260707


@dataclass(frozen=True)
class RiskOverlay:
    name: str
    leverage: dict[str, int]
    cooldown_scope: str = "none"
    trigger_loss_pct: float | None = None
    cooldown_trades: int = 0
    cooldown_scale: float = 1.0
    rationale: str = ""


OVERLAYS: tuple[RiskOverlay, ...] = (
    RiskOverlay(
        name="baseline_SOL3_ETH5",
        leverage={"SOL": 3, "ETH": 5},
        rationale="Existing 2026 rotation risk profile.",
    ),
    RiskOverlay(
        name="conservative_static_SOL2_ETH4",
        leverage={"SOL": 2, "ETH": 4},
        rationale="Lower static leverage sanity check; expected to reduce DD but also reduce return.",
    ),
    RiskOverlay(
        name="return_preserving_global_loss3_n5_scale75",
        leverage={"SOL": 3, "ETH": 5},
        cooldown_scope="global",
        trigger_loss_pct=-3.0,
        cooldown_trades=5,
        cooldown_scale=0.75,
        rationale="After any realized loss worse than -3%, reduce the next five trades to 75% size.",
    ),
    RiskOverlay(
        name="pareto_global_SOL4_ETH5_loss5_n5_scale25",
        leverage={"SOL": 4, "ETH": 5},
        cooldown_scope="global",
        trigger_loss_pct=-5.0,
        cooldown_trades=5,
        cooldown_scale=0.25,
        rationale="Higher SOL budget with hard post-loss deleveraging; selected as research-only Pareto candidate.",
    ),
    RiskOverlay(
        name="aggressive_SOL5_ETH3_loss10_n5_scale25",
        leverage={"SOL": 5, "ETH": 3},
        cooldown_scope="global",
        trigger_loss_pct=-10.0,
        cooldown_trades=5,
        cooldown_scale=0.25,
        rationale="Higher SOL exposure stress candidate; included to show the risk/return frontier, not as recommendation.",
    ),
)


def load_base_ledger(path: Path = BASE_LEDGER_PATH) -> pd.DataFrame:
    if path.exists():
        ledger = pd.read_parquet(path)
    else:
        _, ledger = build_base_report()
    ledger = ledger.copy()
    ledger["entry_time"] = pd.to_datetime(ledger["entry_time"])
    ledger["exit_time"] = pd.to_datetime(ledger["exit_time"])
    return ledger.sort_values(["entry_time", "symbol", "component"], kind="mergesort").reset_index(drop=True)


def _drawdown(equity: pd.Series) -> pd.Series:
    if equity.empty:
        return pd.Series(dtype=float)
    return (equity.cummax() - equity) / equity.cummax()


def summarize_returns(returns: pd.Series) -> dict[str, Any]:
    returns = pd.to_numeric(returns, errors="coerce").dropna()
    if returns.empty:
        return {
            "trades": 0,
            "compounded_return_pct": 0.0,
            "linear_return_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
            "ending_equity": 1.0,
            "worst_trade_pct": None,
            "best_trade_pct": None,
        }
    equity = (1.0 + returns).cumprod()
    positive = returns[returns > 0].sum()
    negative = -returns[returns < 0].sum()
    return {
        "trades": int(len(returns)),
        "compounded_return_pct": float((equity.iloc[-1] - 1.0) * 100.0),
        "linear_return_pct": float(returns.sum() * 100.0),
        "profit_factor": float(positive / negative) if negative > 0 else None,
        "win_rate": float((returns > 0).mean()),
        "max_drawdown_pct": float(_drawdown(equity).max() * 100.0),
        "ending_equity": float(equity.iloc[-1]),
        "worst_trade_pct": float(returns.min() * 100.0),
        "best_trade_pct": float(returns.max() * 100.0),
    }


def monte_carlo_order_drawdown(
    returns: pd.Series,
    *,
    runs: int = MC_RUNS,
    seed: int = MC_SEED,
) -> dict[str, Any]:
    values = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(values):
        return {"runs": 0, "max_drawdown_pct": {}}
    rng = np.random.default_rng(seed)
    drawdowns = []
    for _ in range(runs):
        shuffled = rng.permutation(values)
        equity = np.cumprod(1.0 + shuffled)
        peak = np.maximum.accumulate(equity)
        drawdowns.append(float(np.max((peak - equity) / peak) * 100.0))
    series = pd.Series(drawdowns)
    return {
        "runs": int(runs),
        "seed": int(seed),
        "sampling": "permutation_without_replacement",
        "max_drawdown_pct": {
            "p50": float(series.quantile(0.50)),
            "p90": float(series.quantile(0.90)),
            "p95": float(series.quantile(0.95)),
            "max": float(series.max()),
        },
    }


def apply_overlay(ledger: pd.DataFrame, overlay: RiskOverlay, *, stress_bps: float = STRESS_BPS) -> pd.DataFrame:
    """Apply a causal sizing overlay without changing entries or exits."""
    ordered = ledger.sort_values(["entry_time", "symbol", "component"], kind="mergesort").reset_index(drop=True).copy()
    cooldown_remaining = 0
    rows = []
    for _, row in ordered.iterrows():
        base_leverage = float(overlay.leverage[str(row["symbol"])])
        scale = overlay.cooldown_scale if cooldown_remaining > 0 else 1.0
        before_cooldown = cooldown_remaining
        if cooldown_remaining > 0:
            cooldown_remaining -= 1

        effective_leverage = base_leverage * scale
        underlying_return = (float(row["net_return_bps"]) - stress_bps) / 10000.0
        portfolio_return = underlying_return * effective_leverage

        if (
            overlay.cooldown_scope == "global"
            and overlay.trigger_loss_pct is not None
            and portfolio_return * 100.0 <= overlay.trigger_loss_pct
        ):
            cooldown_remaining = max(cooldown_remaining, overlay.cooldown_trades)

        updated = row.to_dict()
        updated.update(
            {
                "overlay": overlay.name,
                "base_leverage": base_leverage,
                "risk_scale": float(scale),
                "effective_leverage": float(effective_leverage),
                "cooldown_remaining_before": int(before_cooldown),
                "portfolio_return_pct": float(portfolio_return * 100.0),
                "deleveraged": bool(scale < 1.0),
            }
        )
        rows.append(updated)

    result = pd.DataFrame(rows)
    returns = result["portfolio_return_pct"] / 100.0
    result["equity_after"] = (1.0 + returns).cumprod()
    result["drawdown_after_pct"] = _drawdown(result["equity_after"]) * 100.0
    return result


def calendar_breakdown(overlay_ledger: pd.DataFrame) -> dict[str, Any]:
    entry = pd.to_datetime(overlay_ledger["entry_time"])
    periods = {
        "q1": (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")),
        "q2": (pd.Timestamp("2026-04-01"), pd.Timestamp("2026-07-01")),
        "q3_to_date": (pd.Timestamp("2026-07-01"), pd.Timestamp.max),
    }
    return {
        name: summarize_returns(overlay_ledger.loc[(entry >= start) & (entry < end), "portfolio_return_pct"] / 100.0)
        for name, (start, end) in periods.items()
    }


def summarize_overlay(overlay_ledger: pd.DataFrame) -> dict[str, Any]:
    returns = overlay_ledger["portfolio_return_pct"] / 100.0
    summary = summarize_returns(returns)
    summary.update(
        {
            "deleveraged_trades": int(overlay_ledger["deleveraged"].sum()),
            "average_effective_leverage": float(overlay_ledger["effective_leverage"].mean()),
            "max_effective_leverage": float(overlay_ledger["effective_leverage"].max()),
            "monte_carlo_order_risk": monte_carlo_order_drawdown(returns),
            "calendar": calendar_breakdown(overlay_ledger),
        }
    )
    return summary


def compare_to_baseline(summary: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        "return_delta_pct": float(summary["compounded_return_pct"] - baseline["compounded_return_pct"]),
        "drawdown_delta_pct": float(summary["max_drawdown_pct"] - baseline["max_drawdown_pct"]),
        "mc_p95_drawdown_delta_pct": float(
            summary["monte_carlo_order_risk"]["max_drawdown_pct"]["p95"]
            - baseline["monte_carlo_order_risk"]["max_drawdown_pct"]["p95"]
        ),
        "worst_trade_delta_pct": float(summary["worst_trade_pct"] - baseline["worst_trade_pct"]),
    }


def classify_overlay(summary: dict[str, Any], baseline: dict[str, Any]) -> str:
    if (
        summary["compounded_return_pct"] > baseline["compounded_return_pct"]
        and summary["max_drawdown_pct"] < baseline["max_drawdown_pct"]
        and summary["monte_carlo_order_risk"]["max_drawdown_pct"]["p95"]
        < baseline["monte_carlo_order_risk"]["max_drawdown_pct"]["p95"]
    ):
        return "IMPROVES_RETURN_AND_DD_RESEARCH_ONLY"
    if summary["max_drawdown_pct"] < baseline["max_drawdown_pct"]:
        return "REDUCES_DD_BUT_COSTS_RETURN"
    return "NO_RISK_IMPROVEMENT"


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    base_ledger = load_base_ledger()
    overlay_ledgers = []
    rows = []
    baseline_summary: dict[str, Any] | None = None
    for overlay in OVERLAYS:
        ledger = apply_overlay(base_ledger, overlay)
        summary = summarize_overlay(ledger)
        if overlay.name == "baseline_SOL3_ETH5":
            baseline_summary = summary
        overlay_ledgers.append(ledger)
        rows.append({"overlay": overlay, "summary": summary})

    if baseline_summary is None:
        raise RuntimeError("baseline overlay missing")

    variants = []
    for row in rows:
        overlay = row["overlay"]
        summary = row["summary"]
        comparison = compare_to_baseline(summary, baseline_summary)
        variants.append(
            {
                "name": overlay.name,
                "leverage": overlay.leverage,
                "cooldown_scope": overlay.cooldown_scope,
                "trigger_loss_pct": overlay.trigger_loss_pct,
                "cooldown_trades": overlay.cooldown_trades,
                "cooldown_scale": overlay.cooldown_scale,
                "rationale": overlay.rationale,
                "summary": summary,
                "comparison_to_baseline": comparison,
                "decision": classify_overlay(summary, baseline_summary),
            }
        )

    improving = [
        variant
        for variant in variants
        if variant["decision"] == "IMPROVES_RETURN_AND_DD_RESEARCH_ONLY"
    ]
    recommended = sorted(
        improving,
        key=lambda item: (
            item["summary"]["max_drawdown_pct"],
            -item["summary"]["compounded_return_pct"],
        ),
    )[0]["name"] if improving else None

    report = {
        "schema_version": "leveraged_rotation_risk_hardening_v1",
        "report": "LEVERAGED_ROTATION_RISK_HARDENING_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_ledger": str(BASE_LEDGER_PATH.relative_to(ROOT)),
        "stress_bps": STRESS_BPS,
        "alpha_change": "NONE; entries, exits, components, and ordering are inherited from leveraged_rotation_2026",
        "risk_overlay_contract": {
            "cooldown_is_causal": True,
            "cooldown_uses_only_prior_realized_trade_return": True,
            "position_overlap_changes": False,
            "max_nominal_leverage": 5,
        },
        "baseline": baseline_summary,
        "variants": variants,
        "recommended_research_overlay": recommended,
        "decision": "RISK_HARDENING_CANDIDATE_FOUND" if recommended else "NO_RISK_HARDENING_CANDIDATE",
        "interpretation": (
            "A sizing overlay can reduce observed and Monte Carlo drawdown without changing alpha timing. "
            "Because overlay selection is still evaluated on the 2026 research sample, this remains incubation-only."
        ),
        "limitations": [
            "The overlays were compared on the same 2026 regime sample; this is not fresh forward evidence.",
            "Cooldown rules can overfit loss clustering; paper/incubation is required before any live use.",
            "No exact exchange liquidation or maintenance margin model is included.",
            "The module changes size only; it does not fix alpha if the 2026 regime changes.",
        ],
    }
    all_ledgers = pd.concat(overlay_ledgers, ignore_index=True)
    return report, all_ledgers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/leveraged_rotation_risk_hardening_report.json")
    parser.add_argument("--save-ledger", default="analysis/reports/leveraged_rotation_risk_hardening_ledger.parquet")
    args = parser.parse_args()
    report, ledger = build_report()
    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    ledger_path = Path(args.save_ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(ledger_path, index=False)
    print(f"{report['decision']} recommended={report['recommended_research_overlay']}")
    print(f"Saved: {save}")
    print(f"Ledger: {ledger_path}")


if __name__ == "__main__":
    main()
