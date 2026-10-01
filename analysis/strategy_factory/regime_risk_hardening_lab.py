# -*- coding: utf-8 -*-
"""Risk hardening audit for the 1h upper-reversion portfolio.

This lab separates two things that should not be mixed:

- the aggressive 7.25x research profile that reached the 500% target;
- the lower-leverage paper profile with catastrophic stop and liquidation buffer.

Research-only. It writes no live config, approved strategy, or strategy candidate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.regime_500_return_execution_lab import collect_target_trades  # noqa: E402
from analysis.strategy_factory.regime_portfolio_execution_lab import (  # noqa: E402
    HOLDOUT_DAYS,
    RECENT_DAYS,
    _period_discipline,
    _period_summary,
)
from analysis.strategy_factory.regime_return_target_search import replay_combo  # noqa: E402


BLUEPRINT_ID = "regime_500_return_upper_reversion_portfolio_1h"
RISK_PROFILE_PATH = Path("analysis/strategy_factory/risk_profiles/regime_500_return_upper_reversion_portfolio_1h.json")
EXTRA_STRESS_BPS = 20.0


def apply_catastrophic_stop(trades: pd.DataFrame, stop_bps: float | None) -> pd.DataFrame:
    out = trades.copy()
    if stop_bps is None or out.empty:
        return out
    hit = pd.to_numeric(out["mae_bps"], errors="coerce") >= float(stop_bps)
    out.loc[hit, "net_return_bps"] = -(float(stop_bps) + 10.0)
    out.loc[hit, "exit_reason"] = "CATASTROPHIC_STOP"
    out.loc[hit, "risk_overlay_stop_bps"] = float(stop_bps)
    out.loc[~hit, "risk_overlay_stop_bps"] = float(stop_bps)
    return out


def liquidation_stats(trades: pd.DataFrame, leverage: float, stop_bps: float | None) -> dict[str, Any]:
    if trades.empty:
        return {}
    recent_start = pd.to_datetime(trades["entry_time"]).max() - pd.Timedelta(days=RECENT_DAYS)
    recent = trades[pd.to_datetime(trades["entry_time"]) >= recent_start].copy()
    mae = pd.to_numeric(recent["mae_bps"], errors="coerce")
    effective_mae = mae.clip(upper=float(stop_bps)) if stop_bps is not None else mae
    liq_distance = 10000.0 / float(leverage)
    buffer = (liq_distance - effective_mae) / liq_distance * 100.0
    return {
        "approx_liquidation_distance_bps": liq_distance,
        "recent_max_mae_bps": float(mae.max()) if mae.notna().any() else None,
        "effective_max_mae_bps": float(effective_mae.max()) if effective_mae.notna().any() else None,
        "min_liquidation_buffer_pct": float(buffer.min()) if buffer.notna().any() else None,
        "mae_bps_quantiles": {
            "p50": float(mae.quantile(0.50)),
            "p75": float(mae.quantile(0.75)),
            "p90": float(mae.quantile(0.90)),
            "p95": float(mae.quantile(0.95)),
            "p99": float(mae.quantile(0.99)),
        },
    }


def evaluate_profile(name: str, *, leverage: float, catastrophic_stop_bps: float | None) -> dict[str, Any]:
    raw = apply_catastrophic_stop(collect_target_trades(), catastrophic_stop_bps)
    base = replay_combo(raw, scenario=name, leverage=leverage)
    stress = replay_combo(raw, scenario=f"{name}_extra_20bps", leverage=leverage, extra_cost_bps=EXTRA_STRESS_BPS)
    recent = _period_summary(base, RECENT_DAYS)
    holdout = _period_summary(base, HOLDOUT_DAYS)
    stress_recent = _period_summary(stress, RECENT_DAYS)
    discipline = _period_discipline(base, RECENT_DAYS)
    recent_raw_start = pd.to_datetime(raw["entry_time"]).max() - pd.Timedelta(days=RECENT_DAYS)
    recent_raw = raw[pd.to_datetime(raw["entry_time"]) >= recent_raw_start]
    exits = recent_raw["exit_reason"].value_counts().to_dict() if not recent_raw.empty else {}
    liq = liquidation_stats(raw, leverage, catastrophic_stop_bps)
    return {
        "name": name,
        "gross_leverage": leverage,
        "catastrophic_stop_bps": catastrophic_stop_bps,
        "recent_180d": recent,
        "recent_120d": holdout,
        "stress_180d_extra_20bps": stress_recent,
        "discipline_180d": discipline,
        "liquidation_buffer": liq,
        "exit_reason_counts_recent_180d": exits,
        "live_risk_ready": bool(
            catastrophic_stop_bps is not None
            and liq.get("min_liquidation_buffer_pct", -999.0) >= 60.0
            and recent["total_pnl_pct"] > 0
            and holdout["total_pnl_pct"] > 0
            and stress_recent["total_pnl_pct"] > 0
            and recent["max_drawdown_pct"] <= 30.0
            and stress_recent["max_drawdown_pct"] <= 30.0
            and discipline["walk_forward"]["status"] == "PASS"
            and discipline["monte_carlo"]["status"] == "PASS"
        ),
    }


def build_report() -> dict[str, Any]:
    profiles = [
        evaluate_profile("aggressive_research_7p25x_no_stop", leverage=7.25, catastrophic_stop_bps=None),
        evaluate_profile("aggressive_7p25x_catastrophic_stop_900bps", leverage=7.25, catastrophic_stop_bps=900.0),
        evaluate_profile("paper_hardened_3x_catastrophic_stop_900bps", leverage=3.0, catastrophic_stop_bps=900.0),
        evaluate_profile("paper_reference_3x_no_stop", leverage=3.0, catastrophic_stop_bps=None),
    ]
    return {
        "schema_version": "regime_risk_hardening_lab_v1",
        "report": "REGIME_500_RETURN_RISK_HARDENING_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint_id": BLUEPRINT_ID,
        "risk_profile_path": str(RISK_PROFILE_PATH),
        "profiles": profiles,
        "conclusion": {
            "aggressive_7p25x_live_ready": False,
            "paper_hardened_profile": "paper_hardened_3x_catastrophic_stop_900bps",
            "reason": (
                "7.25x reaches the high-return research target but does not keep a safe liquidation buffer. "
                "The 3x catastrophic-stop profile is the first paper-only risk-hardened profile."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit risk hardening for the 500% regime profile")
    parser.add_argument("--save", default="analysis/reports/regime_500_return_risk_hardening_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    for row in report["profiles"]:
        print(
            f"{row['name']}: pnl180={row['recent_180d']['total_pnl_pct']:.2f}% "
            f"dd={row['recent_180d']['max_drawdown_pct']:.2f}% "
            f"mc={row['discipline_180d']['monte_carlo']['status']} "
            f"liq_buffer={row['liquidation_buffer'].get('min_liquidation_buffer_pct'):.2f}% "
            f"live_ready={row['live_risk_ready']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
