# -*- coding: utf-8 -*-
"""Audit the selected SHORT/LONG research artifacts under a 10x profile.

The source reports already carry a 10x execution profile, but their alpha bps
are unlevered.  This report makes the linear margin projection explicit,
adds an optional wallet-margin allocation (5% by default), and checks each
trade's intratrade MAE against the conservative liquidation guard distance.
It never promotes a strategy or writes a live configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SHORT_REPORT = ROOT / "analysis/reports/lowvol_downside_impulse_boundary_deep_v1.json"
LONG_REPORT = ROOT / "analysis/reports/all_context_upside_slope05_lat2_fixed48_730d_deep_v1.json"
DEFAULT_OUTPUT = ROOT / "analysis/reports/leverage_10x_strategy_test_20260827.json"

LEVERAGE = 10.0
DEFAULT_MARGIN_ALLOCATION_PCT = 5.0
MAINTENANCE_RATE = 0.025
FEE_BUFFER_RATE = 0.002
MIN_LIQUIDATION_BUFFER_PCT = 50.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_selected(path: Path, *, family: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if family is None:
        result = payload["results"][0]
    else:
        result = next(item for item in payload["results"] if item.get("mechanism_research", {}).get("family") == family)
    return payload, result


def _guard_distance_bps() -> float:
    return max(0.0, (1.0 / LEVERAGE - MAINTENANCE_RATE - FEE_BUFFER_RATE) * 10000.0)


def _test_one(
    *,
    name: str,
    side: str,
    path: Path,
    family: str | None,
    margin_allocation_pct: float,
) -> dict[str, Any]:
    payload, result = _load_selected(path, family=family)
    pooled = result["pooled"]
    full = pooled["full"]
    rows = list(result.get("trades") or [])
    net = [float(row.get("net_return_bps", 0.0)) for row in rows]
    gross = [float(row.get("gross_return_bps", 0.0)) for row in rows]
    mae = [float(row.get("mae_bps", 0.0)) for row in rows]
    guard_distance = _guard_distance_bps()
    required_safe_distance = guard_distance * (1.0 - MIN_LIQUIDATION_BUFFER_PCT / 100.0)
    breaches = [row for row in rows if float(row.get("mae_bps", 0.0)) <= -guard_distance]
    buffer_breaches = [row for row in rows if float(row.get("mae_bps", 0.0)) <= -required_safe_distance]
    sum_net = sum(net)
    sum_gross = sum(gross)
    worst_mae = min(mae) if mae else None
    worst_trade = min(net) if net else None
    result_profile = result.get("spec", {}).get("execution_profile", {})
    source_profile_leverage = float(result_profile.get("leverage", LEVERAGE))
    return {
        "name": name,
        "side": side,
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": _sha256(path),
        "source_report_hash": payload.get("report_hash"),
        "candidate_id": result.get("spec", {}).get("candidate_id"),
        "candidate_version": result.get("spec", {}).get("candidate_version"),
        "mechanism_family": result.get("mechanism_research", {}).get("family"),
        "profile": {
            "source_leverage": source_profile_leverage,
            "tested_leverage": LEVERAGE,
            "horizon_bars": result.get("spec", {}).get("exit_spec", {}).get("horizon_bars"),
            "entry_latency_bars": result.get("spec", {}).get("execution_profile", {}).get("entry_latency_bars", 0),
            "exit": result.get("spec", {}).get("exit_spec", {}).get("name"),
        },
        "unlevered_source_metrics": {
            "trade_count": int(full.get("trade_count", len(rows))),
            "net_return_bps": sum_net,
            "gross_return_bps": sum_gross,
            "profit_factor": full.get("pf"),
            "max_drawdown_bps": full.get("max_dd_bps"),
            "recent_120d_net_bps": pooled.get("recent_120d", {}).get("net_return_bps"),
            "holdout_net_bps": pooled.get("holdout", {}).get("net_return_bps"),
            "stress_net_bps": pooled.get("stress", {}).get("net_return_bps"),
        },
        "linear_10x_margin_projection": {
            "net_return_bps": sum_net * LEVERAGE,
            "net_return_pct": sum_net * LEVERAGE / 100.0,
            "gross_return_bps": sum_gross * LEVERAGE,
            "max_drawdown_bps": float(full.get("max_dd_bps", 0.0)) * LEVERAGE,
            "max_drawdown_pct": float(full.get("max_dd_bps", 0.0)) * LEVERAGE / 100.0,
            "not_compounded": True,
            "warning": "This is a linear isolated-margin projection; it is not realizable after liquidation-distance breaches.",
        },
        "five_percent_wallet_margin_projection": {
            "margin_allocation_pct": margin_allocation_pct,
            "notional_as_wallet_pct": margin_allocation_pct * LEVERAGE,
            "linear_wallet_net_pct": sum_net * LEVERAGE * margin_allocation_pct / 10000.0,
            "linear_wallet_max_drawdown_pct": float(full.get("max_dd_bps", 0.0)) * LEVERAGE * margin_allocation_pct / 10000.0,
            "not_compounded": True,
            "requires_stop_definition_for_risk_budget": True,
        },
        "liquidation_guard_audit": {
            "maintenance_rate_assumption": MAINTENANCE_RATE,
            "fee_buffer_rate_assumption": FEE_BUFFER_RATE,
            "conservative_distance_bps": guard_distance,
            "conservative_distance_pct": guard_distance / 100.0,
            "minimum_50pct_buffer_adverse_limit_bps": required_safe_distance,
            "trades_breaching_conservative_distance": len(breaches),
            "trades_breaching_50pct_buffer_limit": len(buffer_breaches),
            "breach_rate_pct": (len(breaches) / len(rows) * 100.0) if rows else None,
            "buffer_breach_rate_pct": (len(buffer_breaches) / len(rows) * 100.0) if rows else None,
            "worst_trade_mae_bps": worst_mae,
            "worst_trade_mae_pct_underlying": (worst_mae / 100.0) if worst_mae is not None else None,
            "worst_trade_net_bps": worst_trade,
            "exact_exchange_bracket_required": True,
            "status": "BLOCKED_BY_LIQUIDATION_BREACH" if breaches else "NO_BREACH_IN_SAMPLE",
        },
        "validation_context": {
            "canonical_status": result.get("status"),
            "canonical_hard_failures": result.get("hard_failures", []),
            "walk_forward": result.get("walk_forward"),
            "monte_carlo": result.get("monte_carlo"),
            "random_controls": result.get("random_controls"),
        },
        "decision": "10X_PROJECTION_ONLY__NOT_SHADOW_OR_LIVE_READY" if breaches else "10X_REQUIRES_EXACT_BRACKET_AND_STOP_REVIEW",
    }


def run(*, margin_allocation_pct: float = DEFAULT_MARGIN_ALLOCATION_PCT) -> dict[str, Any]:
    if margin_allocation_pct <= 0 or margin_allocation_pct > 100:
        raise ValueError("margin_allocation_pct must be in (0, 100]")
    strategies = [
        _test_one(
            name="lowvol_downside_impulse_boundary_e10_s100",
            side="SHORT",
            path=SHORT_REPORT,
            family="downside_impulse_boundary_e10_s100",
            margin_allocation_pct=margin_allocation_pct,
        ),
        _test_one(
            name="all_context_upside_slope05_lat2_fixed48",
            side="LONG",
            path=LONG_REPORT,
            family=None,
            margin_allocation_pct=margin_allocation_pct,
        ),
    ]
    return {
        "schema_version": "leverage_10x_strategy_test_v1",
        "report": "SELECTED_SHORT_LONG_LEVERAGE_10X_TEST",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "assumptions": {
            "leverage": LEVERAGE,
            "wallet_margin_allocation_pct": margin_allocation_pct,
            "maintenance_rate": MAINTENANCE_RATE,
            "fee_buffer_rate": FEE_BUFFER_RATE,
            "minimum_liquidation_buffer_pct": MIN_LIQUIDATION_BUFFER_PCT,
            "raw_alpha_bps_are_unlevered": True,
            "linear_projection_is_not_compounded": True,
            "exact_binance_brackets_not_available_in_historical_replay": True,
        },
        "strategies": strategies,
        "portfolio_note": "Strategies are reported independently; no combined portfolio compounding or cross-sleeve netting is assumed.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margin-allocation-pct", type=float, default=DEFAULT_MARGIN_ALLOCATION_PCT)
    parser.add_argument("--save", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    report = run(margin_allocation_pct=float(args.margin_allocation_pct))
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | strategies={len(report['strategies'])}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
