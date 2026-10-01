# -*- coding: utf-8 -*-
"""Build the explicit 10x/%5 shadow execution-profile readiness report.

This report is deliberately read-only.  It inspects the frozen strategy
surface catalog and its declared source artefacts, then records whether each
candidate has enough stop/exit information for a risk-sized replay.  It never
turns a 1x fixed-notional result into a fictional 10x return and never writes
an active strategy or registry entry.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.risk_contract import (
    DEFAULT_COST_BUFFER_PCT,
    DEFAULT_MAX_DRAWDOWN_PCT,
    DEFAULT_MAX_STOP_PCT,
    DEFAULT_RISK_PROFILE_ID,
    DEFAULT_RESEARCH_RISK_BUDGET_PCT,
    DEFAULT_WALLET_UTILIZATION,
    load_risk_profile,
    risk_profile_hash,
    size_for_stop,
    stop_distance_pct,
)


CATALOG = ROOT / "analysis" / "reports" / "strategy_surface_20260903.json"
DEFAULT_JSON = ROOT / "analysis" / "reports" / "execution_profiles_10x_risk5_20260903.json"
DEFAULT_MD = ROOT / "analysis" / "reports" / "execution_profiles_10x_risk5_20260903.md"


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _trades_from_report(payload: dict[str, Any]) -> list[dict[str, Any]]:
    result = payload.get("result")
    values = result.get("trades") if isinstance(result, dict) else payload.get("trades")
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, dict)]


def _source_report(strategy: dict[str, Any]) -> tuple[Path | None, dict[str, Any] | None]:
    fallback: tuple[Path, dict[str, Any]] | None = None
    for raw in strategy.get("source_artifacts", []):
        path = _resolve(str(raw))
        if not path.exists() or path.suffix.lower() != ".json":
            continue
        try:
            payload = _read_json(path)
            if fallback is None:
                fallback = (path, payload)
            # Catalogs sometimes list a summary JSON before the actual trade
            # ledger. Prefer the first artifact carrying trades so stop/exit
            # readiness is not falsely reported as an empty sample.
            if _trades_from_report(payload):
                return path, payload
        except Exception:
            continue
    return fallback if fallback is not None else (None, None)


def _horizon(strategy: dict[str, Any], payload: dict[str, Any] | None, trades: list[dict[str, Any]]) -> int | None:
    metrics = strategy.get("metrics") or {}
    for value in (metrics.get("horizon_bars"), ((payload or {}).get("result") or {}).get("spec", {}).get("execution_profile", {}).get("horizon_bars")):
        try:
            if int(value) > 0:
                return int(value)
        except (TypeError, ValueError):
            pass
    for trade in trades:
        try:
            if int(trade.get("bars_held")) > 0:
                return int(trade["bars_held"])
        except (TypeError, ValueError):
            pass
    return None


def _base_profile_id(payload: dict[str, Any] | None, trades: list[dict[str, Any]]) -> str | None:
    profile = ((payload or {}).get("result") or {}).get("spec", {}).get("execution_profile", {})
    if isinstance(profile, dict) and profile.get("profile_id"):
        return str(profile["profile_id"])
    for trade in trades:
        if trade.get("execution_profile_id"):
            return str(trade["execution_profile_id"])
    return None


def _stop_coverage(trades: list[dict[str, Any]]) -> dict[str, Any]:
    valid: list[float] = []
    invalid = 0
    exit_reasons: dict[str, int] = {}
    for trade in trades:
        reason = str(trade.get("exit_reason") or "UNKNOWN").upper()
        exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
        try:
            entry = float(trade.get("entry_price"))
            stop = trade.get("initial_stop_price", trade.get("stop_price"))
            stop = float(stop)
            distance = stop_distance_pct(entry, stop, side=trade.get("side"))
            if not (distance == distance) or distance <= 0:
                raise ValueError
            valid.append(distance)
        except (TypeError, ValueError, ZeroDivisionError):
            invalid += 1
    result: dict[str, Any] = {
        "trade_count": len(trades),
        "valid_stop_count": len(valid),
        "missing_or_invalid_stop_count": invalid,
        "coverage_pct": (len(valid) / len(trades) * 100.0) if trades else 0.0,
        "max_stop_pct": max(valid) if valid else None,
        "min_stop_pct": min(valid) if valid else None,
        "exit_reason_counts": dict(sorted(exit_reasons.items())),
        "protective_exit_count": int(
            sum(
                count
                for reason, count in exit_reasons.items()
                if reason in {"STOP", "STOP_LOSS", "TRAILING_STOP", "CATASTROPHIC_GUARD", "STRUCTURAL_STOP"}
            )
        ),
    }
    if valid:
        representative = valid[len(valid) // 2]
        sizing = size_for_stop(
            entry_price=100.0,
            stop_price=100.0 * (1.0 - representative),
            leverage_cap=10.0,
            risk_budget_pct=DEFAULT_RESEARCH_RISK_BUDGET_PCT,
            wallet_utilization=DEFAULT_WALLET_UTILIZATION,
            cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
        )
        result["representative_sizing"] = sizing
    return result


def build_report(catalog_path: str | Path = CATALOG) -> dict[str, Any]:
    catalog_path = _resolve(catalog_path)
    catalog = _read_json(catalog_path)
    profile = load_risk_profile()
    execution = profile["execution"]
    sizing_examples = []
    for stop_pct in (0.005, 0.01, 0.02, 0.03, 0.05, 0.065):
        sizing = size_for_stop(
            entry_price=100.0,
            stop_price=100.0 * (1.0 - stop_pct),
            side="LONG",
            leverage_cap=float(execution["leverage_cap"]),
            risk_budget_pct=float(execution["risk_budget_pct"]),
            wallet_utilization=float(execution["wallet_utilization"]),
            cost_buffer_pct=float(execution["cost_buffer_pct"]),
        )
        sizing_examples.append(
            {
                "stop_distance_pct": stop_pct,
                "notional_multiple": sizing["notional_multiple"],
                "risk_loss_bps_at_stop": sizing["risk_loss_bps"],
                "risk_loss_pct_at_stop": abs(float(sizing["risk_loss_bps"])) / 100.0,
            }
        )
    rows: list[dict[str, Any]] = []
    for strategy in catalog.get("strategies", []):
        if not isinstance(strategy, dict):
            continue
        path, payload = _source_report(strategy)
        trades = _trades_from_report(payload or {})
        stops = _stop_coverage(trades)
        horizon = _horizon(strategy, payload, trades)
        has_stop = stops["missing_or_invalid_stop_count"] == 0 and stops["trade_count"] > 0
        max_stop_ok = has_stop and float(stops["max_stop_pct"] or 0.0) <= float(execution["catastrophic_stop_pct"]) + 1e-12
        rows.append(
            {
                "candidate_id": strategy.get("strategy_id"),
                "side": strategy.get("side"),
                "regimes": strategy.get("regime", []),
                "symbols": catalog.get("symbols", []),
                "timeframe": strategy.get("timeframe"),
                "horizon_bars": horizon,
                "base_execution_profile_id": _base_profile_id(payload, trades),
                "risk_execution_profile_id": DEFAULT_RISK_PROFILE_ID,
                "execution_profile": {
                    "profile_id": f"{str(strategy.get('strategy_id') or 'candidate').lower()}__10x_risk5_v1",
                    "timeframe": strategy.get("timeframe"),
                    "horizon_bars": horizon,
                    "signal_on_closed_candle": True,
                    "entry_rule": "signal_N_to_next_candle_N_plus_1_open",
                    "exit_index_rule": "entry_index_plus_horizon_minus_1",
                    "same_bar_priority": "stop_before_target",
                    "fee_bps_per_side": 5.0,
                    "slippage_bps_per_side": 5.0,
                    "stress_bps": 0.0,
                    "leverage": float(execution["leverage_cap"]),
                    "sizing_mode": "risk_budgeted_margin",
                    "pnl_units": "gross_return_bps_net_return_bps_risk_sized_wallet_pnl_usdt",
                    "risk_profile_id": DEFAULT_RISK_PROFILE_ID,
                },
                "risk_execution": {
                    "leverage_cap": float(execution["leverage_cap"]),
                    "risk_budget_pct": float(execution["risk_budget_pct"]),
                    "wallet_utilization": float(execution["wallet_utilization"]),
                    "cost_buffer_pct": float(execution["cost_buffer_pct"]),
                    "catastrophic_stop_pct": float(execution["catastrophic_stop_pct"]),
                    "max_account_drawdown_pct": float(execution["max_account_drawdown_pct"]),
                    "stop_gap_policy": str(execution["stop_gap_policy"]),
                },
                "stop_exit_readiness": {
                    "status": "READY_FOR_RISK_REPLAY" if has_stop and max_stop_ok else "RESEARCH_MORE_STOP_EXIT",
                    "stop_coverage": stops,
                    "max_stop_within_safety_ceiling": max_stop_ok,
                    "exit_contract": "candidate_specific_exit_required_before_risk_replay",
                },
                "base_research_metrics_untouched": strategy.get("metrics", {}),
                "source_artifact": str(path.relative_to(ROOT)).replace("\\", "/") if path else None,
            }
        )
    return {
        "schema_version": "execution_profiles_readiness_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "live_execution_enabled": False,
        "catalog_source": str(catalog_path.relative_to(ROOT)).replace("\\", "/"),
        "profile_source": str(Path(profile["_source_path"]).resolve().relative_to(ROOT)).replace("\\", "/"),
        "profile_hash": risk_profile_hash(profile),
        "profile": {
            "id": DEFAULT_RISK_PROFILE_ID,
            "contract_version": profile["contract_version"],
            "calibration_status": profile.get("calibration_status", "PROVISIONAL_GUARDRAIL_ONLY"),
            "selection_status": profile.get("selection_status", "NOT_SELECTED_SEARCH_BOUNDARY"),
            "strategy_exit_selection": profile.get("strategy_exit_selection", "PENDING_PER_CANDIDATE_RESEARCH"),
            "leverage_cap": float(execution["leverage_cap"]),
            "risk_budget_pct": float(execution["risk_budget_pct"]),
            "wallet_utilization": float(execution["wallet_utilization"]),
            "cost_buffer_pct": float(execution["cost_buffer_pct"]),
            "catastrophic_stop_pct": float(execution["catastrophic_stop_pct"]),
            "max_account_drawdown_pct": float(execution["max_account_drawdown_pct"]),
            "missing_stop_policy": profile["safety"]["missing_stop"],
            "wide_stop_policy": profile["safety"]["wide_stop"],
            "sizing_examples": sizing_examples,
        },
        "decision": "CONFIGURED_BUT_STOP_CALIBRATION_REQUIRED" if any(row["stop_exit_readiness"]["status"] != "READY_FOR_RISK_REPLAY" for row in rows) else "READY_FOR_RISK_REPLAY",
        "notes": [
            "The five catalog results remain 1x fixed-notional research evidence.",
            "No 10x wallet result is inferred until every trade has a causal protective stop and an explicit exit model.",
            "A missing stop blocks a risk-sized fill; it is not converted to a synthetic catastrophic stop in the research ledger.",
            "Live execution remains disabled and this report does not mutate the shadow registry.",
        ],
        "candidates": rows,
    }


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# 10x / %5 Execution Profile Readiness",
        "",
        f"Decision: **{payload['decision']}**",
        "",
        "Bu rapor 1x fixed-notional araştırma sonuçlarını değiştirmez. Stop/exit sözleşmesi olmayan adaylar 10x risk replay’e geçirilmez.",
        "",
        "| Candidate | Side | Horizon | Stop coverage | Risk profile | Status |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in payload["candidates"]:
        coverage = row["stop_exit_readiness"]["stop_coverage"]["coverage_pct"]
        lines.append(
            f"| {row['candidate_id']} | {row['side']} | {row.get('horizon_bars') or '—'} | {coverage:.1f}% | `{row['risk_execution_profile_id']}` | **{row['stop_exit_readiness']['status']}** |"
        )
    lines += ["", "## Stop/exit audit", ""]
    for row in payload["candidates"]:
        coverage = row["stop_exit_readiness"]["stop_coverage"]
        reasons = ", ".join(
            f"{name}={count}" for name, count in coverage.get("exit_reason_counts", {}).items()
        ) or "—"
        lines.append(
            f"- `{row['candidate_id']}`: protective exits **{coverage.get('protective_exit_count', 0)}**; exit reasons: {reasons}."
        )
    lines += [
        "",
        "## Profile",
        "",
        f"- Leverage cap: **{payload['profile']['leverage_cap']:.0f}x**",
        f"- Wallet risk budget: **{payload['profile']['risk_budget_pct'] * 100:.1f}%** per trade",
        f"- Wallet utilization cap: **{payload['profile']['wallet_utilization'] * 100:.1f}%**",
        f"- Catastrophic stop ceiling: **{payload['profile']['catastrophic_stop_pct'] * 100:.2f}%** price distance",
        f"- Missing/wide stop: **block fill**",
        "- Live execution: **disabled**",
        f"- Profile hash: `{payload['profile_hash']}`",
        f"- Calibration: **{payload['profile'].get('calibration_status', 'PROVISIONAL_GUARDRAIL_ONLY')}**",
        f"- Risk/leverage selection: **{payload['profile'].get('selection_status', 'NOT_SELECTED_SEARCH_BOUNDARY')}**",
        f"- Strategy exit selection: **{payload['profile'].get('strategy_exit_selection', 'PENDING_PER_CANDIDATE_RESEARCH')}**",
        "",
        "## Sizing examples (entry equity = 1.0 wallet)",
        "",
        "| Stop distance | Notional multiple | Loss at stop |",
        "|---:|---:|---:|",
    ]
    for example in payload["profile"]["sizing_examples"]:
        lines.append(
            f"| {example['stop_distance_pct'] * 100:.2f}% | {example['notional_multiple']:.3f}x | {example['risk_loss_pct_at_stop']:.2f}% wallet |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=str(CATALOG))
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    payload = build_report(args.catalog)
    _write(_resolve(args.save), payload)
    _resolve(args.markdown).write_text(markdown(payload), encoding="utf-8")
    print(payload["decision"], len(payload["candidates"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
