# -*- coding: utf-8 -*-
"""Audit runtime research-context availability for shadow/paper candidates."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402
from live_trading.core.research_context import add_research_context, research_context_readiness  # noqa: E402
from live_trading.strategies import LeveragedRotationShadowStrategy  # noqa: E402


REQUIRED_BY_SYMBOL = {
    "BTC": sorted(LeveragedRotationShadowStrategy.BTC_REQUIRED),
    "ETH": sorted(LeveragedRotationShadowStrategy.ETH_REQUIRED),
    "SOL": sorted(LeveragedRotationShadowStrategy.SOL_REQUIRED),
}
MAX_CONTEXT_AGE_HOURS = 3.0
SHADOW_REGISTRY = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
RUNTIME_BOOTSTRAP_MAX_GAP_HOURS = 24.0


def _base_symbol(symbol: str) -> str:
    raw = str(symbol).upper().replace("/", "").replace("-", "")
    return raw.replace("USDT", "")


def _shadow_required(component: str) -> list[str]:
    """Return the frozen runtime inputs for one active bundle component.

    This is deliberately an allow-list.  It keeps the context audit tied to
    the four registry bundles instead of the retired single-candidate report.
    """

    name = str(component)
    if name.startswith("sideways_long::sell_sweep_delay2"):
        return [
            "agg_large_sell_quote_10k", "sell_p90_10k_240",
            "large_delta_ratio_10k", "low20_prev", "sideways_lowvol",
            "close_location", "atr",
        ]
    if name.startswith("high_vol_short::sweep_flow_soft"):
        return ["flow12", "open_interest_ready", "oi48", "atr_rel288", "close_location", "atr"]
    if name.startswith("high_vol_long::impulse_pullback_reclaim"):
        return ["flow12", "open_interest_ready", "oi48", "atr_rel288", "high48_prev", "close_location", "atr"]
    if name.startswith("sideways_short::upper_failed_auction_flow_confirm"):
        return ["flow_delta", "sideways_lowvol", "high48_prev", "z48", "close_location", "atr"]
    return []


def audit_shadow_registry_context(
    *,
    max_archive_gap_hours: float = RUNTIME_BOOTSTRAP_MAX_GAP_HOURS,
) -> list[dict[str, Any]]:
    """Audit every active bundle/symbol on its declared timeframe.

    Binance Vision daily aggTrade archives legitimately lag the currently
    closed OHLCV candle because today's partition is not published yet.  A
    small, explicit ``RUNTIME_BOOTSTRAP_REQUIRED`` state is therefore valid:
    the websocket closed-bar aggregator must fill that tail before signals are
    allowed.  Missing schema, insufficient warmup, or a larger gap remains a
    hard block.
    """

    if not SHADOW_REGISTRY.exists():
        return [{"status": "BLOCKED", "reason": "registry_missing"}]
    try:
        registry = json.loads(SHADOW_REGISTRY.read_text(encoding="utf-8"))
    except Exception as exc:
        return [{"status": "BLOCKED", "reason": f"registry_unreadable:{exc}"}]

    rows: list[dict[str, Any]] = []
    for candidate in registry.get("candidates", []):
        if not isinstance(candidate, dict) or candidate.get("status") != "SHADOW_OBSERVATION_ALLOWED":
            continue
        component = str(candidate.get("paper_component", ""))
        required = _shadow_required(component)
        bundle = candidate.get("shadow_bundle") or candidate.get("bundle_path")
        timeframe = str(candidate.get("timeframe", "1h")).lower()
        symbols: list[str] = []
        if bundle:
            bundle_path = Path(str(bundle))
            if not bundle_path.is_absolute():
                bundle_path = ROOT / bundle_path
            try:
                bundle_payload = json.loads(bundle_path.read_text(encoding="utf-8"))
                symbols = [str(value) for value in (bundle_payload.get("symbols") or [])]
            except Exception:
                symbols = []
        if not symbols:
            symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
        for symbol in symbols:
            base = _base_symbol(symbol)
            try:
                source = load_historical_ohlcv(base, ROOT / "data" / "historical", timeframe=timeframe)
                source = source.tail(1500)
                enriched = add_research_context(source, base, timeframe=timeframe)
            except Exception as exc:
                rows.append({
                    "sleeve": candidate.get("sleeve"), "candidate_id": candidate.get("candidate_id"),
                    "component": component, "symbol": base, "timeframe": timeframe,
                    "status": "BLOCKED", "reason": f"enrichment_error:{exc}",
                })
                continue
            latest = pd.Timestamp(enriched.index[-1]) if len(enriched) else None
            latest_iso = latest.isoformat() if latest is not None else None
            missing = [col for col in required if col not in enriched.columns]
            latest_null = []
            latest_non_null_times: list[pd.Timestamp] = []
            for col in required:
                if col in enriched.columns:
                    values = enriched[col]
                    non_null = values.dropna()
                    if len(non_null):
                        latest_non_null_times.append(pd.Timestamp(non_null.index[-1]))
                    if not len(values) or pd.isna(values.iloc[-1]):
                        latest_null.append(col)
            warmup_ok = len(enriched) >= 300
            newest_required = min(latest_non_null_times) if latest_non_null_times else None
            gap_hours = (
                max(0.0, (latest - newest_required).total_seconds() / 3600.0)
                if latest is not None and newest_required is not None else None
            )
            archive_ready = not missing and warmup_ok and bool(latest_non_null_times)
            static_ready = archive_ready and not latest_null
            bootstrap = (
                archive_ready and not static_ready and gap_hours is not None
                and gap_hours <= float(max_archive_gap_hours)
            )
            status = "STATIC_READY" if static_ready else (
                "RUNTIME_BOOTSTRAP_REQUIRED" if bootstrap else "BLOCKED"
            )
            rows.append({
                "sleeve": candidate.get("sleeve"),
                "candidate_id": candidate.get("candidate_id"),
                "component": component,
                "symbol": base,
                "timeframe": timeframe,
                "required_columns": required,
                "latest_timestamp": latest_iso,
                "latest_required_non_null": newest_required.isoformat() if newest_required is not None else None,
                "required_context_gap_hours": gap_hours,
                "missing_columns": missing,
                "latest_null_columns": latest_null,
                "warmup_bars": int(len(enriched)),
                "archive_ready": archive_ready,
                "static_ready": static_ready,
                "runtime_bootstrap_required": bootstrap,
                "status": status,
            })
    return rows


def context_is_fresh(
    latest_timestamp: Optional[pd.Timestamp],
    *,
    now: Optional[datetime] = None,
    max_age_hours: float = MAX_CONTEXT_AGE_HOURS,
) -> tuple[bool, Optional[float]]:
    if latest_timestamp is None or pd.isna(latest_timestamp):
        return False, None
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    latest = pd.Timestamp(latest_timestamp)
    if latest.tzinfo is None:
        latest = latest.tz_localize("UTC")
    else:
        latest = latest.tz_convert("UTC")
    age_hours = max(0.0, (pd.Timestamp(current) - latest).total_seconds() / 3600.0)
    return age_hours <= float(max_age_hours), float(age_hours)


def audit_symbol(
    symbol: str,
    *,
    rows: int = 1500,
    now: Optional[datetime] = None,
    max_age_hours: float = MAX_CONTEXT_AGE_HOURS,
) -> dict[str, Any]:
    raw = load_historical_ohlcv(symbol, ROOT / "data" / "historical", timeframe="1h")
    raw = raw.tail(rows)
    enriched = add_research_context(raw, symbol)
    required = REQUIRED_BY_SYMBOL[symbol]
    status = research_context_readiness(enriched, required)
    latest = pd.Timestamp(enriched.index[-1]) if len(enriched) else None
    latest_ts = latest.isoformat() if latest is not None else None
    source_fresh, source_age_hours = context_is_fresh(
        latest,
        now=now,
        max_age_hours=max_age_hours,
    )
    status = dict(status)
    status["source_fresh"] = source_fresh
    status["source_age_hours"] = source_age_hours
    status["max_source_age_hours"] = float(max_age_hours)
    if not source_fresh:
        status["ready"] = False
        status["stale_source"] = True
    coverage = {}
    for column in required:
        if column in enriched.columns:
            coverage[column] = {
                "non_null": int(enriched[column].notna().sum()),
                "latest_is_null": bool(pd.isna(enriched[column].iloc[-1])),
            }
        else:
            coverage[column] = {"non_null": 0, "latest_is_null": True}
    return {
        "symbol": symbol,
        "latest_timestamp": latest_ts,
        "rows": int(len(enriched)),
        "required_columns": required,
        "readiness": status,
        "coverage": coverage,
    }


def build_report(
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    *,
    now: Optional[datetime] = None,
    max_age_hours: float = MAX_CONTEXT_AGE_HOURS,
) -> dict[str, Any]:
    rows = [
        audit_symbol(symbol, now=now, max_age_hours=max_age_hours)
        for symbol in symbols
    ]
    ready = [row for row in rows if row["readiness"]["ready"]]
    shadow_rows = audit_shadow_registry_context()
    shadow_blocked = [row for row in shadow_rows if row.get("status") == "BLOCKED"]
    shadow_bootstrap = [
        row for row in shadow_rows if row.get("status") == "RUNTIME_BOOTSTRAP_REQUIRED"
    ]
    return {
        "schema_version": "live_research_context_audit_2026_v1",
        "report": "LIVE_RESEARCH_CONTEXT_AUDIT_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "summary": {
            "symbols_checked": len(rows),
            "ready_symbols": len(ready),
            "blocked_symbols": len(rows) - len(ready),
            "all_ready_for_shadow_paper": len(ready) == len(rows),
            "max_context_age_hours": float(max_age_hours),
            "shadow_context_rows": len(shadow_rows),
            "shadow_context_blocked_rows": len(shadow_blocked),
            "shadow_context_bootstrap_rows": len(shadow_bootstrap),
            "shadow_all_context_contracts_available": bool(shadow_rows) and not shadow_blocked,
            "shadow_runtime_bootstrap_required": bool(shadow_bootstrap),
        },
        "shadow_context": shadow_rows,
        "symbols": rows,
        "interpretation": (
            "This checks local runtime-style context enrichment using historical 1h OHLCV plus local "
            "futures/spot-perp parquet context. Live/paper shadow can only be trusted if all required "
            "columns exist, latest values are non-null, and the local source frame is fresh."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/live_research_context_audit_2026_report.json")
    args = parser.parse_args()
    report = build_report()
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} ready={report['summary']['ready_symbols']}/"
        f"{report['summary']['symbols_checked']} all_ready={report['summary']['all_ready_for_shadow_paper']}"
    )
    print(f"Saved: {save}")


if __name__ == "__main__":
    main()
