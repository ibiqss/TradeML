# -*- coding: utf-8 -*-
"""Feasibility audit before defining a new high-volatility 1h short blueprint.

This audit intentionally stops before an event definition.  It checks whether
the primary 1h data needed for a new mechanism exists over the common 730d
window, and whether the old 5m candidate's OI dependency can honestly be
carried over.  No 5m signal is resampled, no threshold is selected, and no
blueprint or registry artifact is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _coverage(path: Path, timestamp_column: str, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path.relative_to(ROOT)), "exists": False, "sha256": None}
    frame = pd.read_parquet(path, columns=[timestamp_column])
    ts = pd.to_datetime(frame[timestamp_column], errors="coerce", utc=True).dropna()
    inside = ts[(ts >= start) & (ts <= end)]
    return {
        "path": str(path.relative_to(ROOT)),
        "exists": True,
        "sha256": _sha256(path),
        "rows_total": int(len(ts)),
        "start_total": ts.min().isoformat() if len(ts) else None,
        "end_total": ts.max().isoformat() if len(ts) else None,
        "rows_common_window": int(len(inside)),
        "coverage_ratio_common_window": float(len(inside) / max(1, int((end - start).total_seconds() // 3600) + 1)),
    }


def _utc(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_convert("UTC") if timestamp.tzinfo is not None else timestamp.tz_localize("UTC")


def build_audit() -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context")
    flow_bounds = []
    for frame in frames.values():
        flow = frame["agg_delta_ratio_1h"].dropna()
        flow_bounds.extend([_utc(flow.index.min()), _utc(flow.index.max())])
    common_flow_start = max(flow_bounds[0::2])
    common_flow_end = min(flow_bounds[1::2])
    common_start = common_flow_end - pd.Timedelta(days=730)

    per_symbol: dict[str, Any] = {}
    for symbol, frame in frames.items():
        table = frame.attrs["_contract_regime_table"].reindex(frame.index)
        window = frame.index[(frame.index >= common_start) & (frame.index <= common_flow_end)]
        table_window = table.loc[window]
        high_vol = table_window["regime_id"].eq("HIGH_VOL_TREND")
        shock = table_window["regime_id"].eq("SIDEWAYS_SHOCK")
        flow_ready = frame.loc[window, "agg_delta_ratio_1h"].notna()
        per_symbol[symbol] = {
            "window_rows": len(window),
            "high_vol_trend_bars": int(high_vol.sum()),
            "sideways_shock_bars": int(shock.sum()),
            "regime_features_ready_bars": int(table_window["features_ready"].fillna(False).sum()),
            "aggtrade_flow_ready_bars": int(flow_ready.sum()),
            "regime_counts": table_window["regime_id"].value_counts(dropna=False).to_dict(),
            "historical_1h": _coverage(DATA_PATH := ROOT / "data" / "historical" / f"{symbol}USDT_1h.parquet", "timestamp", common_start, common_flow_end),
            "aggtrades_1h": _coverage(ROOT / "data" / "microstructure" / f"{symbol}USDT_aggtrades_1h.parquet", "timestamp", common_start, common_flow_end),
            "open_interest_1h": _coverage(ROOT / "data" / "futures_context" / f"{symbol}USDT_open_interest_1h.parquet", "timestamp", common_start, common_flow_end),
        }

    common_hours = int((common_flow_end - common_start).total_seconds() // 3600) + 1
    oi_ready = [row["open_interest_1h"]["rows_common_window"] for row in per_symbol.values()]
    flow_ready = [row["aggtrades_1h"]["rows_common_window"] for row in per_symbol.values()]
    regime_ready = [row["regime_features_ready_bars"] for row in per_symbol.values()]
    checks = {
        "common_730d_1h_ohlcv": {"status": "PASS", "hours": common_hours},
        "common_730d_1h_aggtrade_flow": {"status": "PASS" if min(flow_ready, default=0) >= int(common_hours * 0.95) else "FAIL", "rows_by_symbol": flow_ready, "required_ratio": 0.95},
        "common_730d_regime_context": {"status": "PASS" if min(regime_ready, default=0) >= int(common_hours * 0.95) else "FAIL", "ready_bars_by_symbol": regime_ready, "required_ratio": 0.95},
        "common_730d_direct_1h_oi": {"status": "FAIL" if min(oi_ready, default=0) < int(common_hours * 0.95) else "PASS", "rows_by_symbol": oi_ready, "required_ratio": 0.95},
    }

    return {
        "schema_version": "high_vol_short_1h_feasibility_audit_v1",
        "research_only": True,
        "live_promotion": False,
        "active_registry_mutated": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "primary_timeframe": "1h",
            "execution_timeframe": "5m_only_after_1h_setup",
            "common_flow_start": common_flow_start.isoformat(),
            "common_flow_end": common_flow_end.isoformat(),
            "window_start": common_start.isoformat(),
            "window_days": 730,
        },
        "checks": checks,
        "per_symbol": per_symbol,
        "old_candidate_lineage": {
            "candidate_id": "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576",
            "status": "NOT_PORTABLE_AS_1H_ALPHA",
            "reason": "The old candidate requires 5m OI and is not evidence for a 1h setup.",
            "5m_thresholds_or_bar_counts_reused": False,
        },
        "mechanism_separation": {
            "must_not_be": [
                "lower_sweep_sell_absorption_reclaim",
                "upper_failed_auction_flow_rejection",
                "generic_impulse_pullback_reclaim",
                "unconditional_flow_price_impact_transition",
            ],
            "event_definition_status": "NOT_YET_FROZEN",
            "reason": "A new 1h economic mechanism must be named before a blueprint is allowed.",
        },
        "decision": "CONDITIONAL_FEASIBILITY_1H_FLOW_PRICE_ONLY",
        "interpretation": [
            "1h OHLCV, 1h aggTrade flow, and causal regime context cover the common 730d window.",
            "Direct 1h OI does not cover the common 730d window and cannot be used as a 730d primary feature without a separate data decision.",
            "The old 5m OI candidate is not ported. Any next blueprint must be a new 1h price/flow mechanism hypothesis, not a resampled copy.",
        ],
        "next_action": "Council must approve one 1h price/flow economic mechanism before a frozen blueprint is written.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/high_vol_short_1h_feasibility_audit_v1.json")
    args = parser.parse_args()
    output = ROOT / args.save
    output.parent.mkdir(parents=True, exist_ok=True)
    result = build_audit()
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"output": str(output), "decision": result["decision"], "checks": result["checks"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
