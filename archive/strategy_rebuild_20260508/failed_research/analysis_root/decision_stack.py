# -*- coding: utf-8 -*-
"""Research-only decision stack evaluator.

This module turns the feature frame into a gate-by-gate audit trail. It does not
generate strategy candidates, live configs, or edge claims.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame, build_feature_readiness_report  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


SIDES = ("LONG", "SHORT")
TRIGGER_TYPES = ("failed_breakout_reversal", "breakout_continuation", "trend_pullback_reaction")
DECISION_COLUMNS = [
    "timestamp",
    "side",
    "regime_ok",
    "location_ok",
    "trigger_ok",
    "trigger_type",
    "flow_ok",
    "trap_veto",
    "risk_ok",
    "entry_allowed",
    "blocked_by",
    "decision_trace",
]


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 0.0
    return round(numeric, digits)


def _as_feature_index(features: pd.DataFrame) -> pd.DataFrame:
    out = features.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.set_index("timestamp")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()
    out.index.name = "timestamp"
    return out


def _get(row: pd.Series, key: str, default: Any = np.nan) -> Any:
    return row[key] if key in row.index else default


def _is_true(value: Any) -> bool:
    return bool(value) if pd.notna(value) else False


def _regime_ok(row: pd.Series, side: str) -> bool:
    close = float(_get(row, "close", np.nan))
    ema_200 = float(_get(row, "ema_200", np.nan))
    slope = float(_get(row, "ema_50_slope_12_pct", np.nan))
    trend = str(_get(row, "trend_regime_bucket", "unknown"))
    if side == "LONG":
        return trend == "uptrend" or (np.isfinite(close) and np.isfinite(ema_200) and close > ema_200 and slope > 0)
    return trend == "downtrend" or (np.isfinite(close) and np.isfinite(ema_200) and close < ema_200 and slope < 0)


def _location_ok(row: pd.Series, side: str) -> bool:
    vwap_z = float(_get(row, "vwap_z_96", np.nan))
    close_location = float(_get(row, "close_location_pct", np.nan))
    if not np.isfinite(vwap_z) or not np.isfinite(close_location):
        return False
    if side == "LONG":
        return vwap_z <= 1.25 and close_location >= 0.45
    return vwap_z >= -1.25 and close_location <= 0.55


def _trigger_type(row: pd.Series, side: str) -> str | None:
    vwap_z = float(_get(row, "vwap_z_96", np.nan))
    close_location = float(_get(row, "close_location_pct", np.nan))
    breakout_score = float(_get(row, "breakout_participation_score", np.nan))
    fake_up = float(_get(row, "fake_breakout_up_score", 0.0) or 0.0)
    fake_down = float(_get(row, "fake_breakout_down_score", 0.0) or 0.0)
    breakout_up = _is_true(_get(row, "breakout_up_20", False))
    breakout_down = _is_true(_get(row, "breakout_down_20", False))

    if side == "LONG" and fake_down >= 1.0:
        return "failed_breakout_reversal"
    if side == "SHORT" and fake_up >= 1.0:
        return "failed_breakout_reversal"
    if side == "LONG" and breakout_up and breakout_score >= 1.0:
        return "breakout_continuation"
    if side == "SHORT" and breakout_down and breakout_score >= 1.0:
        return "breakout_continuation"
    if np.isfinite(vwap_z) and abs(vwap_z) <= 1.25 and np.isfinite(close_location):
        if side == "LONG" and close_location >= 0.60:
            return "trend_pullback_reaction"
        if side == "SHORT" and close_location <= 0.40:
            return "trend_pullback_reaction"
    return None


def _flow_ok(row: pd.Series, side: str) -> bool:
    delta_ratio = float(_get(row, "delta_ratio", np.nan))
    taker_ratio = float(_get(row, "taker_buy_ratio", np.nan))
    participation = float(_get(row, "participation_score", np.nan))
    if not np.isfinite(delta_ratio) or not np.isfinite(taker_ratio) or not np.isfinite(participation):
        return False
    if side == "LONG":
        return delta_ratio > 0 and taker_ratio >= 0.52 and participation >= 1.0
    return delta_ratio < 0 and taker_ratio <= 0.48 and participation >= 1.0


def _trap_veto(row: pd.Series, side: str) -> bool:
    fake_up = float(_get(row, "fake_breakout_up_score", 0.0) or 0.0)
    fake_down = float(_get(row, "fake_breakout_down_score", 0.0) or 0.0)
    buy_absorption = float(_get(row, "buy_absorption_score", 0.0) or 0.0)
    sell_absorption = float(_get(row, "sell_absorption_score", 0.0) or 0.0)
    bearish_cvd = _is_true(_get(row, "bearish_cvd_divergence", False))
    bullish_cvd = _is_true(_get(row, "bullish_cvd_divergence", False))
    if side == "LONG":
        return bearish_cvd or fake_up >= 1.0 or sell_absorption >= 1.5
    return bullish_cvd or fake_down >= 1.0 or buy_absorption >= 1.5


def _risk_ok(row: pd.Series) -> bool:
    atr_rank = float(_get(row, "atr_pct_rank_200", np.nan))
    atr_bucket = str(_get(row, "atr_regime_bucket", "unknown"))
    range_expansion = float(_get(row, "range_expansion_ratio", np.nan))
    rvol = float(_get(row, "rvol_20", np.nan))
    if not np.isfinite(atr_rank) or not np.isfinite(range_expansion) or not np.isfinite(rvol):
        return False
    return 0.15 <= atr_rank <= 0.90 and atr_bucket != "extreme" and range_expansion <= 2.5 and rvol >= 0.70


def _blocked_by(regime_ok: bool, location_ok: bool, trigger_ok: bool, flow_ok: bool, trap_veto: bool, risk_ok: bool) -> str | None:
    if not regime_ok:
        return "regime"
    if not location_ok:
        return "location"
    if not trigger_ok:
        return "trigger"
    if not flow_ok:
        return "flow"
    if trap_veto:
        return "trap"
    if not risk_ok:
        return "risk"
    return None


def _trace(row: pd.Series, side: str, trigger_type: str | None) -> str:
    payload = {
        "proxy_note": "flow/absorption fields are OHLCV/taker-volume proxies, not full order-flow confirmation",
        "side": side,
        "trigger_type": trigger_type,
        "trend_regime_bucket": str(_get(row, "trend_regime_bucket", "unknown")),
        "vwap_z_96": _round(_get(row, "vwap_z_96", np.nan)),
        "close_location_pct": _round(_get(row, "close_location_pct", np.nan)),
        "delta_ratio": _round(_get(row, "delta_ratio", np.nan)),
        "taker_buy_ratio": _round(_get(row, "taker_buy_ratio", np.nan)),
        "participation_score": _round(_get(row, "participation_score", np.nan)),
        "atr_pct_rank_200": _round(_get(row, "atr_pct_rank_200", np.nan)),
        "atr_regime_bucket": str(_get(row, "atr_regime_bucket", "unknown")),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _decision_row(timestamp: pd.Timestamp, row: pd.Series, side: str) -> dict[str, Any]:
    regime_ok = _regime_ok(row, side)
    location_ok = _location_ok(row, side)
    trigger_type = _trigger_type(row, side)
    trigger_ok = trigger_type is not None
    flow_ok = _flow_ok(row, side)
    trap_veto = _trap_veto(row, side)
    risk_ok = _risk_ok(row)
    blocked_by = _blocked_by(regime_ok, location_ok, trigger_ok, flow_ok, trap_veto, risk_ok)
    return {
        "timestamp": timestamp,
        "side": side,
        "regime_ok": bool(regime_ok),
        "location_ok": bool(location_ok),
        "trigger_ok": bool(trigger_ok),
        "trigger_type": trigger_type or "none",
        "flow_ok": bool(flow_ok),
        "trap_veto": bool(trap_veto),
        "risk_ok": bool(risk_ok),
        "entry_allowed": blocked_by is None,
        "blocked_by": blocked_by or "none",
        "decision_trace": _trace(row, side, trigger_type),
    }


def build_decision_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Build a long-format decision audit frame from an existing feature frame."""

    indexed = _as_feature_index(features)
    rows: list[dict[str, Any]] = []
    for timestamp, row in indexed.iterrows():
        for side in SIDES:
            rows.append(_decision_row(pd.Timestamp(timestamp), row, side))
    return pd.DataFrame(rows, columns=DECISION_COLUMNS)


def _value_counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).sort_index().to_dict().items()}


def _density(decisions: pd.DataFrame, freq: str) -> dict[str, Any]:
    allowed = decisions.loc[decisions["entry_allowed"]].copy()
    if allowed.empty:
        return {"periods": 0, "max": 0, "mean": 0.0}
    counts = allowed.set_index("timestamp").resample(freq).size()
    return {"periods": int(len(counts)), "max": int(counts.max()), "mean": _round(counts.mean())}


def _audit_status(decisions: pd.DataFrame) -> str:
    total = max(1, len(decisions))
    allowed = int(decisions["entry_allowed"].sum())
    rate = allowed / total
    if allowed < 5 or rate < 0.0005:
        return "TOO_SELECTIVE"
    if rate > 0.05:
        return "TOO_LOOSE"
    return "AUDIT_READY"


def summarize_decision_frame(decisions: pd.DataFrame) -> dict[str, Any]:
    """Summarize gate-level behavior without making an edge claim."""

    side_rows: dict[str, Any] = {}
    for side, group in decisions.groupby("side", sort=True):
        side_rows[str(side)] = {
            "rows": int(len(group)),
            "gate_pass_counts": {
                "regime_ok": int(group["regime_ok"].sum()),
                "location_ok": int(group["location_ok"].sum()),
                "trigger_ok": int(group["trigger_ok"].sum()),
                "flow_ok": int(group["flow_ok"].sum()),
                "trap_veto": int(group["trap_veto"].sum()),
                "risk_ok": int(group["risk_ok"].sum()),
                "entry_allowed": int(group["entry_allowed"].sum()),
            },
            "blocked_by": _value_counts(group["blocked_by"]),
            "trigger_type": _value_counts(group["trigger_type"]),
        }
    return {
        "rows": int(len(decisions)),
        "timestamps": int(decisions["timestamp"].nunique()) if not decisions.empty else 0,
        "entry_allowed": int(decisions["entry_allowed"].sum()) if not decisions.empty else 0,
        "entry_allowed_rate": _round(float(decisions["entry_allowed"].mean())) if not decisions.empty else 0.0,
        "status": _audit_status(decisions),
        "by_side": side_rows,
        "blocked_by": _value_counts(decisions["blocked_by"]) if not decisions.empty else {},
        "trigger_type": _value_counts(decisions["trigger_type"]) if not decisions.empty else {},
        "signal_density": {"daily": _density(decisions, "1D"), "weekly": _density(decisions, "1W")},
    }


def build_report(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    data_path = Path(data_dir)
    raw = load_historical_ohlcv(symbol, data_path, "15m", index=True)
    features = build_feature_frame(raw)
    decisions = build_decision_frame(features)
    return _build_report_from_frames(symbol, raw, decisions)


def _build_report_from_frames(symbol: str, raw: pd.DataFrame, decisions: pd.DataFrame) -> dict[str, Any]:
    summary = summarize_decision_frame(decisions)
    return {
        "schema_version": "decision_stack_evaluator_v1",
        "report": "SOL_DECISION_STACK_AUDIT_V1",
        "generated_at_utc": utc_run_id("decision_stack", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "backtest_edge_claim": False,
        "contract": {"candidate_file": False, "live_config": False, "approved_strategy": False},
        "feature_readiness": build_feature_readiness_report(raw),
        "rules": {
            "gate_order": ["regime", "location", "trigger", "flow", "trap", "risk"],
            "no_global_score": True,
            "proxy_note": "flow/absorption are proxy features; no full order-flow claim is made in V1",
        },
        "summary": summary,
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    summary = report.get("summary", {})
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "status": summary.get("status"),
        "entry_allowed": summary.get("entry_allowed"),
        "entry_allowed_rate": summary.get("entry_allowed_rate"),
    }


def print_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    print(
        f"{report['report']} | {report['symbol']} | status={summary['status']} "
        f"entry_allowed={summary['entry_allowed']} rate={summary['entry_allowed_rate']}"
    )
    for side, row in summary["by_side"].items():
        print(f"  {side}: allowed={row['gate_pass_counts']['entry_allowed']} blocked={row['blocked_by']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build research-only SOL decision stack audit")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--save", default="analysis/reports/decision_stack_audit_report.json")
    parser.add_argument("--save-frame", default=None)
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    raw = load_historical_ohlcv(args.symbol, data_dir, "15m", index=True)
    features = build_feature_frame(raw)
    decisions = build_decision_frame(features)
    report = _build_report_from_frames(args.symbol, raw, decisions)

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if args.save_frame:
        frame_path = Path(args.save_frame)
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        decisions.to_parquet(frame_path, index=False)
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.save_frame:
        print(f"Decision frame: {args.save_frame}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("decision_stack", args.symbol, "15m"),
            run_type="decision_stack",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=data_dir,
            script="analysis/decision_stack.py",
            params={"symbol": args.symbol.upper(), "save_frame": bool(args.save_frame)},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
