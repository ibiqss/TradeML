# -*- coding: utf-8 -*-
"""Upper-trap SHORT probe for recent sideways/negative SOL conditions.

This is a research-only expansion of the small range-absorption SHORT result.
It does not optimize thresholds, generate strategy candidates, promote anything,
or write live config. The probe asks whether failed upside liquidity events can
produce enough samples to become a validation target.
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

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.optimized_backtest import precompute_indicators  # noqa: E402
from analysis.probes.decision_stack_backtest import _summarize_result, run_signal_backtest  # noqa: E402
from analysis.probes.range_absorption_falsification_lab import add_session_label  # noqa: E402
from analysis.probes.range_scalping_probe_lab import RANGE_PROFILES, build_range_frame  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


UPPER_TRAP_VARIANTS = (
    "upper_reject_absorption_core",
    "upper_reject_absorption_loose",
    "failed_breakout_up_absorption",
    "vwap_overextension_trap",
    "session_filtered_upper_trap",
)

PROFILES = {
    "snap_8": RANGE_PROFILES["snap_8"],
    "snap_16": RANGE_PROFILES["snap_16"],
    "vwap_snap_proxy": RANGE_PROFILES["vwap_snap_proxy"],
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 0.0
    return round(numeric, digits)


def _as_indexed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(deep=True)
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.set_index("timestamp")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out.loc[~out.index.isna()].sort_index()
    out.index.name = "timestamp"
    return out


def _recent_start(index: pd.Index, recent_days: int | None) -> pd.Timestamp | None:
    if recent_days is None or len(index) == 0:
        return None
    return pd.Timestamp(index.max()) - pd.Timedelta(days=int(recent_days))


def build_upper_trap_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Add upper-trap context columns on top of the existing feature/range frame."""

    frame = build_range_frame(_as_indexed(features))
    frame = add_session_label(frame)
    soft_range = (
        frame["range_regime_v1"].fillna(False)
        | (
            frame["ema_50_slope_12_pct"].abs().le(0.12)
            & frame["atr_pct_rank_200"].le(0.75)
            & frame["range_expansion_ratio"].le(1.50)
        )
    )
    hard_veto = (
        frame["range_breakout_veto"].fillna(False)
        | frame["atr_regime_bucket"].eq("extreme")
        | frame["range_expansion_ratio"].gt(1.80)
    )
    weak_upper_close = frame["close_location_pct"].le(0.50)
    upper_location = frame["band_position_50"].ge(0.70) | frame["vwap_z_96"].ge(0.75)
    trap_source = (
        frame["upper_band_reject"].fillna(False)
        | frame["fake_breakout_up_score"].ge(1.0)
        | (frame.get("breakout_up_20", False).astype(bool) & weak_upper_close)
    )
    absorption = frame["buy_absorption_score"].fillna(0.0)
    frame["upper_trap_context_ok"] = soft_range & ~hard_veto
    frame["upper_trap_location_ok"] = upper_location
    frame["upper_trap_rejection_ok"] = trap_source & weak_upper_close
    frame["upper_trap_absorption_ok"] = absorption.ge(0.10)
    frame["upper_trap_score"] = (
        frame["upper_trap_context_ok"].astype(float)
        + frame["upper_trap_location_ok"].astype(float)
        + frame["upper_trap_rejection_ok"].astype(float)
        + frame["upper_trap_absorption_ok"].astype(float)
        + frame["buy_absorption_score"].clip(0.0, 1.0)
    )
    return frame


def _short_series(index: pd.Index) -> pd.Series:
    return pd.Series(["SHORT"] * len(index), index=pd.Index(index, name="timestamp"), dtype=object, name="side")


def generate_upper_trap_signals(
    frame: pd.DataFrame,
    variant: str,
    *,
    recent_days: int | None = 120,
) -> pd.Series:
    """Generate SHORT-only upper-trap signals for one frozen variant."""

    if variant not in UPPER_TRAP_VARIANTS:
        raise ValueError(f"unknown upper trap variant: {variant}")
    f = build_upper_trap_frame(frame) if "upper_trap_score" not in frame.columns else add_session_label(_as_indexed(frame))
    start = _recent_start(f.index, recent_days)
    base = f["upper_trap_context_ok"] & f["upper_trap_location_ok"] & f["upper_trap_rejection_ok"]

    if variant == "upper_reject_absorption_core":
        mask = (
            base
            & f["upper_band_reject"].fillna(False)
            & f["band_position_50"].ge(0.75)
            & f["close_location_pct"].le(0.45)
            & f["buy_absorption_score"].ge(0.15)
        )
    elif variant == "upper_reject_absorption_loose":
        mask = base & f["band_position_50"].ge(0.68) & f["close_location_pct"].le(0.52) & f["buy_absorption_score"].ge(0.08)
    elif variant == "failed_breakout_up_absorption":
        mask = (
            f["upper_trap_context_ok"]
            & (f["fake_breakout_up_score"].ge(1.0) | (f.get("breakout_up_20", False).astype(bool) & f["close_location_pct"].le(0.50)))
            & f["buy_absorption_score"].ge(0.08)
        )
    elif variant == "vwap_overextension_trap":
        mask = base & f["vwap_z_96"].ge(0.85) & f["close_location_pct"].le(0.48) & f["buy_absorption_score"].ge(0.08)
    else:
        mask = (
            base
            & f["session_label"].isin(["europe", "us"])
            & f["band_position_50"].ge(0.70)
            & f["buy_absorption_score"].ge(0.10)
            & f["rvol_bucket"].ne("surge")
        )

    if start is not None:
        mask &= f.index >= start
    return _short_series(f.index[mask.fillna(False)]).sort_index()


def _slice_recent(df: pd.DataFrame, recent_days: int | None) -> pd.DataFrame:
    if recent_days is None or df.empty:
        return df.copy()
    start = _recent_start(df.index, recent_days)
    return df.loc[df.index >= start].copy()


def _run_profile(df: pd.DataFrame, signals: pd.Series, profile: dict[str, Any], *, stress: bool = False) -> dict[str, Any]:
    return run_signal_backtest(df, signals, profile, stress=stress, risk_per_trade=0.005)


def _side_session_summary(trades: pd.DataFrame, frame: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {}
    enriched = trades.copy()
    enriched["signal_time"] = pd.to_datetime(enriched["entry_time"]) - pd.Timedelta(minutes=15)
    sessions = frame[["session_label", "upper_trap_score", "buy_absorption_score", "band_position_50", "vwap_z_96"]].reset_index()
    sessions = sessions.rename(columns={"timestamp": "signal_time"})
    enriched = enriched.merge(sessions, on="signal_time", how="left")
    rows = {}
    for session, group in enriched.groupby("session_label", dropna=False):
        wins = group.loc[group["pnl"] > 0]
        losses = group.loc[group["pnl"] < 0]
        gross_loss = abs(losses["pnl"].sum())
        pf = float(wins["pnl"].sum() / gross_loss) if gross_loss > 0 else (999.0 if wins["pnl"].sum() > 0 else 0.0)
        rows[str(session)] = {
            "trades": int(len(group)),
            "profit_factor": _round(pf),
            "pnl": _round(group["pnl"].sum(), 2),
            "win_rate": _round((group["pnl"] > 0).mean() * 100.0, 2),
            "avg_upper_trap_score": _round(group["upper_trap_score"].mean()),
            "avg_buy_absorption_score": _round(group["buy_absorption_score"].mean()),
        }
    return rows


def classify_probe(best: dict[str, Any], stress: dict[str, Any], signal_count: int) -> str:
    trades = int(best.get("total_trades", 0) or 0)
    pf = float(best.get("profit_factor", 0.0) or 0.0)
    pnl = float(best.get("total_pnl_pct", 0.0) or 0.0)
    stress_pf = float(stress.get("profit_factor", 0.0) or 0.0)
    if trades >= 80 and pf >= 1.20 and pnl > 0 and stress_pf >= 1.0:
        return "UPPER_TRAP_EDGE_CANDIDATE"
    if trades >= 30 and pf >= 1.05 and pnl > 0 and stress_pf >= 0.95:
        return "UPPER_TRAP_WEAK_EDGE_RESEARCH_MORE"
    if signal_count >= 15 and pf > 1.0 and pnl > 0:
        return "MICRO_EDGE_NEEDS_MORE_SAMPLE"
    if signal_count < 15:
        return "INSUFFICIENT_SAMPLE"
    return "NO_UPPER_TRAP_EDGE"


def evaluate_upper_trap_variants(
    df: pd.DataFrame,
    features: pd.DataFrame,
    *,
    recent_days: int = 120,
    profiles: dict[str, dict[str, Any]] = PROFILES,
) -> dict[str, Any]:
    frame = build_upper_trap_frame(features)
    recent_raw = _slice_recent(_as_indexed(df), recent_days)
    bt_df = precompute_indicators(recent_raw)
    recent_frame = _slice_recent(frame, recent_days)
    results: dict[str, Any] = {}

    for variant in UPPER_TRAP_VARIANTS:
        signals = generate_upper_trap_signals(frame, variant, recent_days=recent_days)
        profile_rows: dict[str, Any] = {}
        best_name = None
        best_summary = None
        best_result = None
        for profile_name, profile in profiles.items():
            result = _run_profile(bt_df, signals, profile)
            summary = _summarize_result(result)
            profile_rows[profile_name] = summary
            if summary.get("status") == "OK" and (
                best_summary is None
                or float(summary.get("profit_factor", 0.0)) > float(best_summary.get("profit_factor", 0.0))
                or (
                    float(summary.get("profit_factor", 0.0)) == float(best_summary.get("profit_factor", 0.0))
                    and float(summary.get("total_pnl_pct", -999.0)) > float(best_summary.get("total_pnl_pct", -999.0))
                )
            ):
                best_name = profile_name
                best_summary = summary
                best_result = result

        stress = {"status": "NO_TRADES"}
        session_summary = {}
        if best_name:
            stress = _summarize_result(_run_profile(bt_df, signals, profiles[best_name], stress=True))
            trades = best_result.get("trades", pd.DataFrame()) if isinstance(best_result, dict) else pd.DataFrame()
            session_summary = _side_session_summary(trades, recent_frame)

        results[variant] = {
            "signal_count": int(len(signals)),
            "short_count": int((signals == "SHORT").sum()) if not signals.empty else 0,
            "best_profile": best_name,
            "best_result": best_summary or {"status": "NO_TRADES"},
            "stress_result_for_best": stress,
            "session_summary": session_summary,
            "classification": classify_probe(best_summary or {}, stress, int(len(signals))),
            "profiles": profile_rows,
        }
    return results


def _ranked(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for variant, result in results.items():
        best = result.get("best_result", {})
        stress = result.get("stress_result_for_best", {})
        rows.append(
            {
                "variant": variant,
                "classification": result.get("classification"),
                "signals": result.get("signal_count"),
                "best_profile": result.get("best_profile"),
                "trades": best.get("total_trades"),
                "profit_factor": best.get("profit_factor"),
                "total_pnl_pct": best.get("total_pnl_pct"),
                "stress_profit_factor": stress.get("profit_factor"),
            }
        )
    return sorted(rows, key=lambda row: (float(row.get("profit_factor") or 0.0), float(row.get("total_pnl_pct") or -999.0)), reverse=True)


def _recommend(results: dict[str, Any]) -> str:
    classes = [row.get("classification") for row in results.values()]
    if "UPPER_TRAP_EDGE_CANDIDATE" in classes:
        return "VALIDATE_UPPER_TRAP_SHORT_NO_LIVE"
    if "UPPER_TRAP_WEAK_EDGE_RESEARCH_MORE" in classes:
        return "RUN_FALSIFICATION_AND_WALK_FORWARD_FOR_UPPER_TRAP_SHORT"
    if "MICRO_EDGE_NEEDS_MORE_SAMPLE" in classes:
        return "COLLECT_MORE_UPPER_TRAP_EVENTS_AND_ADD_BTC_CONTEXT"
    return "DO_NOT_TRADE_UPPER_TRAP_SHORT"


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    recent_days: int = 120,
) -> dict[str, Any]:
    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    results = evaluate_upper_trap_variants(raw, features, recent_days=recent_days)
    recent = _slice_recent(raw, recent_days)
    return {
        "schema_version": "upper_trap_short_probe_v1",
        "report": "SOL_UPPER_TRAP_SHORT_PROBE_LAB_V1",
        "generated_at_utc": utc_run_id("upper_trap_short_probe", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "recent_days": int(recent_days),
        "date_range": {
            "start": pd.Timestamp(recent.index.min()) if len(recent) else None,
            "end": pd.Timestamp(recent.index.max()) if len(recent) else None,
            "bars": int(len(recent)),
        },
        "variants": list(UPPER_TRAP_VARIANTS),
        "profiles": PROFILES,
        "variant_results": results,
        "ranked_variants": _ranked(results),
        "recommendation": _recommend(results),
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "recent_days": report.get("recent_days"),
        "recommendation": report.get("recommendation"),
        "best_variants": report.get("ranked_variants", [])[:5],
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | recommendation={report['recommendation']}")
    for row in report.get("ranked_variants", [])[:8]:
        print(
            f"  {row['variant']}: {row['classification']} profile={row['best_profile']} "
            f"signals={row['signals']} trades={row['trades']} PF={row['profit_factor']} "
            f"PnL%={row['total_pnl_pct']} stressPF={row['stress_profit_factor']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run recent SOL upper-trap SHORT research probe")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--recent-days", type=int, default=120)
    parser.add_argument("--save", default="analysis/reports/upper_trap_short_probe_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, recent_days=args.recent_days)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("upper_trap_short_probe", args.symbol, "15m"),
            run_type="upper_trap_short_probe",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/upper_trap_short_probe_lab.py",
            params={"recent_days": args.recent_days, "research_only": True},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
