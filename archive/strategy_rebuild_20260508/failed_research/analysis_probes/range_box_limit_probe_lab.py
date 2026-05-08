# -*- coding: utf-8 -*-
"""Range box limit-entry probe for sideways SOL markets.

Research-only. This lab tests range scalping with a range-native execution
model: place a limit-style order near a dynamic band edge, invalidate outside
the box, and harvest the box midpoint/VWAP snap. It intentionally does not use
the trend-oriented optimized backtest engine.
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

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.probes.range_absorption_falsification_lab import add_session_label  # noqa: E402
from analysis.probes.range_scalping_probe_lab import build_range_frame  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


@dataclass(frozen=True)
class RangeBoxProfile:
    entry_offset_atr: float
    stop_buffer_atr: float
    fill_window_bars: int
    max_hold_bars: int
    min_box_atr: float
    cost_bps_round_trip: float
    target: str


PROFILES: dict[str, RangeBoxProfile] = {
    "mid_snap_12": RangeBoxProfile(
        entry_offset_atr=0.10,
        stop_buffer_atr=0.55,
        fill_window_bars=4,
        max_hold_bars=12,
        min_box_atr=2.0,
        cost_bps_round_trip=12.0,
        target="mid",
    ),
    "vwap_snap_16": RangeBoxProfile(
        entry_offset_atr=0.10,
        stop_buffer_atr=0.70,
        fill_window_bars=4,
        max_hold_bars=16,
        min_box_atr=2.2,
        cost_bps_round_trip=12.0,
        target="vwap_or_mid",
    ),
    "tight_mid_8": RangeBoxProfile(
        entry_offset_atr=0.05,
        stop_buffer_atr=0.45,
        fill_window_bars=3,
        max_hold_bars=8,
        min_box_atr=1.8,
        cost_bps_round_trip=12.0,
        target="mid",
    ),
}

VARIANTS = (
    "balanced_box_edges",
    "lower_edge_long_only",
    "upper_edge_short_only",
    "absorption_confirmed_edges",
    "asia_absorption_edges",
    "asia_lower_edge_long",
    "asia_upper_edge_short",
    "quiet_session_box_edges",
)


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


def build_range_box_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Build causal dynamic box context from the current feature layer."""

    frame = build_range_frame(_as_indexed(features))
    frame = add_session_label(frame)
    atr = frame["atr_14"].replace(0, np.nan)
    box_height = frame["rolling_high_50"] - frame["rolling_low_50"]
    frame["range_box_height_atr_50"] = box_height / atr
    frame["range_box_mid_50"] = (frame["rolling_high_50"] + frame["rolling_low_50"]) / 2.0
    frame["range_box_quality_ok"] = (
        frame["range_regime_v1"].fillna(False)
        & ~frame["range_breakout_veto"].fillna(False)
        & frame["atr_pct_rank_200"].le(0.75)
        & frame["range_expansion_ratio"].le(1.45)
        & frame["rvol_bucket"].ne("surge")
        & frame["range_box_height_atr_50"].ge(1.8)
    )
    frame["near_lower_edge"] = frame["band_position_50"].le(0.32)
    frame["near_upper_edge"] = frame["band_position_50"].ge(0.68)
    return frame


def generate_range_box_intents(
    frame: pd.DataFrame,
    variant: str,
    *,
    recent_days: int | None = 120,
) -> pd.DataFrame:
    """Return one intent row per closed decision candle and side."""

    if variant not in VARIANTS:
        raise ValueError(f"unknown range box variant: {variant}")
    f = build_range_box_frame(frame) if "range_box_quality_ok" not in frame.columns else add_session_label(_as_indexed(frame))
    start = _recent_start(f.index, recent_days)
    base = f["range_box_quality_ok"].fillna(False)
    long_mask = base & f["near_lower_edge"].fillna(False)
    short_mask = base & f["near_upper_edge"].fillna(False)

    if variant == "lower_edge_long_only":
        short_mask &= False
    elif variant == "upper_edge_short_only":
        long_mask &= False
    elif variant == "absorption_confirmed_edges":
        long_mask &= f["sell_absorption_score"].ge(0.08)
        short_mask &= f["buy_absorption_score"].ge(0.08)
    elif variant == "asia_absorption_edges":
        asia = f["session_label"].eq("asia")
        long_mask &= asia & f["sell_absorption_score"].ge(0.08)
        short_mask &= asia & f["buy_absorption_score"].ge(0.08)
    elif variant == "asia_lower_edge_long":
        long_mask &= f["session_label"].eq("asia")
        short_mask &= False
    elif variant == "asia_upper_edge_short":
        long_mask &= False
        short_mask &= f["session_label"].eq("asia")
    elif variant == "quiet_session_box_edges":
        session_ok = f["session_label"].isin(["asia", "europe"])
        long_mask &= session_ok & f["rvol_20"].le(1.25)
        short_mask &= session_ok & f["rvol_20"].le(1.25)

    if start is not None:
        long_mask &= f.index >= start
        short_mask &= f.index >= start

    rows = []
    for side, mask in (("LONG", long_mask), ("SHORT", short_mask)):
        selected = f.loc[mask.fillna(False)]
        for ts, row in selected.iterrows():
            rows.append(
                {
                    "signal_time": pd.Timestamp(ts),
                    "side": side,
                    "box_low": float(row["rolling_low_50"]),
                    "box_high": float(row["rolling_high_50"]),
                    "box_mid": float(row["range_box_mid_50"]),
                    "vwap_96": float(row["vwap_96"]),
                    "atr": float(row["atr_14"]),
                    "session_label": str(row.get("session_label", "unknown")),
                    "band_position_50": float(row["band_position_50"]),
                    "buy_absorption_score": float(row.get("buy_absorption_score", 0.0) or 0.0),
                    "sell_absorption_score": float(row.get("sell_absorption_score", 0.0) or 0.0),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["signal_time", "side"])
    return pd.DataFrame(rows).sort_values(["signal_time", "side"]).reset_index(drop=True)


def _target_price(intent: pd.Series, profile: RangeBoxProfile) -> float:
    side = str(intent["side"])
    mid = float(intent["box_mid"])
    vwap = float(intent["vwap_96"])
    if profile.target == "mid" or not np.isfinite(vwap):
        return mid
    if side == "LONG":
        return min(max(vwap, float(intent["box_low"])), mid if mid > float(intent["box_low"]) else vwap)
    return max(min(vwap, float(intent["box_high"])), mid if mid < float(intent["box_high"]) else vwap)


def _simulate_one_intent(df: pd.DataFrame, intent: pd.Series, profile: RangeBoxProfile) -> dict[str, Any] | None:
    signal_time = pd.Timestamp(intent["signal_time"])
    side = str(intent["side"])
    if signal_time not in df.index:
        return None
    signal_pos = df.index.get_loc(signal_time)
    if not isinstance(signal_pos, (int, np.integer)):
        return None
    atr = float(intent["atr"])
    if not np.isfinite(atr) or atr <= 0:
        return None
    box_low = float(intent["box_low"])
    box_high = float(intent["box_high"])
    if (box_high - box_low) / atr < profile.min_box_atr:
        return None

    if side == "LONG":
        limit_price = box_low + profile.entry_offset_atr * atr
        stop_price = box_low - profile.stop_buffer_atr * atr
    else:
        limit_price = box_high - profile.entry_offset_atr * atr
        stop_price = box_high + profile.stop_buffer_atr * atr
    target_price = _target_price(intent, profile)
    if side == "LONG" and target_price <= limit_price:
        return None
    if side == "SHORT" and target_price >= limit_price:
        return None

    fill_pos = None
    fill_time = None
    for pos in range(signal_pos + 1, min(signal_pos + 1 + profile.fill_window_bars, len(df))):
        bar = df.iloc[pos]
        if side == "LONG" and float(bar["low"]) <= limit_price:
            fill_pos = pos
            fill_time = pd.Timestamp(df.index[pos])
            break
        if side == "SHORT" and float(bar["high"]) >= limit_price:
            fill_pos = pos
            fill_time = pd.Timestamp(df.index[pos])
            break
    if fill_pos is None or fill_time is None:
        return {
            "signal_time": signal_time,
            "side": side,
            "status": "NOT_FILLED",
            "reason": "NO_LIMIT_TOUCH",
            "entry_price": limit_price,
            "target_price": target_price,
            "stop_price": stop_price,
        }

    exit_time = pd.Timestamp(df.index[min(fill_pos + profile.max_hold_bars, len(df) - 1)])
    exit_price = float(df.loc[exit_time, "close"])
    reason = "MAX_TIME"
    for pos in range(fill_pos, min(fill_pos + profile.max_hold_bars + 1, len(df))):
        bar = df.iloc[pos]
        high = float(bar["high"])
        low = float(bar["low"])
        if side == "LONG":
            # Conservative same-bar ambiguity: stop before target.
            if low <= stop_price:
                exit_time = pd.Timestamp(df.index[pos])
                exit_price = stop_price
                reason = "STOP"
                break
            if high >= target_price:
                exit_time = pd.Timestamp(df.index[pos])
                exit_price = target_price
                reason = "TARGET"
                break
        else:
            if high >= stop_price:
                exit_time = pd.Timestamp(df.index[pos])
                exit_price = stop_price
                reason = "STOP"
                break
            if low <= target_price:
                exit_time = pd.Timestamp(df.index[pos])
                exit_price = target_price
                reason = "TARGET"
                break

    gross_return = (exit_price - limit_price) / limit_price if side == "LONG" else (limit_price - exit_price) / limit_price
    net_return = gross_return - (profile.cost_bps_round_trip / 10_000.0)
    risk = abs(limit_price - stop_price)
    reward = abs(target_price - limit_price)
    r_multiple = ((exit_price - limit_price) / risk if side == "LONG" else (limit_price - exit_price) / risk) - (
        profile.cost_bps_round_trip / 10_000.0 * limit_price / risk
    )
    return {
        "signal_time": signal_time,
        "entry_time": fill_time,
        "exit_time": exit_time,
        "side": side,
        "status": "FILLED",
        "reason": reason,
        "entry_price": limit_price,
        "exit_price": exit_price,
        "target_price": target_price,
        "stop_price": stop_price,
        "gross_return_pct": gross_return * 100.0,
        "net_return_pct": net_return * 100.0,
        "r_multiple": r_multiple,
        "planned_reward_risk": reward / risk if risk > 0 else np.nan,
        "holding_bars": int(max(0, df.index.get_loc(exit_time) - fill_pos)),
        "session_label": str(intent.get("session_label", "unknown")),
        "band_position_50": float(intent.get("band_position_50", np.nan)),
        "buy_absorption_score": float(intent.get("buy_absorption_score", np.nan)),
        "sell_absorption_score": float(intent.get("sell_absorption_score", np.nan)),
    }


def simulate_range_box_trades(df: pd.DataFrame, intents: pd.DataFrame, profile: RangeBoxProfile) -> pd.DataFrame:
    """Simulate range-native limit fills and exits for frozen intents."""

    market = _as_indexed(df)
    rows = []
    for _, intent in intents.iterrows():
        row = _simulate_one_intent(market, intent, profile)
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_trades(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {"status": "NO_TRADES", "total_intents": 0, "filled_trades": 0}
    filled = trades.loc[trades["status"].eq("FILLED")].copy()
    if filled.empty:
        return {"status": "NO_FILLS", "total_intents": int(len(trades)), "filled_trades": 0}
    wins = filled.loc[filled["net_return_pct"] > 0]
    losses = filled.loc[filled["net_return_pct"] < 0]
    gross_loss = abs(losses["net_return_pct"].sum())
    pf = float(wins["net_return_pct"].sum() / gross_loss) if gross_loss > 0 else (999.0 if wins["net_return_pct"].sum() > 0 else 0.0)
    return {
        "status": "OK",
        "total_intents": int(len(trades)),
        "filled_trades": int(len(filled)),
        "fill_rate": _round(len(filled) / len(trades) * 100.0, 2),
        "win_rate": _round((filled["net_return_pct"] > 0).mean() * 100.0, 2),
        "profit_factor": _round(pf),
        "total_net_return_pct_sum": _round(filled["net_return_pct"].sum(), 2),
        "avg_net_return_pct": _round(filled["net_return_pct"].mean(), 4),
        "avg_r_multiple": _round(filled["r_multiple"].mean(), 4),
        "avg_holding_bars": _round(filled["holding_bars"].mean(), 2),
        "reason_counts": {str(k): int(v) for k, v in filled["reason"].value_counts().to_dict().items()},
        "side_summary": _side_summary(filled),
        "session_summary": _session_summary(filled),
    }


def _side_summary(filled: pd.DataFrame) -> dict[str, Any]:
    rows = {}
    for side, group in filled.groupby("side"):
        wins = group.loc[group["net_return_pct"] > 0]
        losses = group.loc[group["net_return_pct"] < 0]
        gross_loss = abs(losses["net_return_pct"].sum())
        pf = float(wins["net_return_pct"].sum() / gross_loss) if gross_loss > 0 else (999.0 if wins["net_return_pct"].sum() > 0 else 0.0)
        rows[str(side)] = {
            "trades": int(len(group)),
            "profit_factor": _round(pf),
            "win_rate": _round((group["net_return_pct"] > 0).mean() * 100.0, 2),
            "net_return_pct_sum": _round(group["net_return_pct"].sum(), 2),
        }
    return rows


def _session_summary(filled: pd.DataFrame) -> dict[str, Any]:
    rows = {}
    for session, group in filled.groupby("session_label", dropna=False):
        wins = group.loc[group["net_return_pct"] > 0]
        losses = group.loc[group["net_return_pct"] < 0]
        gross_loss = abs(losses["net_return_pct"].sum())
        pf = float(wins["net_return_pct"].sum() / gross_loss) if gross_loss > 0 else (999.0 if wins["net_return_pct"].sum() > 0 else 0.0)
        rows[str(session)] = {
            "trades": int(len(group)),
            "profit_factor": _round(pf),
            "net_return_pct_sum": _round(group["net_return_pct"].sum(), 2),
            "win_rate": _round((group["net_return_pct"] > 0).mean() * 100.0, 2),
        }
    return rows


def classify_range_box(summary: dict[str, Any]) -> str:
    filled = int(summary.get("filled_trades", 0) or 0)
    pf = float(summary.get("profit_factor", 0.0) or 0.0)
    ret = float(summary.get("total_net_return_pct_sum", 0.0) or 0.0)
    if filled >= 80 and pf >= 1.20 and ret > 0:
        return "RANGE_BOX_EDGE_CANDIDATE"
    if filled >= 30 and pf >= 1.05 and ret > 0:
        return "RANGE_BOX_WEAK_EDGE_RESEARCH_MORE"
    if filled < 30 and pf > 1.0 and ret > 0:
        return "MICRO_SAMPLE_ONLY"
    if filled < 20:
        return "INSUFFICIENT_SAMPLE"
    return "NO_RANGE_BOX_EDGE"


def evaluate_range_box_variants(
    df: pd.DataFrame,
    features: pd.DataFrame,
    *,
    recent_days: int = 120,
) -> tuple[dict[str, Any], pd.DataFrame]:
    frame = build_range_box_frame(features)
    market = _as_indexed(df)
    start = _recent_start(market.index, recent_days)
    if start is not None:
        market = market.loc[market.index >= start].copy()
    results = {}
    all_trades = []
    for variant in VARIANTS:
        intents = generate_range_box_intents(frame, variant, recent_days=recent_days)
        profile_results = {}
        best_profile = None
        best_summary = None
        best_trades = pd.DataFrame()
        for profile_name, profile in PROFILES.items():
            trades = simulate_range_box_trades(market, intents, profile)
            summary = summarize_trades(trades)
            profile_results[profile_name] = summary
            if summary.get("status") == "OK" and (
                best_summary is None
                or float(summary.get("profit_factor", 0.0)) > float(best_summary.get("profit_factor", 0.0))
                or (
                    float(summary.get("profit_factor", 0.0)) == float(best_summary.get("profit_factor", 0.0))
                    and float(summary.get("total_net_return_pct_sum", -999.0)) > float(best_summary.get("total_net_return_pct_sum", -999.0))
                )
            ):
                best_profile = profile_name
                best_summary = summary
                best_trades = trades.copy()
        if not best_trades.empty:
            best_trades["variant"] = variant
            best_trades["profile"] = best_profile
            all_trades.append(best_trades)
        results[variant] = {
            "intent_count": int(len(intents)),
            "long_intents": int((intents["side"] == "LONG").sum()) if not intents.empty else 0,
            "short_intents": int((intents["side"] == "SHORT").sum()) if not intents.empty else 0,
            "best_profile": best_profile,
            "best_result": best_summary or {"status": "NO_TRADES"},
            "classification": classify_range_box(best_summary or {}),
            "profiles": profile_results,
        }
    trade_frame = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    return results, trade_frame


def _ranked(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for variant, result in results.items():
        best = result.get("best_result", {})
        rows.append(
            {
                "variant": variant,
                "classification": result.get("classification"),
                "intents": result.get("intent_count"),
                "long_intents": result.get("long_intents"),
                "short_intents": result.get("short_intents"),
                "best_profile": result.get("best_profile"),
                "filled_trades": best.get("filled_trades"),
                "fill_rate": best.get("fill_rate"),
                "profit_factor": best.get("profit_factor"),
                "total_net_return_pct_sum": best.get("total_net_return_pct_sum"),
                "avg_r_multiple": best.get("avg_r_multiple"),
            }
        )
    return sorted(
        rows,
        key=lambda row: (float(row.get("profit_factor") or 0.0), float(row.get("total_net_return_pct_sum") or -999.0)),
        reverse=True,
    )


def _recommend(results: dict[str, Any]) -> str:
    classes = [row.get("classification") for row in results.values()]
    if "RANGE_BOX_EDGE_CANDIDATE" in classes:
        return "VALIDATE_RANGE_BOX_LIMIT_MODEL_NO_LIVE"
    if "RANGE_BOX_WEAK_EDGE_RESEARCH_MORE" in classes:
        return "FALSIFY_RANGE_BOX_WITH_RANDOM_AND_WALK_FORWARD"
    if "MICRO_SAMPLE_ONLY" in classes:
        return "DO_NOT_TRADE_EXPAND_RANGE_BOX_SAMPLE"
    return "RANGE_BOX_NOT_READY"


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    recent_days: int = 120,
) -> tuple[dict[str, Any], pd.DataFrame]:
    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    results, trades = evaluate_range_box_variants(raw, features, recent_days=recent_days)
    recent = raw.loc[raw.index >= _recent_start(raw.index, recent_days)].copy() if recent_days else raw
    report = {
        "schema_version": "range_box_limit_probe_v1",
        "report": "SOL_RANGE_BOX_LIMIT_PROBE_LAB_V1",
        "generated_at_utc": utc_run_id("range_box_limit_probe", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "execution_model": "limit_style_band_edge_entry_mid_or_vwap_exit",
        "recent_days": int(recent_days),
        "date_range": {
            "start": pd.Timestamp(recent.index.min()) if len(recent) else None,
            "end": pd.Timestamp(recent.index.max()) if len(recent) else None,
            "bars": int(len(recent)),
        },
        "profiles": {name: profile.__dict__ for name, profile in PROFILES.items()},
        "variants": list(VARIANTS),
        "variant_results": results,
        "ranked_variants": _ranked(results),
        "recommendation": _recommend(results),
    }
    return report, trades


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
            f"intents={row['intents']} fills={row['filled_trades']} PF={row['profit_factor']} "
            f"netSum%={row['total_net_return_pct_sum']} avgR={row['avg_r_multiple']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL range-box limit-entry probe")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--recent-days", type=int, default=120)
    parser.add_argument("--save", default="analysis/reports/range_box_limit_probe_report.json")
    parser.add_argument("--save-trades", default=None)
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report, trades = build_report(args.symbol, args.data_dir, recent_days=args.recent_days)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_trades:
        trade_path = Path(args.save_trades)
        trade_path.parent.mkdir(parents=True, exist_ok=True)
        trades.to_parquet(trade_path, index=False)
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.save_trades:
        print(f"Trades: {args.save_trades}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("range_box_limit_probe", args.symbol, "15m"),
            run_type="range_box_limit_probe",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/range_box_limit_probe_lab.py",
            params={"recent_days": args.recent_days, "research_only": True},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
