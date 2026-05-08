# -*- coding: utf-8 -*-
"""Falsification lab for the recent range-absorption short micro-edge.

Research-only probe. This module does not create strategy candidates, live
configs, approved strategies, or optimizer artifacts. Its job is to test whether
the small recent SHORT-only absorption result is timing-specific or random-like.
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
from analysis.probes.range_scalping_probe_lab import RANGE_PROFILES, build_range_frame  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


TARGET_PROFILE = "vwap_snap_proxy"
TARGET_VARIANTS = {
    "loose_abs015_band75_short": {"absorption_threshold": 0.15, "short_band_min": 0.75},
    "strict_abs025_band75_short": {"absorption_threshold": 0.25, "short_band_min": 0.75},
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


def add_session_label(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic broad crypto session labels."""

    out = _as_indexed(frame)
    hours = pd.Series(out.index.hour, index=out.index)
    out["session_label"] = np.select(
        [hours.lt(8), hours.ge(8) & hours.lt(16), hours.ge(16)],
        ["asia", "europe", "us"],
        default="unknown",
    )
    return out


def _ensure_range_frame(features: pd.DataFrame) -> pd.DataFrame:
    frame = _as_indexed(features)
    required = {
        "range_regime_v1",
        "range_breakout_veto",
        "upper_band_reject",
        "band_position_50",
        "close_location_pct",
        "buy_absorption_score",
    }
    if not required.issubset(frame.columns):
        frame = build_range_frame(frame)
    return add_session_label(frame)


def _recent_start(index: pd.Index, recent_days: int | None) -> pd.Timestamp | None:
    if recent_days is None or len(index) == 0:
        return None
    return pd.Timestamp(index.max()) - pd.Timedelta(days=int(recent_days))


def build_absorption_short_signals(
    frame: pd.DataFrame,
    *,
    absorption_threshold: float = 0.15,
    short_band_min: float = 0.75,
    recent_days: int | None = 120,
) -> pd.Series:
    """Build the SHORT-only upper-band absorption/reject micro-edge signal."""

    f = _ensure_range_frame(frame)
    start = _recent_start(f.index, recent_days)
    mask = (
        f["range_regime_v1"].fillna(False)
        & ~f["range_breakout_veto"].fillna(False)
        & f["upper_band_reject"].fillna(False)
        & f["band_position_50"].ge(float(short_band_min))
        & f["close_location_pct"].le(0.45)
        & f["buy_absorption_score"].ge(float(absorption_threshold))
    )
    if start is not None:
        mask &= f.index >= start
    index = f.index[mask]
    return pd.Series(["SHORT"] * len(index), index=index, dtype=object, name="side")


def _eligible_index(frame: pd.DataFrame, recent_days: int | None, *, reserve_bars: int = 16) -> pd.Index:
    f = _ensure_range_frame(frame)
    start = _recent_start(f.index, recent_days)
    eligible = f.index if start is None else f.index[f.index >= start]
    if reserve_bars > 0 and len(eligible) > reserve_bars:
        eligible = eligible[:-reserve_bars]
    return pd.Index(eligible)


def build_shifted_controls(
    frame: pd.DataFrame,
    signals: pd.Series,
    shifts: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, pd.Series]:
    """Shift signal timestamps forward by bar count while preserving side."""

    f = _ensure_range_frame(frame)
    positions = {pd.Timestamp(ts): i for i, ts in enumerate(f.index)}
    controls: dict[str, pd.Series] = {}
    for shift in shifts:
        rows: list[tuple[pd.Timestamp, str]] = []
        for ts, side in signals.dropna().items():
            pos = positions.get(pd.Timestamp(ts))
            if pos is None:
                continue
            shifted_pos = pos + int(shift)
            if shifted_pos >= len(f.index):
                continue
            rows.append((pd.Timestamp(f.index[shifted_pos]), str(side)))
        if rows:
            control = pd.DataFrame(rows, columns=["timestamp", "side"]).drop_duplicates("timestamp")
            controls[f"shift_plus_{shift}"] = control.set_index("timestamp")["side"].sort_index()
        else:
            controls[f"shift_plus_{shift}"] = pd.Series(dtype=object, name="side")
    return controls


def _sample_unique(rng: np.random.Generator, pool: pd.Index, size: int) -> pd.Index:
    if size <= 0 or len(pool) == 0:
        return pd.Index([])
    replace = len(pool) < size
    selected = rng.choice(np.asarray(pool), size=size, replace=replace)
    return pd.Index(pd.to_datetime(selected)).drop_duplicates().sort_values()


def _build_one_random_session_matched(
    frame: pd.DataFrame,
    signals: pd.Series,
    rng: np.random.Generator,
    recent_days: int | None,
) -> tuple[pd.Series, str]:
    f = _ensure_range_frame(frame)
    eligible = pd.Index(_eligible_index(f, recent_days))
    signal_sessions = f.reindex(signals.index)["session_label"].fillna("unknown")
    sampled: list[pd.Timestamp] = []
    fallback_level = "session_exact"
    for session, count in signal_sessions.value_counts().to_dict().items():
        session_pool = f.index[f["session_label"].eq(session)]
        session_pool = session_pool.intersection(eligible)
        if len(session_pool) < int(count):
            fallback_level = "global_recent"
            session_pool = eligible
        sampled.extend(list(_sample_unique(rng, session_pool, int(count))))
    sampled_index = pd.Index(pd.to_datetime(sampled)).drop_duplicates().sort_values()
    return pd.Series(["SHORT"] * len(sampled_index), index=sampled_index, dtype=object, name="side"), fallback_level


def build_random_controls(
    frame: pd.DataFrame,
    signals: pd.Series,
    *,
    runs: int = 300,
    seed: int = 42,
    recent_days: int | None = 120,
    match_session: bool = True,
) -> dict[str, Any]:
    """Create deterministic matched random SHORT controls."""

    f = _ensure_range_frame(frame)
    rng = np.random.default_rng(seed)
    count = int(len(signals.dropna()))
    eligible = _eligible_index(f, recent_days)
    rows = []
    for run in range(int(runs)):
        if match_session and count > 0:
            series, fallback = _build_one_random_session_matched(f, signals, rng, recent_days)
        else:
            sampled = _sample_unique(rng, eligible, count)
            series = pd.Series(["SHORT"] * len(sampled), index=sampled, dtype=object, name="side")
            fallback = "global_recent"
        rows.append({"run": run, "signals": series, "fallback_level": fallback})
    return {
        "runs": rows,
        "seed": int(seed),
        "requested_runs": int(runs),
        "signal_count": count,
        "match_session": bool(match_session),
        "eligible_count": int(len(eligible)),
    }


def run_signal_set(
    df: pd.DataFrame,
    signals: pd.Series,
    *,
    profile_name: str = TARGET_PROFILE,
    stress: bool = False,
) -> dict[str, Any]:
    """Run one signal set with the existing backtest contract."""

    profile = RANGE_PROFILES[profile_name]
    return run_signal_backtest(df, signals, profile, stress=stress, risk_per_trade=0.005)


def _null_distribution(
    df: pd.DataFrame,
    random_controls: dict[str, Any],
    *,
    profile_name: str = TARGET_PROFILE,
) -> dict[str, Any]:
    rows = []
    fallback_counts: dict[str, int] = {}
    for row in random_controls.get("runs", []):
        result = _summarize_result(run_signal_set(df, row["signals"], profile_name=profile_name))
        fallback = str(row.get("fallback_level", "unknown"))
        fallback_counts[fallback] = fallback_counts.get(fallback, 0) + 1
        rows.append(
            {
                "run": int(row.get("run", 0)),
                "fallback_level": fallback,
                "profit_factor": float(result.get("profit_factor", 0.0) or 0.0),
                "total_pnl_pct": float(result.get("total_pnl_pct", 0.0) or 0.0),
                "win_rate": float(result.get("win_rate", 0.0) or 0.0),
                "total_trades": int(result.get("total_trades", 0) or 0),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"runs": 0, "fallback_counts": fallback_counts}

    def percentiles(col: str) -> dict[str, float]:
        values = frame[col].astype(float).to_numpy()
        return {
            "p50": _round(np.percentile(values, 50)),
            "p75": _round(np.percentile(values, 75)),
            "p90": _round(np.percentile(values, 90)),
            "p95": _round(np.percentile(values, 95)),
            "mean": _round(np.mean(values)),
        }

    return {
        "runs": int(len(frame)),
        "fallback_counts": fallback_counts,
        "profit_factor": percentiles("profit_factor"),
        "total_pnl_pct": percentiles("total_pnl_pct"),
        "win_rate": percentiles("win_rate"),
        "avg_total_trades": _round(frame["total_trades"].mean(), 2),
        "top_runs": frame.sort_values(["profit_factor", "total_pnl_pct"], ascending=False).head(5).to_dict(orient="records"),
    }


def _shifted_summary(df: pd.DataFrame, controls: dict[str, pd.Series], *, profile_name: str = TARGET_PROFILE) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for name, series in controls.items():
        rows[name] = {
            "signal_count": int(len(series)),
            **_summarize_result(run_signal_set(df, series, profile_name=profile_name)),
        }
    values = [float(row.get("profit_factor", 0.0) or 0.0) for row in rows.values() if row.get("status") == "OK"]
    return {
        "controls": rows,
        "profit_factor_p90": _round(np.percentile(values, 90)) if values else 0.0,
        "profit_factor_max": _round(max(values)) if values else 0.0,
    }


def _session_split(df: pd.DataFrame, frame: pd.DataFrame, signals: pd.Series, *, profile_name: str = TARGET_PROFILE) -> dict[str, Any]:
    f = _ensure_range_frame(frame)
    rows: dict[str, Any] = {}
    for session, index in f.reindex(signals.index).groupby("session_label").groups.items():
        session_signals = signals.loc[pd.Index(index)]
        rows[str(session)] = {
            "signal_count": int(len(session_signals)),
            **_summarize_result(run_signal_set(df, session_signals, profile_name=profile_name)),
        }
    return rows


def classify_falsification(
    base: dict[str, Any],
    stress: dict[str, Any],
    shifted: dict[str, Any],
    session_random: dict[str, Any],
    global_random: dict[str, Any],
) -> str:
    sample = int(base.get("total_trades", 0) or 0)
    base_pf = float(base.get("profit_factor", 0.0) or 0.0)
    base_pnl = float(base.get("total_pnl_pct", 0.0) or 0.0)
    stress_pf = float(stress.get("profit_factor", 0.0) or 0.0)
    shifted_p90 = float(shifted.get("profit_factor_p90", 0.0) or 0.0)
    session_p90 = float(session_random.get("profit_factor", {}).get("p90", 0.0) or 0.0)
    global_p90 = float(global_random.get("profit_factor", {}).get("p90", 0.0) or 0.0)
    session_p75 = float(session_random.get("profit_factor", {}).get("p75", 0.0) or 0.0)
    global_p75 = float(global_random.get("profit_factor", {}).get("p75", 0.0) or 0.0)

    if base_pnl < 0 or base_pf <= 1.0:
        return "KILL_MICRO_EDGE"
    if sample >= 30 and base_pf > max(shifted_p90, session_p90, global_p90) and stress_pf >= 1.0:
        return "MICRO_EDGE_SURVIVES_INITIAL_FALSIFICATION"
    if sample < 30 and base_pf > max(session_p75, global_p75) and base_pnl > 0:
        return "INSUFFICIENT_SAMPLE_BUT_INTERESTING"
    if base_pf <= max(session_p75, global_p75, shifted_p90):
        return "RANDOM_LIKE"
    return "INSUFFICIENT_SAMPLE_BUT_INTERESTING" if sample < 30 else "RANDOM_LIKE"


def evaluate_falsification(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    recent_days: int = 120,
    null_runs: int = 300,
    profile_name: str = TARGET_PROFILE,
) -> dict[str, Any]:
    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    frame = build_range_frame(features)
    frame = add_session_label(frame)
    start = _recent_start(frame.index, recent_days)
    recent_raw = raw.loc[raw.index >= start].copy() if start is not None else raw.copy()
    bt_df = precompute_indicators(recent_raw)
    recent_frame = frame.loc[frame.index >= start].copy() if start is not None else frame.copy()

    variants: dict[str, Any] = {}
    for name, params in TARGET_VARIANTS.items():
        signals = build_absorption_short_signals(frame, recent_days=recent_days, **params)
        base = _summarize_result(run_signal_set(bt_df, signals, profile_name=profile_name))
        stress = _summarize_result(run_signal_set(bt_df, signals, profile_name=profile_name, stress=True))
        shifted = _shifted_summary(bt_df, build_shifted_controls(frame, signals), profile_name=profile_name)
        session_controls = build_random_controls(recent_frame, signals, runs=null_runs, seed=42, recent_days=None, match_session=True)
        global_controls = build_random_controls(recent_frame, signals, runs=null_runs, seed=4242, recent_days=None, match_session=False)
        session_null = _null_distribution(bt_df, session_controls, profile_name=profile_name)
        global_null = _null_distribution(bt_df, global_controls, profile_name=profile_name)
        variants[name] = {
            "params": params,
            "signal_count": int(len(signals)),
            "base": base,
            "stress": stress,
            "shifted_controls": shifted,
            "random_session_matched": session_null,
            "random_global_recent": global_null,
            "session_split": _session_split(bt_df, frame, signals, profile_name=profile_name),
            "classification": classify_falsification(base, stress, shifted, session_null, global_null),
        }
    return {
        "schema_version": "range_absorption_falsification_v1",
        "report": "SOL_RANGE_ABSORPTION_FALSIFICATION_LAB_V1",
        "generated_at_utc": utc_run_id("range_absorption_falsification", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "profile": profile_name,
        "recent_days": int(recent_days),
        "date_range": {
            "start": pd.Timestamp(recent_raw.index.min()) if len(recent_raw) else None,
            "end": pd.Timestamp(recent_raw.index.max()) if len(recent_raw) else None,
            "bars": int(len(recent_raw)),
        },
        "variants": variants,
        "recommendation": _recommend(variants),
    }


def _recommend(variants: dict[str, Any]) -> str:
    classes = {name: row.get("classification") for name, row in variants.items()}
    if "MICRO_EDGE_SURVIVES_INITIAL_FALSIFICATION" in classes.values():
        return "RESEARCH_MORE_WITH_LARGER_SAMPLE_NO_LIVE"
    if "INSUFFICIENT_SAMPLE_BUT_INTERESTING" in classes.values():
        return "DO_NOT_TRADE_COLLECT_MORE_EVENTS_AND_TEST_FAILED_UPSIDE_BREAKOUT_SHORT"
    if "RANDOM_LIKE" in classes.values():
        return "DO_NOT_TRADE_RANDOM_LIKE_UNTIL_NEW_CONTEXT_FILTER"
    return "KILL_RANGE_ABSORPTION_MICRO_EDGE"


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    recent_days: int = 120,
    null_runs: int = 300,
) -> dict[str, Any]:
    return evaluate_falsification(symbol, data_dir, recent_days=recent_days, null_runs=null_runs)


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for name, row in report.get("variants", {}).items():
        rows.append(
            {
                "variant": name,
                "classification": row.get("classification"),
                "signals": row.get("signal_count"),
                "trades": row.get("base", {}).get("total_trades"),
                "pf": row.get("base", {}).get("profit_factor"),
                "pnl_pct": row.get("base", {}).get("total_pnl_pct"),
                "stress_pf": row.get("stress", {}).get("profit_factor"),
                "random_session_pf_p90": row.get("random_session_matched", {}).get("profit_factor", {}).get("p90"),
                "random_global_pf_p90": row.get("random_global_recent", {}).get("profit_factor", {}).get("p90"),
            }
        )
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "recent_days": report.get("recent_days"),
        "recommendation": report.get("recommendation"),
        "variants": rows,
    }


def print_summary(report: dict[str, Any]) -> None:
    summary = summarize_report(report)
    print(f"{report['report']} | {report['symbol']} | recommendation={summary['recommendation']}")
    for row in summary["variants"]:
        print(
            f"  {row['variant']}: {row['classification']} signals={row['signals']} trades={row['trades']} "
            f"PF={row['pf']} PnL%={row['pnl_pct']} stressPF={row['stress_pf']} "
            f"randSessionP90={row['random_session_pf_p90']} randGlobalP90={row['random_global_pf_p90']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Falsify recent range-absorption SHORT-only micro-edge")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--recent-days", type=int, default=120)
    parser.add_argument("--null-runs", type=int, default=300)
    parser.add_argument("--save", default="analysis/reports/range_absorption_falsification_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, recent_days=args.recent_days, null_runs=args.null_runs)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("range_absorption_falsification", args.symbol, "15m"),
            run_type="range_absorption_falsification",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/range_absorption_falsification_lab.py",
            params={"recent_days": args.recent_days, "null_runs": args.null_runs, "research_only": True},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
