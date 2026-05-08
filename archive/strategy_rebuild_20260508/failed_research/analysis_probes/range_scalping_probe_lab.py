# -*- coding: utf-8 -*-
"""Range / mean-reversion scalping probe lab for SOL 15m.

Research-only probe: no live config, promotion, optimizer, or strategy candidate
generation. Signals are dynamic-band sweep/reclaim events evaluated with the
existing backtest contract.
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
from analysis.probes.decision_stack_validation_lab import chronological_windows  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


RANGE_VARIANTS = (
    "range_reclaim_core",
    "range_vwap_snap",
    "range_absorption_confirmed",
    "range_conservative",
)

RANGE_PROFILES: dict[str, dict[str, float | int]] = {
    "snap_8": {
        "hard_stop_loss_atr": 1.2,
        "tp_atr_mult": 1.5,
        "max_bars": 8,
        "trailing_activation_atr": 999.0,
    },
    "snap_16": {
        "hard_stop_loss_atr": 1.4,
        "tp_atr_mult": 1.8,
        "max_bars": 16,
        "trailing_activation_atr": 999.0,
    },
    "vwap_snap_proxy": {
        "hard_stop_loss_atr": 1.2,
        "tp_atr_mult": 1.2,
        "max_bars": 12,
        "trailing_activation_atr": 999.0,
    },
}

AUTOPSY_NUMERIC = [
    "band_position_50",
    "band_position_96",
    "vwap_z_96",
    "close_location_pct",
    "rvol_20",
    "atr_pct_rank_200",
    "range_expansion_ratio",
    "buy_absorption_score",
    "sell_absorption_score",
]
AUTOPSY_CATEGORICAL = ["side", "range_regime_v1", "rvol_bucket", "atr_regime_bucket", "reason"]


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
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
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


def _safe_div(numerator: Any, denominator: Any) -> Any:
    den = pd.Series(denominator).replace(0, np.nan) if not np.isscalar(denominator) else denominator
    return numerator / den


def _as_indexed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(deep=True)
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.set_index("timestamp")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out.loc[~out.index.isna()].sort_index()
    out.index.name = "timestamp"
    return out


def _previous_day_levels(out: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    daily = out[["high", "low"]].resample("1D").agg({"high": "max", "low": "min"}).shift(1)
    day_index = out.index.normalize()
    prev_high = pd.Series(day_index.map(daily["high"]), index=out.index, dtype=float)
    prev_low = pd.Series(day_index.map(daily["low"]), index=out.index, dtype=float)
    return prev_high, prev_low


def build_range_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Add runtime-only dynamic range scalping context columns."""

    out = _as_indexed(features)
    prev_high, prev_low = _previous_day_levels(out)
    out["prev_day_high"] = prev_high
    out["prev_day_low"] = prev_low

    out["rolling_high_96"] = out["high"].rolling(96, min_periods=20).max()
    out["rolling_low_96"] = out["low"].rolling(96, min_periods=20).min()
    out["_prior_high_50"] = out["high"].shift(1).rolling(50, min_periods=10).max()
    out["_prior_low_50"] = out["low"].shift(1).rolling(50, min_periods=10).min()
    out["_prior_high_96"] = out["high"].shift(1).rolling(96, min_periods=20).max()
    out["_prior_low_96"] = out["low"].shift(1).rolling(96, min_periods=20).min()

    out["range_mid_50"] = (out["rolling_high_50"] + out["rolling_low_50"]) / 2.0
    out["range_mid_96"] = (out["rolling_high_96"] + out["rolling_low_96"]) / 2.0
    range_50 = (out["rolling_high_50"] - out["rolling_low_50"]).replace(0, np.nan)
    range_96 = (out["rolling_high_96"] - out["rolling_low_96"]).replace(0, np.nan)
    out["band_position_50"] = ((out["close"] - out["rolling_low_50"]) / range_50).clip(0.0, 1.0)
    out["band_position_96"] = ((out["close"] - out["rolling_low_96"]) / range_96).clip(0.0, 1.0)

    atr = out["atr_14"].replace(0, np.nan)
    out["dist_to_range_high_atr_50"] = (out["rolling_high_50"] - out["close"]) / atr
    out["dist_to_range_low_atr_50"] = (out["close"] - out["rolling_low_50"]) / atr

    pseudo_range = (
        out["ema_50_slope_12_pct"].abs().le(0.08)
        & out["atr_pct_rank_200"].le(0.65)
        & out["range_expansion_ratio"].le(1.35)
    )
    out["range_regime_v1"] = (out["trend_regime_bucket"].eq("range") | pseudo_range).fillna(False)
    out["range_breakout_veto"] = (
        out["rvol_bucket"].eq("surge")
        | out["range_expansion_ratio"].gt(1.60)
        | out["atr_regime_bucket"].eq("extreme")
        | out["atr_pct_rank_200"].gt(0.80)
    ).fillna(False)

    lower_50 = out["low"].lt(out["_prior_low_50"]) & out["close"].gt(out["_prior_low_50"])
    lower_96 = out["low"].lt(out["_prior_low_96"]) & out["close"].gt(out["_prior_low_96"])
    lower_day = out["low"].lt(out["prev_day_low"]) & out["close"].gt(out["prev_day_low"])
    upper_50 = out["high"].gt(out["_prior_high_50"]) & out["close"].lt(out["_prior_high_50"])
    upper_96 = out["high"].gt(out["_prior_high_96"]) & out["close"].lt(out["_prior_high_96"])
    upper_day = out["high"].gt(out["prev_day_high"]) & out["close"].lt(out["prev_day_high"])
    out["lower_band_reclaim"] = (lower_50 | lower_96 | lower_day).fillna(False)
    out["upper_band_reject"] = (upper_50 | upper_96 | upper_day).fillna(False)

    out[["band_position_50", "band_position_96", "dist_to_range_high_atr_50", "dist_to_range_low_atr_50"]] = out[
        ["band_position_50", "band_position_96", "dist_to_range_high_atr_50", "dist_to_range_low_atr_50"]
    ].replace([np.inf, -np.inf], np.nan)
    return out


def _signals_from_masks(index: pd.Index, long_mask: pd.Series, short_mask: pd.Series) -> pd.Series:
    rows = []
    for ts in index[long_mask.fillna(False)]:
        rows.append((pd.Timestamp(ts), "LONG"))
    for ts in index[short_mask.fillna(False)]:
        rows.append((pd.Timestamp(ts), "SHORT"))
    if not rows:
        return pd.Series(dtype=object)
    frame = pd.DataFrame(rows, columns=["timestamp", "side"])
    conflicts = frame.groupby("timestamp")["side"].nunique()
    frame = frame.loc[~frame["timestamp"].isin(set(conflicts.loc[conflicts > 1].index))]
    return frame.drop_duplicates("timestamp").set_index("timestamp")["side"].sort_index()


def generate_range_signals(frame: pd.DataFrame, variant: str) -> pd.Series:
    """Generate closed-candle range scalping signals for one frozen variant."""

    if variant not in RANGE_VARIANTS:
        raise ValueError(f"unknown range variant: {variant}")

    f = _as_indexed(frame)
    range_ok = f["range_regime_v1"] & ~f["range_breakout_veto"]
    lower_core = (
        range_ok
        & f["lower_band_reclaim"]
        & f["band_position_50"].le(0.25)
        & f["close_location_pct"].ge(0.55)
    )
    upper_core = (
        range_ok
        & f["upper_band_reject"]
        & f["band_position_50"].ge(0.75)
        & f["close_location_pct"].le(0.45)
    )

    if variant == "range_reclaim_core":
        long_mask = lower_core
        short_mask = upper_core
    elif variant == "range_vwap_snap":
        long_mask = lower_core & f["vwap_z_96"].le(-1.0)
        short_mask = upper_core & f["vwap_z_96"].ge(1.0)
    elif variant == "range_absorption_confirmed":
        long_mask = lower_core & f["sell_absorption_score"].ge(0.25)
        short_mask = upper_core & f["buy_absorption_score"].ge(0.25)
    else:
        conservative_ok = f["atr_regime_bucket"].isin(["low", "normal"])
        long_mask = lower_core & conservative_ok & f["sell_absorption_score"].ge(0.25)
        short_mask = upper_core & conservative_ok & f["buy_absorption_score"].ge(0.25)

    return _signals_from_masks(f.index, long_mask, short_mask)


def _slice_signals(signals: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    return signals.loc[(signals.index >= start) & (signals.index <= end)]


def _side_summary(trades: pd.DataFrame) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    if trades.empty or "side" not in trades.columns:
        return rows
    for side, group in trades.groupby("side", sort=True):
        wins = group.loc[group["pnl"] > 0]
        losses = group.loc[group["pnl"] < 0]
        gross_loss = abs(losses["pnl"].sum())
        pf = float(wins["pnl"].sum() / gross_loss) if gross_loss > 0 else (999.0 if wins["pnl"].sum() > 0 else 0.0)
        rows[str(side)] = {
            "trades": int(len(group)),
            "win_rate": _round((group["pnl"] > 0).mean() * 100.0, 2),
            "pnl": _round(group["pnl"].sum(), 2),
            "profit_factor": _round(pf, 4),
        }
    return rows


def _merge_trade_features(trades: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    enriched = trades.copy()
    enriched["entry_time"] = pd.to_datetime(enriched["entry_time"])
    enriched["signal_time"] = enriched["entry_time"] - pd.Timedelta(minutes=15)
    feature_cols = [col for col in AUTOPSY_NUMERIC + AUTOPSY_CATEGORICAL if col in frame.columns and col != "side" and col != "reason"]
    return enriched.merge(frame[feature_cols].reset_index().rename(columns={"timestamp": "signal_time"}), on="signal_time", how="left")


def _trade_autopsy(trades: pd.DataFrame, frame: pd.DataFrame) -> dict[str, Any]:
    enriched = _merge_trade_features(trades, frame)
    if enriched.empty:
        return {"trades": 0}
    winners = enriched.loc[enriched["pnl"] > 0]
    losers = enriched.loc[enriched["pnl"] < 0]
    numeric = {}
    for col in AUTOPSY_NUMERIC:
        if col not in enriched.columns:
            continue
        numeric[col] = {
            "winner_mean": _round(winners[col].mean() if not winners.empty else np.nan),
            "loser_mean": _round(losers[col].mean() if not losers.empty else np.nan),
            "diff": _round((winners[col].mean() if not winners.empty else 0.0) - (losers[col].mean() if not losers.empty else 0.0)),
        }
    categorical = {}
    for col in [c for c in AUTOPSY_CATEGORICAL if c in enriched.columns]:
        categorical[col] = {str(k): int(v) for k, v in enriched[col].value_counts(dropna=False).to_dict().items()}
    return {"trades": int(len(enriched)), "numeric": numeric, "categorical": categorical}


def _run_profile(df: pd.DataFrame, signals: pd.Series, profile: dict[str, Any], *, stress: bool = False) -> dict[str, Any]:
    return run_signal_backtest(precompute_indicators(df), signals, profile, stress=stress, risk_per_trade=0.005)


def _holdout(df: pd.DataFrame, signals: pd.Series, profile: dict[str, Any], holdout_ratio: float) -> dict[str, Any]:
    split_i = int(len(df) * (1.0 - holdout_ratio))
    split_i = min(max(split_i, 1), len(df) - 1)
    train = df.iloc[:split_i]
    hold = df.iloc[split_i:]
    train_signals = _slice_signals(signals, pd.Timestamp(train.index[0]), pd.Timestamp(train.index[-1]))
    hold_signals = _slice_signals(signals, pd.Timestamp(hold.index[0]), pd.Timestamp(hold.index[-1]))
    train_summary = _summarize_result(_run_profile(train, train_signals, profile))
    hold_summary = _summarize_result(_run_profile(hold, hold_signals, profile))
    return {"split_timestamp": pd.Timestamp(hold.index[0]), "train_like": train_summary, "holdout": hold_summary}


def _windows(df: pd.DataFrame, signals: pd.Series, profile: dict[str, Any], windows: int) -> list[dict[str, Any]]:
    rows = []
    for number, (start, end) in enumerate(chronological_windows(df.index, windows), start=1):
        window_df = df.loc[(df.index >= start) & (df.index <= end)]
        window_signals = _slice_signals(signals, start, end)
        rows.append(
            {
                "window": number,
                "start": start,
                "end": end,
                "signals": int(len(window_signals)),
                **_summarize_result(_run_profile(window_df, window_signals, profile)),
            }
        )
    return rows


def _classify(full: dict[str, Any], stress: dict[str, Any], holdout: dict[str, Any], windows: list[dict[str, Any]]) -> str:
    trades = int(full.get("total_trades", 0) or 0)
    if trades < 50:
        return "INSUFFICIENT_SAMPLE"
    pf = float(full.get("profit_factor", 0.0) or 0.0)
    pnl = float(full.get("total_pnl_pct", 0.0) or 0.0)
    stress_pf = float(stress.get("profit_factor", 0.0) or 0.0)
    holdout_pf = float(holdout.get("holdout", {}).get("profit_factor", 0.0) or 0.0)
    positive_windows = sum(1 for row in windows if float(row.get("total_pnl_pct", 0.0) or 0.0) > 0)
    if pf >= 1.15 and pnl > 0 and stress_pf >= 1.0 and holdout_pf >= 1.0 and positive_windows >= 3:
        return "RANGE_EDGE_CANDIDATE"
    if holdout_pf >= 1.05 and float(holdout.get("holdout", {}).get("total_pnl_pct", 0.0) or 0.0) > 0:
        return "RANGE_ONLY_IN_HOLDOUT"
    if pf >= 1.0 and pnl > 0:
        return "RANGE_WEAK_EDGE"
    return "NO_RANGE_EDGE"


def evaluate_range_variants(
    df: pd.DataFrame,
    features: pd.DataFrame,
    variants: tuple[str, ...] = RANGE_VARIANTS,
    profiles: dict[str, dict[str, Any]] = RANGE_PROFILES,
    windows: int = 6,
    holdout_ratio: float = 0.30,
) -> dict[str, Any]:
    frame = build_range_frame(features)
    results = {}
    for variant in variants:
        signals = generate_range_signals(frame, variant)
        profile_rows = {}
        best_profile = None
        best_summary = None
        best_result = None
        for profile_name, profile in profiles.items():
            result = _run_profile(df, signals, profile)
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
                best_profile = profile_name
                best_summary = summary
                best_result = result

        stress_summary = {"status": "NO_TRADES"}
        holdout_summary = {}
        window_rows: list[dict[str, Any]] = []
        side_summary = {}
        autopsy = {"trades": 0}
        if best_profile is not None and best_result is not None:
            profile = profiles[best_profile]
            stress_summary = _summarize_result(_run_profile(df, signals, profile, stress=True))
            holdout_summary = _holdout(df, signals, profile, holdout_ratio)
            window_rows = _windows(df, signals, profile, windows)
            trades = best_result.get("trades", pd.DataFrame())
            side_summary = _side_summary(trades)
            autopsy = _trade_autopsy(trades, frame)

        results[variant] = {
            "signal_count": int(len(signals)),
            "long_count": int((signals == "LONG").sum()) if not signals.empty else 0,
            "short_count": int((signals == "SHORT").sum()) if not signals.empty else 0,
            "best_profile": best_profile,
            "best_result": best_summary or {"status": "NO_TRADES"},
            "stress_result_for_best": stress_summary,
            "holdout_split": holdout_summary,
            "walk_forward_windows": window_rows,
            "side_summary": side_summary,
            "trade_autopsy": autopsy,
            "classification": _classify(best_summary or {}, stress_summary, holdout_summary, window_rows),
            "profiles": profile_rows,
        }
    return results


def _ranked(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for variant, result in results.items():
        best = result.get("best_result", {})
        hold = result.get("holdout_split", {}).get("holdout", {})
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
                "holdout_profit_factor": hold.get("profit_factor"),
                "holdout_total_pnl_pct": hold.get("total_pnl_pct"),
                "stress_profit_factor": stress.get("profit_factor"),
            }
        )
    return sorted(rows, key=lambda row: (float(row.get("holdout_profit_factor") or 0.0), float(row.get("profit_factor") or 0.0)), reverse=True)


def build_report(symbol: str = "SOL", data_dir: str | Path = "data/historical", windows: int = 6) -> dict[str, Any]:
    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    results = evaluate_range_variants(raw, features, windows=windows)
    return {
        "schema_version": "range_scalping_probe_lab_v1",
        "report": "SOL_RANGE_SCALPING_PROBE_LAB_V1",
        "generated_at_utc": utc_run_id("range_scalping_probe", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "variants": list(RANGE_VARIANTS),
        "profiles": RANGE_PROFILES,
        "variant_results": results,
        "ranked_variants": _ranked(results),
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "best_variants": report.get("ranked_variants", [])[:4],
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']}")
    for row in report.get("ranked_variants", [])[:6]:
        print(
            f"  {row['variant']}: {row['classification']} profile={row['best_profile']} "
            f"signals={row['signals']} trades={row['trades']} PF={row['profit_factor']} "
            f"PnL%={row['total_pnl_pct']} holdoutPF={row['holdout_profit_factor']}"
        )


def _best_trades_for_report(symbol: str, data_dir: str | Path, report: dict[str, Any]) -> pd.DataFrame:
    ranked = report.get("ranked_variants", [])
    if not ranked:
        return pd.DataFrame()
    best = ranked[0]
    variant = best["variant"]
    profile_name = best["best_profile"]
    if not profile_name:
        return pd.DataFrame()
    raw = load_historical_ohlcv(symbol, Path(data_dir), "15m", index=True)
    features = build_feature_frame(raw)
    frame = build_range_frame(features)
    signals = generate_range_signals(frame, variant)
    result = _run_profile(raw, signals, RANGE_PROFILES[profile_name])
    trades = result.get("trades", pd.DataFrame()) if isinstance(result, dict) else pd.DataFrame()
    if trades.empty:
        return trades
    trades = _merge_trade_features(trades, frame)
    trades["range_variant"] = variant
    trades["range_profile"] = profile_name
    return trades


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL range scalping research probe")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--save", default="analysis/reports/range_scalping_probe_report.json")
    parser.add_argument("--save-trades", default=None)
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, windows=args.windows)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_trades:
        trades = _best_trades_for_report(args.symbol, args.data_dir, report)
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
            run_id=utc_run_id("range_scalping_probe", args.symbol, "15m"),
            run_type="range_scalping_probe",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/range_scalping_probe_lab.py",
            params={"windows": args.windows, "research_only": True},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
