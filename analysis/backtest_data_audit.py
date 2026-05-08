# -*- coding: utf-8 -*-
"""Backtest and historical data trust audit.

This is intentionally independent from the legacy strategy pipeline. Its job is
to answer a narrower question: can we trust the data/backtest harness enough to
research simple market hypotheses?
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.historical_loader import (  # noqa: E402
    load_historical_ohlcv,
    read_historical_table,
    resolve_historical_path,
)
from analysis.evidence_ledger import summarize_audit_report, utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_readiness_report  # noqa: E402


EXPECTED_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "taker_buy_volume",
]
CANONICAL_COLUMNS = [
    "quote_volume",
    "num_trades",
    "taker_sell_volume",
    "taker_buy_quote_volume",
    "taker_sell_quote_volume",
    "taker_buy_ratio",
    "delta_volume",
    "delta_ratio",
]
EXPECTED_FREQ = pd.Timedelta(minutes=15)
RAW_HISTORICAL_RE = re.compile(r"^[A-Z0-9]+USDT_\d+[mh]$")


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _status_from_counts(errors: int, warnings: int) -> str:
    if errors:
        return "FAIL"
    if warnings:
        return "WARN"
    return "PASS"


def _check(status: bool, name: str, ok: str, fail: str) -> Check:
    return Check(name=name, status="PASS" if status else "FAIL", detail=ok if status else fail)


def _warn(name: str, detail: str) -> Check:
    return Check(name=name, status="WARN", detail=detail)


def audit_dataset(path: Path) -> dict[str, Any]:
    checks: list[Check] = []
    if not path.exists():
        return {
            "file": str(path),
            "symbol": path.stem,
            "status": "FAIL",
            "checks": [asdict(Check("file_exists", "FAIL", "historical file is missing"))],
        }

    try:
        df = read_historical_table(path)
    except Exception as exc:
        return {
            "file": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
            "format": path.suffix.lower().lstrip("."),
            "symbol": path.stem,
            "status": "FAIL",
            "checks": [asdict(Check("dataset_read", "FAIL", str(exc)))],
        }
    symbol = path.stem
    checks.append(
        _check(
            all(c in df.columns for c in EXPECTED_COLUMNS),
            "required_columns",
            "all expected OHLCV columns are present",
            f"missing columns: {[c for c in EXPECTED_COLUMNS if c not in df.columns]}",
        )
    )
    missing_canonical = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    null_canonical = [
        c for c in CANONICAL_COLUMNS if c in df.columns and int(df[c].isna().sum()) > 0
    ]
    checks.append(
        Check(
            name="canonical_context_columns",
            status="PASS" if not missing_canonical and not null_canonical else "WARN",
            detail="canonical taker/context columns are present and non-null"
            if not missing_canonical and not null_canonical
            else f"missing={missing_canonical}, null_or_legacy={null_canonical}",
        )
    )

    if "timestamp" not in df.columns or df.empty:
        checks.append(Check("timestamp_parse", "FAIL", "timestamp column missing or CSV empty"))
        return {
            "file": str(path),
            "symbol": symbol,
            "status": "FAIL",
            "rows": int(len(df)),
            "checks": [asdict(c) for c in checks],
        }

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    checks.append(
        _check(
            not ts.isna().any(),
            "timestamp_parse",
            "all timestamps parse cleanly",
            f"unparseable timestamps: {int(ts.isna().sum())}",
        )
    )
    df = df.assign(timestamp=ts).sort_values("timestamp")

    duplicate_count = int(df["timestamp"].duplicated().sum())
    checks.append(
        _check(
            duplicate_count == 0,
            "duplicate_timestamps",
            "no duplicate timestamps",
            f"duplicate timestamps: {duplicate_count}",
        )
    )

    diffs = df["timestamp"].diff().dropna()
    gap_mask = diffs != EXPECTED_FREQ
    gap_count = int(gap_mask.sum())
    missing_bars = int(((diffs[gap_mask] / EXPECTED_FREQ) - 1).clip(lower=0).sum()) if gap_count else 0
    checks.append(
        Check(
            name="timestamp_continuity",
            status="PASS" if gap_count == 0 else "WARN",
            detail="15m timestamps are continuous"
            if gap_count == 0
            else f"non-15m intervals: {gap_count}, estimated missing bars: {missing_bars}",
        )
    )

    numeric_cols = [c for c in ["open", "high", "low", "close", "volume", "taker_buy_volume"] if c in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    numeric_nulls = int(df[numeric_cols].isna().sum().sum()) if numeric_cols else 0
    checks.append(
        _check(
            numeric_nulls == 0,
            "numeric_values",
            "all OHLCV values are numeric and non-null",
            f"numeric null/coerce failures: {numeric_nulls}",
        )
    )

    if all(c in df.columns for c in ["open", "high", "low", "close"]):
        high = df["high"]
        low = df["low"]
        ohlc_bad = int(
            (
                (high < df[["open", "close"]].max(axis=1))
                | (low > df[["open", "close"]].min(axis=1))
                | (high < low)
            ).sum()
        )
        nonpositive_prices = int((df[["open", "high", "low", "close"]] <= 0).sum().sum())
        checks.append(
            _check(
                ohlc_bad == 0,
                "ohlc_invariants",
                "OHLC high/low invariants hold",
                f"OHLC invariant violations: {ohlc_bad}",
            )
        )
        checks.append(
            _check(
                nonpositive_prices == 0,
                "positive_prices",
                "all prices are positive",
                f"non-positive price cells: {nonpositive_prices}",
            )
        )

    if "volume" in df.columns:
        negative_volume = int((df["volume"] < 0).sum())
        zero_volume = int((df["volume"] == 0).sum())
        checks.append(
            _check(
                negative_volume == 0,
                "volume_nonnegative",
                f"volume is non-negative; zero-volume bars: {zero_volume}",
                f"negative volume bars: {negative_volume}",
            )
        )

    if all(c in df.columns for c in ["volume", "taker_buy_volume"]):
        taker_missing = int(df["taker_buy_volume"].isna().sum())
        taker_out_of_range = int(((df["taker_buy_volume"] < 0) | (df["taker_buy_volume"] > df["volume"])).sum())
        checks.append(
            _check(
                taker_missing == 0 and taker_out_of_range == 0,
                "taker_buy_volume_quality",
                "taker_buy_volume is present and within [0, volume]",
                f"missing={taker_missing}, out_of_range={taker_out_of_range}",
            )
        )

    if all(c in df.columns for c in ["taker_buy_ratio", "delta_ratio"]):
        ratio_missing = int(df[["taker_buy_ratio", "delta_ratio"]].isna().sum().sum())
        bad_taker_ratio = int(((df["taker_buy_ratio"] < 0) | (df["taker_buy_ratio"] > 1)).sum())
        bad_delta_ratio = int(((df["delta_ratio"] < -1) | (df["delta_ratio"] > 1)).sum())
        checks.append(
            _check(
                ratio_missing == 0 and bad_taker_ratio == 0 and bad_delta_ratio == 0,
                "taker_delta_ratio_quality",
                "taker_buy_ratio and delta_ratio are present and bounded",
                f"missing={ratio_missing}, bad_taker_ratio={bad_taker_ratio}, bad_delta_ratio={bad_delta_ratio}",
            )
        )

    if len(df) >= 240 and all(c in df.columns for c in ["open", "high", "low", "close", "volume"]):
        try:
            feature_report = build_feature_readiness_report(df, warmup_bars=240)
            checks.append(
                Check(
                    name="feature_readiness",
                    status=feature_report["status"],
                    detail="feature layer readiness checks passed"
                    if feature_report["status"] == "PASS"
                    else (
                        f"missing_features={feature_report['missing_features']}, "
                        f"missing_buckets={feature_report['missing_buckets']}, "
                        f"fully_null_after_warmup={feature_report['fully_null_after_warmup']}, "
                        f"infinite_values={feature_report['infinite_values']}, "
                        f"unexpected_bucket_values={feature_report['unexpected_bucket_values']}"
                    ),
                )
            )
        except Exception as exc:
            checks.append(Check("feature_readiness", "FAIL", f"feature layer readiness failed: {exc}"))
    else:
        checks.append(_warn("feature_readiness", "not enough rows or columns for feature readiness check"))

    errors = sum(1 for c in checks if c.status == "FAIL")
    warnings = sum(1 for c in checks if c.status == "WARN")
    return {
        "file": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "format": path.suffix.lower().lstrip("."),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 4),
        "symbol": symbol,
        "status": _status_from_counts(errors, warnings),
        "rows": int(len(df)),
        "start": str(df["timestamp"].iloc[0]),
        "end": str(df["timestamp"].iloc[-1]),
        "estimated_missing_bars": missing_bars,
        "checks": [asdict(c) for c in checks],
    }


def audit_csv(path: Path) -> dict[str, Any]:
    """Backward-compatible wrapper for tests and older callers."""
    return audit_dataset(path)


def _base_probe_df(n: int = 70) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    return pd.DataFrame(
        {
            "open": np.full(n, 100.0),
            "high": np.full(n, 101.0),
            "low": np.full(n, 99.0),
            "close": np.full(n, 100.2),
            "volume": np.full(n, 1000.0),
            "atr": np.full(n, 1.0),
        },
        index=idx,
    )


def audit_backtest_engine() -> dict[str, Any]:
    from analysis.optimized_backtest import OptimizedBacktest

    checks: list[Check] = []
    contract_path = ROOT / "analysis" / "backtest_contract.md"
    contract_text = contract_path.read_text(encoding="utf-8") if contract_path.exists() else ""
    required_contract_terms = [
        "Signal Timing",
        "Exit Ordering",
        "Cost Model",
        "Accounting",
        "Research Gates",
    ]
    missing_contract_terms = [term for term in required_contract_terms if term not in contract_text]
    checks.append(
        _check(
            contract_path.exists() and not missing_contract_terms,
            "backtest_contract_documented",
            "backtest execution assumptions are documented",
            f"missing contract or sections: path={contract_path}, missing={missing_contract_terms}",
        )
    )

    no_signal_bt = OptimizedBacktest(slippage_model="fixed", max_bars=5)
    no_signal_bt.run(_base_probe_df())
    checks.append(
        _check(
            len(no_signal_bt.trades) == 0,
            "no_signal_no_trade",
            "backtest opens no positions without external signals",
            f"unexpected trades without signals: {len(no_signal_bt.trades)}",
        )
    )

    df = _base_probe_df()
    signal_ts = df.index[59]
    bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        sl_atr_mult=20.0,
        tp_atr_mult=20.0,
        max_bars=3,
        stale_timeout_bars=0,
        partial_close_pct=999.0,
        retrace_trigger=999.0,
    )
    bt._external_signals = {signal_ts: "LONG"}
    bt.run(df)
    first_trade = bt.trades[0] if bt.trades else {}
    checks.append(
        _check(
            bool(first_trade) and pd.Timestamp(first_trade["entry_time"]) == df.index[60],
            "closed_candle_next_open_entry",
            "signal on closed candle enters at the next candle open",
            f"expected entry {df.index[60]}, got {first_trade.get('entry_time')}",
        )
    )

    same_bar_df = _base_probe_df()
    same_bar_df.loc[same_bar_df.index[60], "low"] = 50.0
    same_bar_bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        sl_atr_mult=1.0,
        tp_atr_mult=20.0,
        max_bars=3,
        stale_timeout_bars=0,
        partial_close_pct=999.0,
        retrace_trigger=999.0,
    )
    same_bar_bt._external_signals = {same_bar_df.index[59]: "LONG"}
    same_bar_bt.run(same_bar_df)
    same_bar_trade = same_bar_bt.trades[0] if same_bar_bt.trades else {}
    checks.append(
        _check(
            bool(same_bar_trade)
            and pd.Timestamp(same_bar_trade["exit_time"]) != pd.Timestamp(same_bar_trade["entry_time"]),
            "no_same_bar_exit_after_entry",
            "entry candle does not immediately stop/target on the same bar",
            f"same-bar exit detected: {same_bar_trade}",
        )
    )

    dual_hit_bt = OptimizedBacktest(dual_hit_policy="conservative", slippage_model="fixed")
    dual_hit_bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 99.0,
        "tp": 101.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }
    dual_hit_bt._check_exit(
        {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0},
        pd.Timestamp("2026-01-01 00:15:00"),
    )
    checks.append(
        _check(
            len(dual_hit_bt.trades) == 1 and dual_hit_bt.trades[0].get("reason") == "SL",
            "dual_hit_conservative",
            "same-candle SL/TP ambiguity resolves to SL under conservative policy",
            f"unexpected dual-hit result: {dual_hit_bt.trades}",
        )
    )

    reusable_bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        fee_rate=0.0,
        taker_fee_rate=0.0,
        sl_atr_mult=20.0,
        tp_atr_mult=20.0,
        max_bars=3,
        stale_timeout_bars=0,
        partial_close_pct=999.0,
        retrace_trigger=999.0,
    )
    reusable_bt._external_signals = {df.index[59]: "LONG"}
    reusable_bt.run(df)
    first_run_trades = len(reusable_bt.trades)
    reusable_bt._external_signals = None
    second_result = reusable_bt.run(df)
    checks.append(
        _check(
            first_run_trades > 0
            and second_result.get("error") == "No trades"
            and len(reusable_bt.trades) == 0
            and reusable_bt.capital == reusable_bt.initial_capital,
            "state_reset_between_runs",
            "reused backtest instances reset capital/trades/equity before each run",
            f"state leaked across runs: first_trades={first_run_trades}, second={second_result}, trades={len(reusable_bt.trades)}, capital={reusable_bt.capital}",
        )
    )

    eod_df = _base_probe_df(n=62)
    eod_df.loc[eod_df.index[61], ["open", "high", "low", "close"]] = [100.0, 100.2, 80.0, 80.0]
    eod_bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        fee_rate=0.0,
        taker_fee_rate=0.0,
        sl_atr_mult=50.0,
        tp_atr_mult=50.0,
        max_bars=96,
        stale_timeout_bars=0,
        partial_close_pct=999.0,
        retrace_trigger=999.0,
    )
    eod_bt._external_signals = {eod_df.index[59]: "LONG"}
    eod_result = eod_bt.run(eod_df)
    checks.append(
        _check(
            "error" not in eod_result
            and eod_bt.trades
            and eod_bt.trades[-1].get("reason") == "EOD"
            and float(eod_result.get("total_pnl_pct", 0.0)) < 0.0
            and float(eod_result.get("max_drawdown", 0.0)) > 0.0,
            "eod_loss_in_drawdown",
            "final EOD losses are represented in max drawdown",
            f"EOD drawdown missing or unexpected: result={eod_result}, trades={eod_bt.trades}",
        )
    )

    errors = sum(1 for c in checks if c.status == "FAIL")
    warnings = sum(1 for c in checks if c.status == "WARN")
    return {
        "status": _status_from_counts(errors, warnings),
        "checks": [asdict(c) for c in checks],
    }


def audit_cost_model() -> dict[str, Any]:
    """Compare backtest execution assumptions with live execution behavior."""

    from analysis.scoring import FIXED_PARAMS, PIPELINE_BT_DEFAULTS

    checks: list[Check] = []
    cfg = None
    try:
        from live_trading.core.config import BotConfig

        cfg = BotConfig.from_project_config(ROOT)
    except Exception as exc:
        checks.append(_warn("live_config_unavailable", f"legacy live config unavailable after strategy reset: {exc}"))

    if cfg is not None:
        checks.append(
            _check(
                int(FIXED_PARAMS["leverage"]) == int(cfg.leverage),
                "leverage_parity",
                f"backtest/live leverage both {cfg.leverage}x",
                f"backtest leverage={FIXED_PARAMS['leverage']} live leverage={cfg.leverage}",
            )
        )
        checks.append(
            _check(
                abs(float(FIXED_PARAMS["risk_per_trade"]) - float(cfg.risk_per_trade)) < 1e-12,
                "risk_per_trade_parity",
                f"backtest/live risk_per_trade both {cfg.risk_per_trade:.4f}",
                f"backtest risk={FIXED_PARAMS['risk_per_trade']} live risk={cfg.risk_per_trade}",
            )
        )

    fee_rate = float(FIXED_PARAMS["fee_rate"])
    checks.append(
        _check(
            0.0004 <= fee_rate <= 0.0006,
            "taker_fee_rate_reasonable",
            f"backtest taker fee {fee_rate:.6f} is in Binance Futures VIP0 range",
            f"unexpected backtest fee_rate={fee_rate}",
        )
    )

    slippage = float(PIPELINE_BT_DEFAULTS.get("slippage", 0.0))
    spread_bps = float(PIPELINE_BT_DEFAULTS.get("spread_bps", 0.0))
    checks.append(
        _check(
            slippage > 0 and spread_bps > 0,
            "nonzero_execution_costs",
            f"backtest includes slippage={slippage:.6f} and spread_bps={spread_bps:.2f}",
            f"backtest execution costs too low: slippage={slippage}, spread_bps={spread_bps}",
        )
    )

    tp_execution_mode = str(PIPELINE_BT_DEFAULTS.get("tp_execution_mode", "limit"))
    checks.append(
        _check(
            tp_execution_mode == "market",
            "tp_execution_parity",
            "live/backtest TP both use market/taker semantics",
            f"live TP uses TAKE_PROFIT_MARKET but backtest tp_execution_mode={tp_execution_mode}",
        )
    )

    stats_path = ROOT / "logs" / "runtime" / "slippage_stats.json"
    if stats_path.exists():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8")) or {}
            samples = int(stats.get("samples", 0) or 0)
            avg_pct = float(stats.get("avg_pct", 0.0) or 0.0)
            max_pct = float(stats.get("max_pct", 0.0) or 0.0)
            checks.append(
                Check(
                    name="live_slippage_sample_size",
                    status="PASS" if samples >= 20 else "WARN",
                    detail=f"samples={samples}, avg_pct={avg_pct:.4f}, max_pct={max_pct:.4f}; 20+ samples needed for feedback",
                )
            )
        except Exception as exc:
            checks.append(Check("live_slippage_stats_parse", "WARN", f"could not parse slippage stats: {exc}"))
    else:
        checks.append(_warn("live_slippage_stats_missing", "no runtime slippage stats found"))

    errors = sum(1 for c in checks if c.status == "FAIL")
    warnings = sum(1 for c in checks if c.status == "WARN")
    return {
        "status": _status_from_counts(errors, warnings),
        "checks": [asdict(c) for c in checks],
        "assumptions": {
            "fee_rate": fee_rate,
            "slippage": slippage,
            "spread_bps": spread_bps,
            "tp_execution_mode": tp_execution_mode,
            "funding_rate_per_8h": float(PIPELINE_BT_DEFAULTS.get("funding_rate_per_8h", 0.0)),
        },
    }


def _signal_agreement(real: pd.Series, fallback: pd.Series) -> dict[str, Any]:
    mask = real.notna() | fallback.notna()
    compared = int(mask.sum())
    if compared == 0:
        return {"compared": 0, "matches": 0, "match_rate": 1.0}
    matches = int((real.loc[mask].fillna("NONE") == fallback.loc[mask].fillna("NONE")).sum())
    return {
        "compared": compared,
        "matches": matches,
        "match_rate": round(matches / max(compared, 1), 6),
    }


def audit_live_backtest_parity(data_dir: Path) -> dict[str, Any]:
    """Check whether live signal inputs and active strategy match backtest assumptions."""

    try:
        from live_trading.core.config import BotConfig
        from ml.indicator_signals import compute_combo_signals
        from strategy.active_strategy import active_pointer_path, load_strategy_payload
    except Exception as exc:
        return {
            "status": "WARN",
            "checks": [
                asdict(
                    Check(
                        "legacy_live_strategy_stack_unavailable",
                        "WARN",
                        f"legacy live/GA strategy stack unavailable after strategy reset: {exc}",
                    )
                )
            ],
        }

    checks: list[Check] = []
    cfg = BotConfig.from_project_config(ROOT)

    checks.append(
        _check(
            bool(cfg.strategy_require_active),
            "active_strategy_required",
            "live config requires canonical active strategy pointer",
            "live config can fall back to non-active strategy files",
        )
    )
    checks.append(
        _check(
            str(cfg.strategy_rules_path).replace("\\", "/") == "strategies/active/active.json",
            "active_pointer_path",
            "live config uses strategies/active/active.json",
            f"live config strategy_rules_path={cfg.strategy_rules_path}",
        )
    )

    try:
        payload, source_path, _pointer_path = load_strategy_payload(active_pointer_path(ROOT), ROOT)
        combo = payload.get("combo") or {}
        checks.append(
            _check(
                bool(combo),
                "active_strategy_loads",
                f"active strategy loads from {source_path.relative_to(ROOT)}",
                "active strategy missing combo payload",
            )
        )
    except Exception as exc:
        return {
            "status": "FAIL",
            "checks": [asdict(Check("active_strategy_loads", "FAIL", str(exc)))],
        }

    triggers = [str(combo.get("signal_trigger", "")).lower()] + [
        str(t).lower() for t in combo.get("extra_triggers", [])
    ]
    uses_cvd = "cvd_divergence" in triggers
    checks.append(
        Check(
            name="cvd_live_input_dependency",
            status="WARN" if uses_cvd else "PASS",
            detail="active strategy uses cvd_divergence; live must keep raw klines/taker_buy_volume available"
            if uses_cvd
            else "active strategy does not depend on CVD/taker_buy_volume",
        )
    )

    symbol = str(cfg.symbol).split("/")[0].replace(":USDT", "")
    try:
        data_path = resolve_historical_path(symbol, data_dir, "15m")
    except FileNotFoundError:
        data_path = data_dir / f"{symbol}USDT_15m.parquet"

    if data_path.exists() and combo:
        df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
        df = df[~df.index.duplicated(keep="last")]
        sample = df.tail(5000).copy()
        signals_real = compute_combo_signals(sample, combo)
        signal_counts = {
            "real_long": int((signals_real == "LONG").sum()),
            "real_short": int((signals_real == "SHORT").sum()),
        }

        if uses_cvd and "taker_buy_volume" in sample.columns:
            fallback_sample = sample.copy()
            fallback_sample["taker_buy_volume"] = np.nan
            signals_fallback = compute_combo_signals(fallback_sample, combo)
            agreement = _signal_agreement(signals_real, signals_fallback)
            checks.append(
                Check(
                    name="cvd_real_vs_fallback_signal_parity",
                    status="PASS" if agreement["match_rate"] >= 0.95 else "WARN",
                    detail=(
                        f"last {len(sample)} bars: compared={agreement['compared']}, "
                        f"match_rate={agreement['match_rate']:.3f}; fallback simulates live raw-klines failure"
                    ),
                )
            )
            signal_counts.update(
                {
                    "fallback_long": int((signals_fallback == "LONG").sum()),
                    "fallback_short": int((signals_fallback == "SHORT").sum()),
                    **agreement,
                }
            )
        checks.append(
            Check(
                name="active_strategy_signal_sample",
                status="PASS" if signal_counts["real_long"] + signal_counts["real_short"] > 0 else "WARN",
                detail=f"last {len(sample)} bars signal counts: {signal_counts}",
            )
        )
    else:
        checks.append(_warn("active_symbol_data_missing", f"historical data missing: {data_path}"))

    # Live closed-candle access exists in DataFetcher and backtest enters on the
    # next bar. This check documents that the wiring is present, not that every
    # runtime caller uses it correctly.
    checks.append(
        _check(
            int(getattr(cfg, "candle_fetch_limit", 0)) >= 120,
            "warmup_candle_capacity",
            f"live candle_fetch_limit={cfg.candle_fetch_limit} is sufficient for indicators",
            f"live candle_fetch_limit={cfg.candle_fetch_limit} may be too low",
        )
    )

    errors = sum(1 for c in checks if c.status == "FAIL")
    warnings = sum(1 for c in checks if c.status == "WARN")
    return {
        "status": _status_from_counts(errors, warnings),
        "checks": [asdict(c) for c in checks],
    }


def build_data_report(data_dir: Path, symbols: list[str] | None = None) -> dict[str, Any]:
    wanted_stems = None
    if symbols:
        wanted_stems = {f"{sym.upper().replace('USDT', '')}USDT_15m" for sym in symbols}

    paths_by_stem: dict[str, Path] = {}
    for path in sorted(data_dir.glob("*.csv")):
        if RAW_HISTORICAL_RE.match(path.stem) and (
            wanted_stems is None or path.stem in wanted_stems
        ):
            paths_by_stem.setdefault(path.stem, path)
    for path in sorted(data_dir.glob("*.parquet")):
        if RAW_HISTORICAL_RE.match(path.stem) and (
            wanted_stems is None or path.stem in wanted_stems
        ):
            paths_by_stem[path.stem] = path

    data_reports = [audit_dataset(path) for path in sorted(paths_by_stem.values())]
    if not data_reports:
        data_reports = [
            {
                "file": str(data_dir),
                "symbol": "none",
                "status": "FAIL",
                "checks": [asdict(Check("historical_data", "FAIL", "no CSV or parquet files found"))],
            }
        ]

    statuses = [r["status"] for r in data_reports]
    overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"
    return {
        "report": "HISTORICAL_DATA_TRUST_REPORT",
        "overall_status": overall,
        "data_dir": str(data_dir),
        "symbols": symbols or "ALL",
        "historical_data": data_reports,
        "interpretation": {
            "PASS": "Historical data is suitable for feature-layer and hypothesis research.",
            "WARN": "Historical data is usable, but warnings should be understood first.",
            "FAIL": "Do not use this dataset until failures are fixed.",
        }[overall],
    }


def build_report(data_dir: Path, symbols: list[str] | None = None) -> dict[str, Any]:
    data_report = build_data_report(data_dir, symbols=symbols)
    backtest_report = audit_backtest_engine()
    cost_report = audit_cost_model()
    parity_report = audit_live_backtest_parity(data_dir)
    statuses = [
        data_report["overall_status"],
        backtest_report["status"],
        cost_report["status"],
        parity_report["status"],
    ]
    overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"
    return {
        **data_report,
        "report": "BACKTEST_TRUST_REPORT",
        "overall_status": overall,
        "backtest_engine": backtest_report,
        "cost_model": cost_report,
        "live_backtest_parity": parity_report,
        "interpretation": {
            "PASS": "Suitable for baseline hypothesis research.",
            "WARN": "Usable, but warnings should be understood before trusting edge size.",
            "FAIL": "Do not use for strategy conclusions until failures are fixed.",
        }[overall],
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']}: {report['overall_status']}")
    print(report["interpretation"])
    print("\nHistorical data:")
    for item in report["historical_data"]:
        print(
            f"  {item.get('symbol')}: {item.get('status')} | rows={item.get('rows', '?')} "
            f"| {item.get('start', '?')} -> {item.get('end', '?')}"
        )
        for check in item.get("checks", []):
            if check["status"] != "PASS":
                print(f"    [{check['status']}] {check['name']}: {check['detail']}")
    if "backtest_engine" in report:
        print("\nBacktest engine:")
        print(f"  status: {report['backtest_engine']['status']}")
        for check in report["backtest_engine"].get("checks", []):
            if check["status"] != "PASS":
                print(f"    [{check['status']}] {check['name']}: {check['detail']}")
    if "cost_model" in report:
        print("\nCost model:")
        print(f"  status: {report['cost_model']['status']}")
        for check in report["cost_model"].get("checks", []):
            if check["status"] != "PASS":
                print(f"    [{check['status']}] {check['name']}: {check['detail']}")
    if "live_backtest_parity" in report:
        print("\nLive/backtest parity:")
        print(f"  status: {report['live_backtest_parity']['status']}")
        for check in report["live_backtest_parity"].get("checks", []):
            if check["status"] != "PASS":
                print(f"    [{check['status']}] {check['name']}: {check['detail']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit historical data and backtest trust assumptions")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "historical"))
    parser.add_argument("--symbol", default="ALL", help="Symbol to audit in historical data section, e.g. SOL or ALL")
    parser.add_argument("--save", default=str(ROOT / "analysis" / "backtest_trust_report.json"))
    parser.add_argument("--data-only", action="store_true", help="Run only historical data/schema checks")
    parser.add_argument("--ledger", action="store_true", help="Write an evidence manifest under analysis/runs/")
    args = parser.parse_args()

    symbols = None if args.symbol.upper() == "ALL" else [args.symbol.upper()]
    report = build_data_report(Path(args.data_dir), symbols=symbols) if args.data_only else build_report(Path(args.data_dir), symbols=symbols)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"\nSaved: {save_path}")
    if args.ledger:
        if not symbols or len(symbols) != 1:
            raise SystemExit("--ledger requires a single --symbol")
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("data_audit", symbols[0], "15m"),
            run_type="data_audit",
            symbol=symbols[0],
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/backtest_data_audit.py",
            params={"symbol": symbols[0], "data_only": bool(args.data_only)},
            result=summarize_audit_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")
    raise SystemExit(1 if report["overall_status"] == "FAIL" else 0)


if __name__ == "__main__":
    main()
