# -*- coding: utf-8 -*-
"""Backtest discipline helpers.

The optimized engine can be fast, but research trust comes from the trade
ledger.  These helpers normalize and audit that ledger before any validation
report is allowed to claim evidence.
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
from analysis.optimized_backtest import OptimizedBacktest  # noqa: E402


SCHEMA_VERSION = "backtest_discipline_audit_v1"
ENGINE_VERSION = "optimized_backtest_fee_inclusive_ledger_v1"
REQUIRED_LEDGER_COLUMNS = (
    "entry_time",
    "exit_time",
    "side",
    "entry_price",
    "exit_price",
    "size",
    "pnl",
    "reason",
    "capital_after",
)
OPTIONAL_LEDGER_COLUMNS = (
    "signal_time",
    "signal_bar_index",
    "entry_bar_index",
    "entry_raw_price",
    "net_pnl",
    "gross_pnl",
    "capital_delta",
    "entry_fee",
    "exit_fee",
    "entry_slippage_rate",
    "funding_paid",
    "timestamp_basis",
    "exit_bar_index",
)
DEFAULT_DISCIPLINE_THRESHOLDS = {
    "walk_forward_windows": 6,
    "min_positive_window_ratio": 0.50,
    "monte_carlo_runs": 1000,
    "max_mc_p95_drawdown_pct": 50.0,
    "max_mc_ruin_probability": 0.05,
    "ruin_drawdown_pct": 50.0,
}
ARITHMETIC_ABS_TOLERANCE = 1e-6
ARITHMETIC_REL_TOLERANCE = 1e-6


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def normalize_trade_ledger(trades: pd.DataFrame | list[dict[str, Any]] | None) -> pd.DataFrame:
    """Return a canonical trade ledger with stable columns and dtypes."""

    if trades is None:
        frame = pd.DataFrame()
    elif isinstance(trades, pd.DataFrame):
        frame = trades.copy()
    else:
        frame = pd.DataFrame(trades)

    for column in REQUIRED_LEDGER_COLUMNS + OPTIONAL_LEDGER_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA

    if frame.empty:
        return frame[list(REQUIRED_LEDGER_COLUMNS + OPTIONAL_LEDGER_COLUMNS)]

    # Normalize every timestamp to a single timezone-aware UTC dtype.  Using
    # the default ``pd.to_datetime`` leaves an all-missing optional
    # ``signal_time`` column as timezone-naive ``datetime64``; comparing that
    # column with the aware entry/exit timestamps then raises on newer pandas
    # versions during the audit.  UTC also makes mixed-source ledgers
    # deterministic.
    for column in ("entry_time", "exit_time", "signal_time"):
        frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True)

    numeric_columns = (
        "entry_price",
        "exit_price",
        "size",
        "pnl",
        "capital_after",
        "signal_bar_index",
        "entry_bar_index",
        "entry_raw_price",
        "net_pnl",
        "gross_pnl",
        "capital_delta",
        "entry_fee",
        "exit_fee",
        "entry_slippage_rate",
        "funding_paid",
    )
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["side"] = frame["side"].astype(str)
    frame["reason"] = frame["reason"].astype(str)
    return frame[list(REQUIRED_LEDGER_COLUMNS + OPTIONAL_LEDGER_COLUMNS)]


def execution_model_snapshot(params: dict[str, Any] | OptimizedBacktest | None = None) -> dict[str, Any]:
    """Capture the execution assumptions that materially affect PnL."""

    if isinstance(params, OptimizedBacktest):
        source = params.__dict__
    else:
        source = params or {}
    keys = (
        "fee_rate",
        "maker_fee_rate",
        "taker_fee_rate",
        "slippage",
        "slippage_model",
        "slippage_atr_factor",
        "min_slippage",
        "max_slippage",
        "spread_bps",
        "dual_hit_policy",
        "entry_latency_bars",
        "funding_rate_per_8h",
        "min_notional",
        "size_step",
        "reject_on_min_notional",
        "tp_fill_mode",
        "tp_fill_buffer_bps",
        "tp_execution_mode",
        "leverage",
        "risk_per_trade",
        "fixed_size_mode",
    )
    return {
        "engine_version": ENGINE_VERSION,
        **{key: source.get(key) for key in keys if key in source},
    }


def _arithmetic_close(actual: float, expected: float) -> bool:
    """Compare ledger money without rejecting ordinary float accumulation noise."""

    return bool(
        np.isclose(
            actual,
            expected,
            rtol=ARITHMETIC_REL_TOLERANCE,
            atol=ARITHMETIC_ABS_TOLERANCE,
        )
    )


def _optional_field_state(ledger: pd.DataFrame, column: str) -> str:
    """Return whether an optional column is absent, complete, or partial."""

    present = ledger[column].notna()
    if not bool(present.any()):
        return "absent"
    return "complete" if bool(present.all()) else "partial"


def _position_ledger_key(ledger: pd.DataFrame, row_index: int) -> tuple[Any, ...]:
    """Identify rows belonging to one opened position lifecycle.

    Partial and final close rows share the entry metadata.  The entry bar is
    the strongest identity when it is available; the remaining fields keep
    older/custom ledgers deterministic without requiring a new public column.
    """
    row = ledger.iloc[row_index]
    entry_bar = row["entry_bar_index"]
    if pd.notna(entry_bar):
        return ("entry_bar", float(entry_bar))
    entry_time = row["entry_time"]
    entry_time_key = (
        pd.Timestamp(entry_time).isoformat()
        if pd.notna(entry_time)
        else "<missing-entry-time>"
    )
    entry_price = row["entry_price"]
    try:
        entry_price_key = float(entry_price)
        if not np.isfinite(entry_price_key):
            entry_price_key = "<missing-entry-price>"
    except (TypeError, ValueError):
        entry_price_key = "<missing-entry-price>"
    return (
        "entry_time",
        entry_time_key,
        row["side"],
        entry_price_key,
    )


def audit_trade_ledger(
    trades: pd.DataFrame | list[dict[str, Any]] | None,
    result: dict[str, Any] | None = None,
    *,
    initial_capital: float = 100.0,
) -> dict[str, Any]:
    """Audit ledger realism, capital chaining, and summary consistency."""

    ledger = normalize_trade_ledger(trades)
    failures: list[str] = []
    warnings: list[str] = []

    if ledger.empty:
        if result and result.get("error") == "No trades":
            return {
                "status": "PASS",
                "failures": [],
                "warnings": ["NO_TRADES"],
                "trade_count": 0,
                "sum_pnl": 0.0,
            }
        failures.append("LEDGER_EMPTY")
        return {
            "status": "FAIL",
            "failures": failures,
            "warnings": warnings,
            "trade_count": 0,
            "sum_pnl": 0.0,
        }

    missing_required = [
        column
        for column in REQUIRED_LEDGER_COLUMNS
        if ledger[column].isna().any() or ledger[column].astype(str).eq("<NA>").any()
    ]
    if missing_required:
        failures.append(f"MISSING_REQUIRED_COLUMNS:{','.join(missing_required)}")

    if not ledger["side"].isin(["LONG", "SHORT"]).all():
        failures.append("INVALID_SIDE")
    for column in ("entry_price", "exit_price", "size"):
        values = ledger[column].astype(float)
        if values.isna().any() or (values <= 0).any() or (~np.isfinite(values)).any():
            failures.append(f"INVALID_POSITIVE_NUMERIC:{column}")

    pnl = ledger["pnl"].astype(float)
    pnl_valid = not pnl.isna().any() and bool(np.isfinite(pnl.to_numpy(dtype=float)).all())
    if not pnl_valid:
        failures.append("INVALID_PNL")

    optional_states = {
        column: _optional_field_state(ledger, column)
        for column in OPTIONAL_LEDGER_COLUMNS
    }
    for column, state in optional_states.items():
        if state == "partial":
            failures.append(f"INCOMPLETE_OPTIONAL_FIELD:{column}")

    for column in ("entry_fee", "exit_fee", "entry_slippage_rate"):
        if optional_states[column] == "absent":
            continue
        values = ledger[column].astype(float)
        if values.isna().any() or (~np.isfinite(values.to_numpy(dtype=float))).any() or (values < -1e-12).any():
            failures.append(f"INVALID_NON_NEGATIVE_NUMERIC:{column}")
    for column in ("gross_pnl", "net_pnl", "capital_delta", "funding_paid"):
        if optional_states[column] == "absent":
            continue
        values = ledger[column].astype(float)
        if values.isna().any() or (~np.isfinite(values.to_numpy(dtype=float))).any():
            failures.append(f"INVALID_FINITE_NUMERIC:{column}")

    try:
        initial = float(initial_capital)
    except (TypeError, ValueError):
        initial = float("nan")
    initial_valid = bool(np.isfinite(initial) and initial > 0)
    if not initial_valid:
        failures.append("INVALID_INITIAL_CAPITAL")

    capital_after = ledger["capital_after"].astype(float)
    capital_after_valid = not capital_after.isna().any() and bool(
        np.isfinite(capital_after.to_numpy(dtype=float)).all()
    )
    if not capital_after_valid:
        failures.append("INVALID_CAPITAL_AFTER")

    capital_reconciliation: dict[str, Any] = {
        "status": "NOT_VALIDATED",
        "formula": "initial_capital + cumulative net pnl",
        "initial_capital": initial if np.isfinite(initial) else None,
        "checked_rows": 0,
        "max_abs_error": None,
        "mismatches": [],
    }
    if not initial_valid or not pnl_valid or not capital_after_valid:
        capital_reconciliation["status"] = "FAIL"
        capital_reconciliation["reason"] = "CAPITAL_AFTER_CHAIN_UNVERIFIABLE"
        failures.append("CAPITAL_AFTER_CHAIN_UNVERIFIABLE")
    else:
        # Entry fees are charged when the position opens, before a partial
        # close can produce its first ledger row.  A proportional attribution
        # of that already-paid fee is correct for row economics but cannot be
        # reconstructed by simply summing row net PnL at intermediate rows.
        # When the engine exposes the wallet cashflow fields, debit each
        # position's total entry fee once at its first row and then apply the
        # close cashflow plus signed funding exactly once.
        wallet_fields_complete = all(
            optional_states[column] == "complete"
            for column in ("entry_fee", "capital_delta", "funding_paid")
        )
        if wallet_fields_complete:
            entry_fee_by_position: dict[tuple[Any, ...], float] = {}
            for row_index in range(len(ledger)):
                key = _position_ledger_key(ledger, row_index)
                entry_fee_by_position[key] = entry_fee_by_position.get(key, 0.0) + float(
                    ledger.iloc[row_index]["entry_fee"]
                )

            wallet = initial
            opened_positions: set[tuple[Any, ...]] = set()
            expected_values: list[float] = []
            entry_fee_debits: list[dict[str, Any]] = []
            capital_delta = ledger["capital_delta"].to_numpy(dtype=float)
            funding_paid = ledger["funding_paid"].to_numpy(dtype=float)
            entry_fee_total = 0.0
            for row_index, (close_delta, funding_cost) in enumerate(
                zip(capital_delta, funding_paid, strict=True)
            ):
                key = _position_ledger_key(ledger, row_index)
                if key not in opened_positions:
                    entry_fee = entry_fee_by_position[key]
                    wallet -= entry_fee
                    entry_fee_total += entry_fee
                    opened_positions.add(key)
                    entry_fee_debits.append(
                        {
                            "row": int(row_index),
                            "entry_fee": float(entry_fee),
                        }
                    )
                # ``funding_paid`` is a signed cost: positive means paid and
                # negative means received.  The wallet cashflow is therefore
                # close_delta - funding_paid.
                wallet += float(close_delta) - float(funding_cost)
                expected_values.append(float(wallet))

            expected_capital_after = np.asarray(expected_values, dtype=float)
            capital_reconciliation.update(
                {
                    "formula": (
                        "initial_capital - entry_fee_at_position_open + "
                        "cumulative(capital_delta - funding_paid)"
                    ),
                    "method": "wallet_cashflow",
                    "entry_fee_debit_total": float(entry_fee_total),
                    "entry_fee_debits": entry_fee_debits,
                }
            )
        else:
            expected_capital_after = initial + pnl.cumsum().to_numpy(dtype=float)
        actual_capital_after = capital_after.to_numpy(dtype=float)
        mismatches = []
        errors = []
        for position, (actual, expected) in enumerate(
            zip(actual_capital_after, expected_capital_after, strict=True)
        ):
            error = abs(float(actual) - float(expected))
            errors.append(error)
            if not _arithmetic_close(float(actual), float(expected)):
                mismatches.append(
                    {
                        "row": int(position),
                        "reported": float(actual),
                        "expected": float(expected),
                        "abs_error": float(error),
                    }
                )
        capital_reconciliation.update(
            {
                "status": "PASS" if not mismatches else "FAIL",
                "checked_rows": int(len(actual_capital_after)),
                "max_abs_error": float(max(errors)) if errors else 0.0,
                "mismatches": mismatches,
                "expected_final_capital": float(expected_capital_after[-1]),
                "reported_final_capital": float(actual_capital_after[-1]),
            }
        )
        if mismatches:
            failures.append("CAPITAL_AFTER_CHAIN_MISMATCH")

    entry_time = ledger["entry_time"]
    exit_time = ledger["exit_time"]
    if entry_time.isna().any() or exit_time.isna().any():
        failures.append("INVALID_ENTRY_OR_EXIT_TIME")
    else:
        # Open-label timestamps can legitimately coincide for an intrabar exit.
        known_open_fill = ledger.get("timestamp_basis", pd.Series("", index=ledger.index)).eq("candle_open_labels")
        same_bar_valid = known_open_fill & ledger["signal_time"].lt(entry_time)
        if ((exit_time < entry_time) | ((exit_time == entry_time) & ~same_bar_valid)).any():
            failures.append("SAME_BAR_OR_NEGATIVE_HOLD")

    signal_time = ledger["signal_time"]
    has_signal_time = signal_time.notna()
    if has_signal_time.any() and (signal_time[has_signal_time] >= entry_time[has_signal_time]).any():
        failures.append("SIGNAL_TIME_NOT_BEFORE_ENTRY")

    # The timestamp check above catches the common case, but bar-index
    # metadata is the stronger invariant for a custom engine.  A strategy may
    # accidentally use the current candle close while still producing a
    # superficially plausible timestamp.  Whenever the engine emits both
    # indices, the decision candle must strictly precede the fill candle.
    signal_bar = ledger["signal_bar_index"]
    entry_bar = ledger["entry_bar_index"]
    has_bar_metadata = signal_bar.notna() | entry_bar.notna()
    timing_invariants = {
        "signal_time_before_entry": True,
        "signal_bar_before_entry": True,
        "bar_metadata_complete": True,
    }
    if has_signal_time.any():
        timing_invariants["signal_time_before_entry"] = not bool(
            (signal_time[has_signal_time] >= entry_time[has_signal_time]).any()
        )
    if has_bar_metadata.any():
        complete = signal_bar.notna() & entry_bar.notna()
        timing_invariants["bar_metadata_complete"] = bool(complete[has_bar_metadata].all())
        if not timing_invariants["bar_metadata_complete"]:
            failures.append("INCOMPLETE_SIGNAL_ENTRY_BAR_METADATA")
        else:
            timing_invariants["signal_bar_before_entry"] = not bool(
                (signal_bar[complete] >= entry_bar[complete]).any()
            )
            if not timing_invariants["signal_bar_before_entry"]:
                failures.append("SIGNAL_BAR_NOT_BEFORE_ENTRY_BAR")

    if result and "error" not in result:
        expected_total = float(result.get("total_pnl", 0.0) or 0.0)
        sum_pnl = float(pnl.sum())
        tolerance = max(1e-6, abs(expected_total) * 1e-6)
        if abs(sum_pnl - expected_total) > tolerance:
            failures.append("TRADE_PNL_SUM_DOES_NOT_MATCH_TOTAL_PNL")
        if result.get("final_capital") is not None and capital_reconciliation["status"] == "PASS":
            try:
                reported_final_capital = float(result["final_capital"])
            except (TypeError, ValueError):
                reported_final_capital = float("nan")
            expected_final_capital = capital_reconciliation["reported_final_capital"]
            if not np.isfinite(reported_final_capital) or not _arithmetic_close(
                reported_final_capital, expected_final_capital
            ):
                failures.append("RESULT_FINAL_CAPITAL_DOES_NOT_MATCH_LEDGER")
        reported_trades = int(result.get("total_trades", len(ledger)) or 0)
        if reported_trades != len(ledger):
            failures.append("RESULT_TRADE_COUNT_DOES_NOT_MATCH_LEDGER")
        if float(result.get("total_pnl_pct", 0.0) or 0.0) < 0 and float(result.get("sharpe_ratio", 0.0) or 0.0) > 0:
            failures.append("POSITIVE_SHARPE_WITH_NEGATIVE_PNL")
        if float(result.get("total_pnl_pct", 0.0) or 0.0) < 0 and float(result.get("sortino_ratio", 0.0) or 0.0) > 0:
            failures.append("POSITIVE_SORTINO_WITH_NEGATIVE_PNL")
    else:
        sum_pnl = float(pnl.sum())

    gross_net_reconciliation: dict[str, Any] = {
        "status": "NOT_VALIDATED",
        "formula": "net_pnl = directional price pnl - entry_fee - exit_fee - funding_paid",
        "checked_rows": 0,
        "missing_fields": [],
        "partial_fields": [],
        "mismatches": [],
    }
    arithmetic_fields = ("gross_pnl", "entry_fee", "exit_fee", "funding_paid")
    optional_arithmetic_present = any(
        optional_states[column] != "absent"
        for column in arithmetic_fields + ("net_pnl",)
    )
    gross_net_reconciliation["missing_fields"] = [
        column for column in arithmetic_fields if optional_states[column] == "absent"
    ]
    gross_net_reconciliation["partial_fields"] = [
        column for column in arithmetic_fields + ("net_pnl", "capital_delta")
        if optional_states[column] == "partial"
    ]

    if optional_states["net_pnl"] == "complete":
        diff = (ledger["pnl"].astype(float) - ledger["net_pnl"].astype(float)).abs()
        diff_values = diff.to_numpy(dtype=float)
        if np.isfinite(diff_values).all() and (diff_values > ARITHMETIC_ABS_TOLERANCE).any():
            failures.append("PNL_COLUMN_NOT_NET_PNL")

    price_size_valid = bool(
        ledger["side"].isin(["LONG", "SHORT"]).all()
        and all(
            not ledger[column].isna().any()
            and bool(np.isfinite(ledger[column].to_numpy(dtype=float)).all())
            and bool((ledger[column] > 0).all())
            for column in ("entry_price", "exit_price", "size")
        )
    )
    gross_complete = optional_states["gross_pnl"] == "complete"
    fees_complete = all(
        optional_states[column] == "complete"
        for column in ("entry_fee", "exit_fee", "funding_paid")
    )
    partial_arithmetic = bool(gross_net_reconciliation["partial_fields"])

    if not optional_arithmetic_present:
        gross_net_reconciliation["reason"] = "OPTIONAL_BREAKDOWN_NOT_PRESENT"
    else:
        mismatches: list[dict[str, Any]] = []
        expected_gross = None
        if price_size_valid:
            direction = np.where(ledger["side"].eq("LONG"), 1.0, -1.0)
            expected_gross = direction * (
                ledger["exit_price"].to_numpy(dtype=float)
                - ledger["entry_price"].to_numpy(dtype=float)
            ) * ledger["size"].to_numpy(dtype=float)

        if gross_complete and expected_gross is not None:
            reported_gross = ledger["gross_pnl"].to_numpy(dtype=float)
            gross_mismatches = [
                {
                    "row": int(position),
                    "field": "gross_pnl",
                    "reported": float(gross),
                    "expected": float(expected),
                }
                for position, (gross, expected) in enumerate(
                    zip(reported_gross, expected_gross, strict=True)
                )
                if not _arithmetic_close(float(gross), float(expected))
            ]
            mismatches.extend(gross_mismatches)
            gross_net_reconciliation["gross_pnl_status"] = (
                "PASS" if not gross_mismatches else "FAIL"
            )
            gross_net_reconciliation["checked_rows"] = int(len(ledger))

        # ``capital_delta`` is the close cashflow (gross price PnL minus the
        # exit fee).  Funding is settled separately by the wallet and is
        # reconciled as ``capital_delta - funding_paid`` above; accepting
        # funding in both fields would silently double count it.
        if (
            gross_complete
            and optional_states["exit_fee"] == "complete"
            and optional_states["capital_delta"] == "complete"
            and expected_gross is not None
        ):
            expected_capital_delta = expected_gross - ledger["exit_fee"].to_numpy(dtype=float)
            reported_capital_delta = ledger["capital_delta"].to_numpy(dtype=float)
            capital_delta_mismatches = [
                {
                    "row": int(position),
                    "field": "capital_delta",
                    "reported": float(delta),
                    "expected": float(expected),
                }
                for position, (delta, expected) in enumerate(
                    zip(reported_capital_delta, expected_capital_delta, strict=True)
                )
                if not _arithmetic_close(float(delta), float(expected))
            ]
            mismatches.extend(capital_delta_mismatches)
            gross_net_reconciliation["capital_delta_status"] = (
                "PASS" if not capital_delta_mismatches else "FAIL"
            )

        if fees_complete and pnl_valid and expected_gross is not None:
            entry_fee = ledger["entry_fee"].to_numpy(dtype=float)
            exit_fee = ledger["exit_fee"].to_numpy(dtype=float)
            funding_paid = ledger["funding_paid"].to_numpy(dtype=float)
            expected_net = expected_gross - entry_fee - exit_fee - funding_paid
            reported_net = (
                ledger["net_pnl"].to_numpy(dtype=float)
                if optional_states["net_pnl"] == "complete"
                else pnl.to_numpy(dtype=float)
            )
            net_mismatches = [
                {
                    "row": int(position),
                    "field": "net_pnl",
                    "reported": float(net),
                    "expected": float(expected),
                }
                for position, (net, expected) in enumerate(
                    zip(reported_net, expected_net, strict=True)
                )
                if not _arithmetic_close(float(net), float(expected))
            ]
            mismatches.extend(net_mismatches)
            gross_net_reconciliation["checked_rows"] = int(len(ledger))
            gross_net_reconciliation["net_pnl_source"] = (
                "net_pnl" if optional_states["net_pnl"] == "complete" else "pnl"
            )

        unverifiable = (
            not pnl_valid
            or not price_size_valid
            or not fees_complete
            or partial_arithmetic
        )
        if unverifiable:
            gross_net_reconciliation["status"] = "FAIL"
            gross_net_reconciliation["reason"] = "GROSS_NET_ARITHMETIC_UNVERIFIABLE"
            failures.append("GROSS_NET_ARITHMETIC_UNVERIFIABLE")
        else:
            gross_net_reconciliation["status"] = "PASS" if not mismatches else "FAIL"
        gross_net_reconciliation["mismatches"] = mismatches
        gross_net_reconciliation["gross_pnl_source"] = "reported" if gross_complete else "price_size"
        if any(item["field"] == "gross_pnl" for item in mismatches):
            failures.append("GROSS_PNL_DOES_NOT_MATCH_PRICE_SIZE")
        if any(item["field"] == "net_pnl" for item in mismatches):
            failures.append("NET_PNL_DOES_NOT_MATCH_GROSS_FEES_FUNDING")
        if any(item["field"] == "capital_delta" for item in mismatches):
            failures.append("CAPITAL_DELTA_DOES_NOT_MATCH_GROSS_EXIT_FEE")

    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": warnings,
        "trade_count": int(len(ledger)),
        "sum_pnl": float(sum_pnl),
        "initial_capital": initial if np.isfinite(initial) else None,
        "capital_reconciliation": capital_reconciliation,
        "gross_net_reconciliation": gross_net_reconciliation,
        "fee_columns_present": bool(ledger[["entry_fee", "exit_fee"]].notna().any().any()),
        "signal_timing_present": bool(ledger["signal_time"].notna().any()),
        "bar_timing_present": bool(has_bar_metadata.any()),
        "timing_invariants": timing_invariants,
    }


def _profit_factor_from_pnl(pnl: pd.Series) -> float:
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = abs(float(losses.sum())) if len(losses) else 0.0
    if gross_profit > 0 and gross_loss == 0:
        return float("inf")
    return gross_profit / gross_loss if gross_loss > 0 else 0.0


def _max_drawdown_pct_from_equity(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peaks = np.maximum.accumulate(equity)
    safe_peaks = np.where(peaks <= 0, np.nan, peaks)
    drawdowns = (peaks - equity) / safe_peaks * 100.0
    return float(np.nanmax(drawdowns)) if len(drawdowns) else 0.0


def summarize_trade_slice(
    trades: pd.DataFrame | list[dict[str, Any]] | None,
    *,
    initial_capital: float = 100.0,
) -> dict[str, Any]:
    """Summarize one chronological trade slice using net ledger PnL."""

    ledger = normalize_trade_ledger(trades)
    if ledger.empty:
        return {
            "closed_trades": 0,
            "pnl_pct": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
            "max_drawdown_pct": 0.0,
        }
    pnl = ledger["pnl"].astype(float)
    equity = np.concatenate(([initial_capital], initial_capital + pnl.cumsum().to_numpy()))
    return {
        "closed_trades": int(len(ledger)),
        "pnl_pct": float(pnl.sum() / initial_capital * 100.0),
        "profit_factor": _profit_factor_from_pnl(pnl),
        "win_rate": float((pnl > 0).mean() * 100.0),
        "max_drawdown_pct": _max_drawdown_pct_from_equity(equity),
    }


def walk_forward_trade_matrix(
    trades: pd.DataFrame | list[dict[str, Any]] | None,
    *,
    windows: int = 6,
    initial_capital: float = 100.0,
    min_positive_window_ratio: float = DEFAULT_DISCIPLINE_THRESHOLDS["min_positive_window_ratio"],
) -> dict[str, Any]:
    """Split closed trades chronologically and report stability by window."""

    ledger = normalize_trade_ledger(trades)
    if ledger.empty:
        return {
            "status": "FAIL",
            "windows": int(windows),
            "positive_windows": 0,
            "evaluated_windows": 0,
            "positive_window_ratio": 0.0,
            "rows": [],
            "reason": "NO_TRADES",
        }

    frame = ledger.sort_values("entry_time").reset_index(drop=True)
    chunks = np.array_split(frame.index.to_numpy(), max(1, int(windows)))
    rows: list[dict[str, Any]] = []
    positive = 0
    evaluated = 0
    for i, chunk in enumerate(chunks):
        if len(chunk) == 0:
            continue
        subset = frame.loc[chunk]
        summary = summarize_trade_slice(subset, initial_capital=initial_capital)
        is_positive = summary["closed_trades"] > 0 and summary["pnl_pct"] > 0
        positive += int(is_positive)
        evaluated += 1
        rows.append(
            {
                "window": i + 1,
                "start": subset["entry_time"].min(),
                "end": subset["entry_time"].max(),
                "positive": bool(is_positive),
                **summary,
            }
        )

    ratio = positive / evaluated if evaluated else 0.0
    status = "PASS" if evaluated > 0 and ratio >= min_positive_window_ratio else "FAIL"
    return {
        "status": "NOT_VALIDATED",
        "diagnostic_status": status,
        "method": "temporal_trade_slices_without_refit",
        "windows": int(windows),
        "positive_windows": int(positive),
        "evaluated_windows": int(evaluated),
        "positive_window_ratio": float(ratio),
        "rows": rows,
        "reason": "WALK_FORWARD_STABILITY_OK" if status == "PASS" else "WALK_FORWARD_STABILITY_FAILED",
    }


def monte_carlo_trade_risk(
    trades: pd.DataFrame | list[dict[str, Any]] | None,
    *,
    runs: int = DEFAULT_DISCIPLINE_THRESHOLDS["monte_carlo_runs"],
    seed: int = 42,
    initial_capital: float = 100.0,
    ruin_drawdown_pct: float = DEFAULT_DISCIPLINE_THRESHOLDS["ruin_drawdown_pct"],
    max_p95_drawdown_pct: float = DEFAULT_DISCIPLINE_THRESHOLDS["max_mc_p95_drawdown_pct"],
    max_ruin_probability: float = DEFAULT_DISCIPLINE_THRESHOLDS["max_mc_ruin_probability"],
) -> dict[str, Any]:
    """Shuffle the net trade sequence and estimate drawdown path risk."""

    ledger = normalize_trade_ledger(trades)
    if ledger.empty:
        return {
            "status": "FAIL",
            "runs": 0,
            "ruin_probability": 1.0,
            "max_drawdown_p50": 0.0,
            "max_drawdown_p95": 0.0,
            "reason": "NO_TRADES",
        }

    pnl = ledger["pnl"].astype(float).to_numpy()
    if len(pnl) < 2:
        dd = _max_drawdown_pct_from_equity(np.concatenate(([initial_capital], initial_capital + np.cumsum(pnl))))
        status = "PASS" if dd <= max_p95_drawdown_pct else "FAIL"
        return {
            "status": "NOT_VALIDATED",
            "diagnostic_status": status,
            "runs": 1,
            "ruin_probability": float(dd >= ruin_drawdown_pct),
            "max_drawdown_p50": float(dd),
            "max_drawdown_p95": float(dd),
            "reason": "MONTE_CARLO_SINGLE_TRADE",
        }

    rng = np.random.default_rng(seed)
    drawdowns: list[float] = []
    ruin_count = 0
    total_runs = max(1, int(runs))
    remaining = total_runs
    batch_size = 256
    while remaining > 0:
        batch = min(batch_size, remaining)
        # A row-wise random-key sort is equivalent to drawing a fresh
        # permutation for each run, while allowing NumPy to perform the
        # expensive cumulative-equity and drawdown work in bulk.
        keys = rng.random((batch, len(pnl)))
        order = np.argsort(keys, axis=1)
        shuffled = pnl[order]
        equity = np.concatenate((np.full((batch, 1), initial_capital), initial_capital + np.cumsum(shuffled, axis=1)), axis=1)
        peaks = np.maximum.accumulate(equity, axis=1)
        safe_peaks = np.where(peaks <= 0, np.nan, peaks)
        path_dd = (peaks - equity) / safe_peaks * 100.0
        batch_dd = np.nanmax(path_dd, axis=1)
        drawdowns.extend(batch_dd.tolist())
        ruin_count += int(
            np.count_nonzero(
                (batch_dd >= ruin_drawdown_pct)
                | (np.nanmin(equity, axis=1) <= initial_capital * 0.5)
            )
        )
        remaining -= batch

    ruin_probability = ruin_count / len(drawdowns)
    p50 = float(np.percentile(drawdowns, 50))
    p95 = float(np.percentile(drawdowns, 95))
    status = "PASS" if p95 <= max_p95_drawdown_pct and ruin_probability <= max_ruin_probability else "FAIL"
    return {
        "status": "NOT_VALIDATED",
        "diagnostic_status": status,
        "method": "trade_permutation_not_calendar_portfolio_bootstrap",
        "runs": int(len(drawdowns)),
        "seed": int(seed),
        "ruin_drawdown_pct": float(ruin_drawdown_pct),
        "ruin_probability": float(ruin_probability),
        "max_drawdown_p50": p50,
        "max_drawdown_p95": p95,
        "reason": "MONTE_CARLO_RISK_OK" if status == "PASS" else "MONTE_CARLO_RISK_FAILED",
    }


def build_backtest_discipline_pack(
    trades: pd.DataFrame | list[dict[str, Any]] | None,
    result: dict[str, Any] | None,
    *,
    initial_capital: float = 100.0,
    windows: int = DEFAULT_DISCIPLINE_THRESHOLDS["walk_forward_windows"],
    mc_runs: int = DEFAULT_DISCIPLINE_THRESHOLDS["monte_carlo_runs"],
    seed: int = 42,
) -> dict[str, Any]:
    """Single pass/fail package used by validation reports and workbench gates."""

    ledger_audit = audit_trade_ledger(trades, result, initial_capital=initial_capital)
    walk_forward = walk_forward_trade_matrix(trades, windows=windows, initial_capital=initial_capital)
    monte_carlo = monte_carlo_trade_risk(
        trades,
        runs=mc_runs,
        seed=seed,
        initial_capital=initial_capital,
    )
    failures: list[str] = []
    if ledger_audit["status"] != "PASS":
        failures.append("LEDGER_AUDIT_FAILED")
    if walk_forward["status"] != "PASS":
        failures.append("WALK_FORWARD_FAILED")
    if monte_carlo["status"] != "PASS":
        failures.append("MONTE_CARLO_FAILED")
    return {
        "status": "FAIL" if ledger_audit["status"] != "PASS" else "NOT_VALIDATED",
        "failures": failures,
        "ledger_audit": ledger_audit,
        "walk_forward": walk_forward,
        "monte_carlo": monte_carlo,
    }


def _synthetic_df() -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=70, freq="1h")
    close = np.full(len(idx), 100.0)
    open_ = np.full(len(idx), 100.0)
    high = np.full(len(idx), 101.2)
    low = np.full(len(idx), 99.8)
    close[61:] = 101.5
    high[61:] = 102.0
    low[61:] = 100.5
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(len(idx), 1000.0),
            "atr": np.full(len(idx), 1.0),
        },
        index=idx,
    )


def run_synthetic_discipline_checks() -> dict[str, Any]:
    """Run small deterministic checks against the optimized engine."""

    df = _synthetic_df()
    bt = OptimizedBacktest(
        initial_capital=100.0,
        fixed_size_mode=True,
        leverage=1,
        risk_per_trade=0.02,
        fee_rate=0.001,
        taker_fee_rate=0.001,
        maker_fee_rate=0.0002,
        slippage=0.0,
        slippage_model="fixed",
        min_slippage=0.0,
        max_slippage=0.0,
        spread_bps=0.0,
        sl_atr_mult=2.0,
        tp_atr_mult=1.0,
        max_bars=6,
        partial_close_pct=999.0,
        trail_start=999.0,
        retrace_trigger=999.0,
        stale_timeout_bars=0,
        tp_execution_mode="market",
    )
    bt._external_signals = {df.index[59]: "LONG"}
    result = bt.run(df)
    audit = audit_trade_ledger(result.get("trades"), result, initial_capital=100.0)
    discipline_pack = build_backtest_discipline_pack(
        result.get("trades"),
        result,
        initial_capital=100.0,
        mc_runs=200,
    )
    ledger = normalize_trade_ledger(result.get("trades"))
    return {
        "status": "PASS" if audit["status"] == "PASS" and discipline_pack["status"] == "PASS" else "FAIL",
        "audit": audit,
        "discipline_pack": discipline_pack,
        "result": {k: v for k, v in result.items() if k != "trades"},
        "first_trade": ledger.head(1).to_dict(orient="records")[0] if not ledger.empty else None,
        "checks": {
            "fee_inclusive_pnl": bool(audit["status"] == "PASS"),
            "signal_before_entry": bool(
                not ledger.empty
                and pd.notna(ledger.iloc[0]["signal_time"])
                and ledger.iloc[0]["signal_time"] < ledger.iloc[0]["entry_time"]
            ),
            "exit_not_before_entry": bool(
                not ledger.empty
                and ledger.iloc[0]["exit_time"] >= ledger.iloc[0]["entry_time"]
            ),
        },
    }


def build_report(symbol: str = "SOL") -> dict[str, Any]:
    synthetic = run_synthetic_discipline_checks()
    failures = []
    if synthetic["status"] != "PASS":
        failures.append("SYNTHETIC_LEDGER_AUDIT_FAILED")
    for name, passed in synthetic["checks"].items():
        if not passed:
            failures.append(f"SYNTHETIC_CHECK_FAILED:{name}")
    return {
        "schema_version": SCHEMA_VERSION,
        "report": "BACKTEST_DISCIPLINE_AUDIT",
        "generated_at_utc": utc_run_id("backtest_discipline_audit", symbol, "1h"),
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "engine_version": ENGINE_VERSION,
        "overall_status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "synthetic_checks": synthetic,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit backtest discipline contracts")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--save", default="analysis/reports/backtest_discipline_audit_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(symbol=args.symbol)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | {report['symbol']} | {report['overall_status']}")
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("backtest_discipline_audit", args.symbol, "1h"),
            run_type="backtest_discipline_audit",
            symbol=args.symbol,
            timeframe="1h",
            data_dir=Path("data/historical"),
            script="analysis/backtest_discipline.py",
            params={"research_only": True},
            result={
                "overall_status": report["overall_status"],
                "failures": report["failures"],
            },
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
