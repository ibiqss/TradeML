# -*- coding: utf-8 -*-
"""Trade lifecycle and causal one-add-on research for the frozen 50k LONG.

This is an exploratory, research-only report.  It answers two questions that
are easy to mix up in a fixed-horizon backtest:

* where was a trade actually closed (scheduled close versus hard stop), and
  how much intrabar MFE was given back before that close; and
* whether one *causally* triggered add-on can improve the frozen trade set.

The add-on probe only reads bars through a closed trigger bar and enters at the
next bar open.  It is deliberately not a candidate selector, does not create
registry/bundle/live files, and does not use future MFE to decide an entry.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    BreakerSpec,
    _build_events,
    apply_breaker,
)
from analysis.strategy_factory.long_50k_hard_stop_search import _hard_stop_row  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX as FROZEN_EXTENSION_MIX  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


VERSION = "long_50k_lifecycle_addon_research_v2"
# The frozen 69k core is the reference.  The core itself is not hard-stop
# replayed here; the add-on leg uses this catastrophe distance only when its
# requested exposure is evaluated.  Mixing a hard-stop subset into the core
# would silently turn the comparison into the older ~65k baseline.
ADDON_STOP_BPS = 1000.0
LOSS_OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
CORE_REFERENCE_REPORT = ROOT / "analysis/reports/long_50k_overfit_audit_730d_20260829.json"
DEFAULT_SAVE = ROOT / "analysis/reports/long_50k_lifecycle_addon_research_730d_20260829.json"
DEFAULT_CSV = ROOT / "analysis/reports/long_50k_lifecycle_addon_trades_730d_20260829.csv"
DEFAULT_PATH_CSV = ROOT / "analysis/reports/long_50k_lifecycle_addon_paths_730d_20260829.csv"
DEFAULT_ADDON_CSV = ROOT / "analysis/reports/long_50k_lifecycle_addon_grid_730d_20260829.csv"


def _ts(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _summary(values: list[float] | np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    positive = array[array > 0]
    negative = array[array < 0]
    equity = np.cumsum(array)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    dd = float(np.max(peak[1:] - equity)) if len(array) else 0.0
    return {
        "trade_count": int(len(array)),
        "positive_trades": int(len(positive)),
        "negative_trades": int(len(negative)),
        "net_return_bps": float(array.sum()) if len(array) else 0.0,
        "winner_bps": float(positive.sum()) if len(positive) else 0.0,
        "loser_bps": float(negative.sum()) if len(negative) else 0.0,
        "loss_bps_abs": float(-negative.sum()) if len(negative) else 0.0,
        "profit_factor": float(positive.sum() / abs(negative.sum())) if len(negative) and negative.sum() else None,
        "max_drawdown_bps": dd,
        "worst_loss_bps": float(array.min()) if len(array) else None,
        "median_bps": float(np.median(array)) if len(array) else None,
    }


def _close_return_bps(close: float, entry: float) -> float:
    return (float(close) / float(entry) - 1.0) * 10000.0


def _ohlc_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cache numeric OHLC arrays so a grid does not recast full frames per leg."""

    cached = frame.attrs.get("_addon_ohlc_arrays")
    if cached is not None:
        return cached
    arrays = (
        pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float),
    )
    frame.attrs["_addon_ohlc_arrays"] = arrays
    return arrays


def _leg_result(
    frame: pd.DataFrame,
    entry_index: int,
    deadline: int,
    entry_price: float,
    *,
    stop_bps: float,
    fees_bps: float,
    slippage_bps: float,
    stress_bps: float = 0.0,
    stop_price_override: float | None = None,
) -> dict[str, Any]:
    """Replay one LONG leg with first-low hard stop or scheduled close."""

    stop_price = float(stop_price_override) if stop_price_override is not None else float(entry_price) * (1.0 - float(stop_bps) / 10000.0)
    opens, _highs, lows, closes = _ohlc_arrays(frame)
    deadline = min(int(deadline), len(frame) - 1)
    hit: tuple[int, float] | None = None
    for index in range(int(entry_index), deadline + 1):
        if np.isfinite(lows[index]) and lows[index] <= stop_price:
            bar_open = float(opens[index])
            hit = (index, bar_open if bar_open <= stop_price else stop_price)
            break
    if hit is None:
        exit_index = deadline
        exit_price = float(closes[deadline])
        reason = "MAX_TIME"
    else:
        exit_index, exit_price = hit
        reason = "HARD_STOP"
    gross = _close_return_bps(exit_price, entry_price)
    net = gross - float(fees_bps) - float(slippage_bps) - float(stress_bps)
    return {
        "entry_index": int(entry_index),
        "exit_index": int(exit_index),
        "exit_price": float(exit_price),
        "exit_reason": reason,
        "gross_return_bps": float(gross),
        "net_return_bps": float(net),
    }


def _path_diagnostics(row: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    """Measure realised exit, intrabar MFE/MAE and causal state at checkpoints."""

    entry_index = int(row["entry_index"])
    exit_index = int(row["exit_index"])
    entry_price = float(row["entry_price"])
    start = max(0, entry_index)
    end = min(len(frame) - 1, exit_index)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)[start : end + 1]
    highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)[start : end + 1]
    lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)[start : end + 1]
    close_returns = np.asarray([_close_return_bps(x, entry_price) if np.isfinite(x) else np.nan for x in closes])
    high_returns = np.asarray([_close_return_bps(x, entry_price) if np.isfinite(x) else np.nan for x in highs])
    low_returns = np.asarray([_close_return_bps(x, entry_price) if np.isfinite(x) else np.nan for x in lows])
    valid_high = np.isfinite(high_returns)
    valid_low = np.isfinite(low_returns)
    mfe = float(np.nanmax(high_returns)) if valid_high.any() else None
    mae = float(np.nanmin(low_returns)) if valid_low.any() else None
    peak_offset = int(np.nanargmax(high_returns)) if valid_high.any() else None
    trough_offset = int(np.nanargmin(low_returns)) if valid_low.any() else None
    realised_gross = float(row.get("gross_return_bps", 0.0))
    realised_net = float(row.get("net_return_bps", 0.0))
    result: dict[str, Any] = {
        "path_bars": int(max(0, end - start + 1)),
        "realised_exit_reason": str(row.get("exit_reason", "UNKNOWN")),
        "realised_exit_index": int(exit_index),
        "realised_exit_time": str(row.get("exit_time")),
        "realised_gross_bps": realised_gross,
        "realised_net_bps": realised_net,
        "mfe_bps_from_high": mfe,
        "mae_bps_from_low": mae,
        "mfe_peak_bar_offset": peak_offset,
        "mae_trough_bar_offset": trough_offset,
        "mfe_to_realised_giveback_bps": (float(mfe) - realised_gross) if mfe is not None else None,
        "mfe_to_realised_capture_pct": (100.0 * realised_gross / float(mfe)) if mfe and mfe > 0 else None,
        "mfe_before_exit": bool(mfe is not None and peak_offset is not None and peak_offset < len(close_returns) - 1),
    }
    for checkpoint in (3, 6, 12, 18, 24, 36, 48):
        key = f"bar{checkpoint}"
        if checkpoint >= len(close_returns):
            result[f"{key}_close_bps"] = None
            result[f"{key}_mfe_bps"] = None
            result[f"{key}_mae_bps"] = None
            result[f"{key}_bars_since_high"] = None
            result[f"{key}_return3_bps"] = None
            result[f"{key}_return6_bps"] = None
            continue
        upto = high_returns[: checkpoint + 1]
        running = np.maximum.accumulate(upto)
        latest_high = int(np.flatnonzero(np.isclose(upto, running[-1], rtol=0.0, atol=1e-9))[-1])
        result[f"{key}_close_bps"] = float(close_returns[checkpoint]) if np.isfinite(close_returns[checkpoint]) else None
        result[f"{key}_mfe_bps"] = float(np.nanmax(upto)) if np.isfinite(upto).any() else None
        result[f"{key}_mae_bps"] = float(np.nanmin(low_returns[: checkpoint + 1])) if np.isfinite(low_returns[: checkpoint + 1]).any() else None
        result[f"{key}_bars_since_high"] = int(checkpoint - latest_high)
        result[f"{key}_return3_bps"] = float(close_returns[checkpoint] - close_returns[checkpoint - 3]) if checkpoint >= 3 and np.isfinite(close_returns[checkpoint]) and np.isfinite(close_returns[checkpoint - 3]) else None
        result[f"{key}_return6_bps"] = float(close_returns[checkpoint] - close_returns[checkpoint - 6]) if checkpoint >= 6 and np.isfinite(close_returns[checkpoint]) and np.isfinite(close_returns[checkpoint - 6]) else None
    return result


def _build_trade_rows() -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame], dict[str, Any]]:
    # Keep lifecycle measurements on the same frozen extension mix used by
    # the authoritative stop1000/48h/72h validation report.  The circuit
    # breaker's ``BEST_MIX`` is a different exploratory mix and would make the
    # trade count silently diverge from that profile.
    base_rows, _ = _build_events(COMBO_DEFAULT, FROZEN_EXTENSION_MIX)
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    # Preserve the exact 250-trade core input used by the authoritative 69k
    # overfit audit.  Do not apply the old hard-stop-1000 replay here.
    accepted, diagnostics = apply_window(base_rows, LOSS_OVERLAY)
    accepted.sort(key=lambda row: (_ts(row["signal_time"]), str(row["symbol"]), int(row["signal_index"])))
    output: list[dict[str, Any]] = []
    for serial, row in enumerate(accepted, start=1):
        symbol = str(row["symbol"])
        frame = frames[symbol]
        item = {
            "trade_number": serial,
            "trade_id": f"{symbol}_sig{int(row['signal_index'])}_entry{int(row['entry_index'])}",
            "symbol": symbol,
            "signal_time": str(row.get("signal_time")),
            "entry_time": str(row.get("entry_time")),
            "exit_time": str(row.get("exit_time")),
            "signal_index": int(row.get("signal_index", -1)),
            "entry_index": int(row["entry_index"]),
            "exit_index": int(row["exit_index"]),
            "scheduled_exit_index": int(row.get("scheduled_exit_index", row["exit_index"])),
            "entry_price": float(row["entry_price"]),
            "exit_price": float(row["exit_price"]),
            "exit_reason": str(row.get("exit_reason")),
            "gross_return_bps": float(row.get("gross_return_bps", 0.0)),
            "net_return_bps": float(row.get("net_return_bps", 0.0)),
            "fees_bps": float(row.get("fees_bps", 0.0)),
            "slippage_bps": float(row.get("slippage_bps", 0.0)),
            "hard_stop_bps": None,
            "label": "WIN" if float(row.get("net_return_bps", 0.0)) > 0 else "LOSS",
        }
        item.update(_path_diagnostics(row, frame))
        output.append(item)
    return output, frames, diagnostics


def _path_rows(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Emit one row per holding bar so MFE/MAE is auditable, not inferred."""

    output: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        entry_index = int(trade["entry_index"])
        exit_index = min(int(trade["exit_index"]), len(frame) - 1)
        entry_price = float(trade["entry_price"])
        high_returns: list[float] = []
        low_returns: list[float] = []
        close_returns: list[float] = []
        for position in range(entry_index, exit_index + 1):
            source = frame.iloc[position]
            high = float(source["high"])
            low = float(source["low"])
            close = float(source["close"])
            high_ret = _close_return_bps(high, entry_price)
            low_ret = _close_return_bps(low, entry_price)
            close_ret = _close_return_bps(close, entry_price)
            high_returns.append(high_ret)
            low_returns.append(low_ret)
            close_returns.append(close_ret)
            running_mfe = float(np.nanmax(high_returns))
            running_mae = float(np.nanmin(low_returns))
            peak_positions = [idx for idx, value in enumerate(high_returns) if value >= running_mfe - 1e-9]
            bars_since_high = len(high_returns) - 1 - peak_positions[-1]
            item: dict[str, Any] = {
                "trade_id": trade["trade_id"],
                "trade_number": trade["trade_number"],
                "symbol": trade["symbol"],
                "label": trade["label"],
                "exit_reason": trade["exit_reason"],
                "signal_time": trade["signal_time"],
                "entry_time": trade["entry_time"],
                "exit_time": trade["exit_time"],
                "entry_index": entry_index,
                "exit_index": exit_index,
                "bar_index": int(position),
                "bar_offset": int(position - entry_index),
                "bar_timestamp_utc": str(frame.index[position]),
                "open": float(source["open"]),
                "high": high,
                "low": low,
                "close": close,
                "volume": float(source["volume"]) if "volume" in source and pd.notna(source["volume"]) else None,
                "close_return_bps_from_entry": close_ret,
                "intrabar_mfe_bps_from_entry": high_ret,
                "intrabar_mae_bps_from_entry": low_ret,
                "running_mfe_bps": running_mfe,
                "running_mae_bps": running_mae,
                "bars_since_high": int(bars_since_high),
                "new_high": bool(bars_since_high == 0),
                "close_return_3bar_bps": (close_returns[-1] - close_returns[-4]) if len(close_returns) >= 4 else None,
                "close_return_6bar_bps": (close_returns[-1] - close_returns[-7]) if len(close_returns) >= 7 else None,
                "oi_available": bool(pd.notna(source.get("open_interest"))) if "open_interest" in source else False,
                "open_interest": float(source["open_interest"]) if "open_interest" in source and pd.notna(source["open_interest"]) else None,
                "oi_pct_6": float(source["oi_pct_6"]) if "oi_pct_6" in source and pd.notna(source["oi_pct_6"]) else None,
                "oi_pct_24": float(source["oi_pct_24"]) if "oi_pct_24" in source and pd.notna(source["oi_pct_24"]) else None,
                "funding_rate": float(source["funding_rate"]) if "funding_rate" in source and pd.notna(source["funding_rate"]) else None,
                "funding_z_48": float(source["funding_z_48"]) if "funding_z_48" in source and pd.notna(source["funding_z_48"]) else None,
                "flow_delta": float(source["flow_delta"]) if "flow_delta" in source and pd.notna(source["flow_delta"]) else None,
                "flow_z48": float(source["flow_z48"]) if "flow_z48" in source and pd.notna(source["flow_z48"]) else None,
                "regime_id": str(source["regime_id"]) if "regime_id" in source and pd.notna(source["regime_id"]) else None,
            }
            output.append(item)
    return output


def _addon_for_trade(
    trade: dict[str, Any],
    frame: pd.DataFrame,
    *,
    min_age: int,
    threshold_bps: float,
    fraction: float,
    stop_mode: str = "same_stop",
    confirmation_mode: str = "structure",
) -> dict[str, Any]:
    """Find one closed-bar trigger and replay a fractional second leg."""

    entry_index = int(trade["entry_index"])
    deadline = int(trade.get("scheduled_exit_index", trade["exit_index"]))
    initial_exit = int(trade["exit_index"])
    entry_price = float(trade["entry_price"])
    opens, highs, _lows, close = _ohlc_arrays(frame)
    flow_values = pd.to_numeric(frame["flow_delta"], errors="coerce").to_numpy(dtype=float) if "flow_delta" in frame.columns else np.full(len(frame), np.nan)
    oi_values = pd.to_numeric(frame["oi_pct_6"], errors="coerce").to_numpy(dtype=float) if "oi_pct_6" in frame.columns else np.full(len(frame), np.nan)
    trigger_index: int | None = None
    for offset in range(max(0, int(min_age)), max(0, initial_exit - entry_index)):
        index = entry_index + offset
        next_index = index + 1
        if next_index >= len(frame) or index >= deadline or not np.isfinite(close[index]):
            continue
        current_bps = _close_return_bps(close[index], entry_price)
        prior_closes = close[entry_index:index]
        fresh_high = bool(len(prior_closes) == 0 or close[index] > np.nanmax(prior_closes))
        # Causal continuation check: current closed price is above its
        # three-bar closed price and the current bar's high is valid.
        if offset < 3 or not np.isfinite(close[index - 3]) or not np.isfinite(highs[index]):
            continue
        momentum3 = _close_return_bps(close[index], close[index - 3])
        momentum6 = (
            _close_return_bps(close[index], close[index - 6])
            if offset >= 6 and np.isfinite(close[index - 6])
            else None
        )
        flow = float(flow_values[index]) if np.isfinite(flow_values[index]) else None
        oi6 = float(oi_values[index]) if np.isfinite(oi_values[index]) else None
        # These are intentionally causal, closed-bar checks.  The OI guard is
        # a safety guard rather than an alpha threshold: it blocks a severe OI
        # collapse, while leaving the exact cutoff for a later train-only
        # calibration.  Missing context never silently passes a context mode.
        flow_ok = flow is not None and flow >= 0.0
        oi_ok = oi6 is not None and oi6 >= -0.05
        momentum_ok = momentum3 > 0.0 and (momentum6 is None or momentum6 >= 0.0)
        confirmation_ok = {
            "structure": fresh_high and momentum3 > 0.0,
            "structure_flow": fresh_high and momentum3 > 0.0 and flow_ok,
            "structure_oi_guard": fresh_high and momentum3 > 0.0 and oi_ok,
            "all_context": fresh_high and momentum_ok and flow_ok and oi_ok,
        }.get(str(confirmation_mode), False)
        if current_bps >= float(threshold_bps) and confirmation_ok:
            trigger_index = index
            break
    if trigger_index is None:
        return {
            "addon_triggered": False,
            "addon_trigger_index": None,
            "addon_entry_index": None,
            "addon_net_bps_on_initial_notional": 0.0,
            "addon_fraction": float(fraction),
            "addon_stop_mode": stop_mode,
            "addon_confirmation_mode": confirmation_mode,
            "addon_risk_bps_from_entry": 0.0,
            "risk_multiple_vs_base": 1.0,
            "addon_contribution_bps": 0.0,
            "combined_net_bps": float(trade["net_return_bps"]),
            "addon_exit_reason": None,
        }
    addon_entry_index = trigger_index + 1
    addon_entry_price = float(opens[addon_entry_index])
    # The second leg is allowed to run to the same scheduled deadline, with
    # its own causal hard stop.  If the first leg stopped, no trigger can have
    # been observed after that stop, so this branch is only MAX_TIME in normal
    # operation; retaining the bound makes the invariant explicit.
    addon_deadline = min(deadline, int(trade["exit_index"]) if trade["exit_reason"] == "HARD_STOP" else deadline)
    fees = float(trade.get("fees_bps", 0.0))
    slippage = float(trade.get("slippage_bps", 0.0))
    # ``protected_entry`` puts the add-on stop at the original entry price.
    # That is a causal, risk-aware probe: at +200 bps the new leg has only
    # roughly 200 bps of price risk instead of another full 1000-bps stop.
    stop_override = entry_price if stop_mode == "protected_entry" else None
    addon = _leg_result(frame, addon_entry_index, addon_deadline, addon_entry_price, stop_bps=ADDON_STOP_BPS, fees_bps=fees, slippage_bps=slippage, stop_price_override=stop_override)
    contribution = float(fraction) * float(addon["net_return_bps"])
    addon_risk_bps = max(0.0, _close_return_bps(addon_entry_price, float(stop_override)) if stop_override is not None else ADDON_STOP_BPS)
    # Express incremental stop risk in units of the base 1000-bps leg.  This
    # lets the report compare an uncapped add-on with a fixed 5% wallet-risk
    # budget without pretending that every add-on carries another full stop.
    risk_multiple = 1.0 + float(fraction) * addon_risk_bps / ADDON_STOP_BPS
    return {
        "addon_triggered": True,
        "addon_trigger_index": int(trigger_index),
        "addon_trigger_time": str(frame.index[trigger_index]),
        "addon_entry_index": int(addon_entry_index),
        "addon_entry_time": str(frame.index[addon_entry_index]),
        "addon_entry_price": addon_entry_price,
        "addon_exit_index": int(addon["exit_index"]),
        "addon_exit_price": float(addon["exit_price"]),
        "addon_exit_reason": str(addon["exit_reason"]),
        "addon_gross_return_bps": float(addon["gross_return_bps"]),
        "addon_net_return_bps": float(addon["net_return_bps"]),
        "addon_net_bps_on_initial_notional": float(addon["net_return_bps"]),
        "addon_fraction": float(fraction),
        "addon_stop_mode": stop_mode,
        "addon_confirmation_mode": confirmation_mode,
        "addon_risk_bps_from_entry": addon_risk_bps,
        "risk_multiple_vs_base": risk_multiple,
        "addon_contribution_bps": contribution,
        "combined_net_bps": float(trade["net_return_bps"]) + contribution,
    }


def _addon_grid(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], *, phase1: bool = False) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    # This is intentionally small and predeclared. It is a probe, not a broad
    # optimiser; thresholds are based on closed returns, never MFE.
    stop_modes = ("protected_entry",) if phase1 else ("same_stop", "protected_entry")
    confirmation_modes = ("structure_flow", "all_context") if phase1 else ("structure", "structure_flow", "structure_oi_guard", "all_context")
    min_ages = (6, 12) if phase1 else (6, 12, 18)

    def stats(part: list[dict[str, Any]]) -> dict[str, Any]:
        return _summary([float(x["combined_net_bps"]) for x in part])

    def risk_capped(part: list[dict[str, Any]]) -> dict[str, Any]:
        # Descriptive fixed-risk normalization only; the later wallet replay
        # remains authoritative for sizing because this lab has no overlap
        # aware equity curve.
        return _summary([float(x["combined_net_bps"]) / float(x.get("risk_multiple_vs_base", 1.0)) for x in part])

    for stop_mode in stop_modes:
        for confirmation_mode in confirmation_modes:
            for min_age in min_ages:
                for threshold in (200.0, 300.0, 400.0):
                    for fraction in (0.25, 1.0 / 3.0, 0.50):
                        rows: list[dict[str, Any]] = []
                        for trade in trades:
                            addon = _addon_for_trade(
                                trade,
                                frames[str(trade["symbol"])],
                                min_age=min_age,
                                threshold_bps=threshold,
                                fraction=fraction,
                                stop_mode=stop_mode,
                                confirmation_mode=confirmation_mode,
                            )
                            rows.append({**trade, **addon})
                        rows.sort(key=lambda x: _ts(x["signal_time"]))
                        n = len(rows)
                        train_end, tune_end = int(n * 0.60), int(n * 0.80)
                        triggered = [x for x in rows if x["addon_triggered"]]
                        variants.append({
                            "variant": f"{stop_mode}_{confirmation_mode}_age{min_age}_threshold{int(threshold)}_fraction{fraction:g}",
                            "stop_mode": stop_mode,
                            "confirmation_mode": confirmation_mode,
                            "min_age_bars": min_age,
                            "threshold_bps": threshold,
                            "fraction_of_initial_notional": fraction,
                            "full": stats(rows),
                            "train": stats(rows[:train_end]),
                            "tune": stats(rows[train_end:tune_end]),
                            "lockbox": stats(rows[tune_end:]),
                            "shared_risk_cap_5pct": {
                                "full": risk_capped(rows),
                                "train": risk_capped(rows[:train_end]),
                                "tune": risk_capped(rows[train_end:tune_end]),
                                "lockbox": risk_capped(rows[tune_end:]),
                                "normalization": "per-trade combined return divided by 1 + incremental add-on stop risk / add-on stop distance",
                                "approx_stop_risk_multiple_vs_base": float(np.median([x.get("risk_multiple_vs_base", 1.0) for x in rows])) if rows else 1.0,
                                "max_stop_risk_multiple_vs_base": float(np.max([x.get("risk_multiple_vs_base", 1.0) for x in rows])) if rows else 1.0,
                            },
                            "addon_trigger_count": int(len(triggered)),
                            "addon_trigger_rate_pct": 100.0 * len(triggered) / len(rows) if rows else None,
                            "addon_contribution_bps": float(sum(float(x["addon_contribution_bps"]) for x in rows)),
                            "addon_positive_legs": int(sum(float(x.get("addon_net_return_bps", 0.0)) > 0 for x in triggered)),
                            "addon_negative_legs": int(sum(float(x.get("addon_net_return_bps", 0.0)) < 0 for x in triggered)),
                            "selection_note": "rank/display only; no promotion; train+tune ranking must be followed by untouched lockbox",
                        })
    return variants


def run(*, save_path: Path = DEFAULT_SAVE, csv_path: Path = DEFAULT_CSV, path_csv_path: Path = DEFAULT_PATH_CSV, addon_csv_path: Path = DEFAULT_ADDON_CSV, phase1: bool = False) -> dict[str, Any]:
    # CLI callers commonly pass workspace-relative paths.  Normalize them
    # before emitting lineage paths with ``relative_to(ROOT)``.
    save_path = Path(save_path).resolve()
    csv_path = Path(csv_path).resolve()
    path_csv_path = Path(path_csv_path).resolve()
    addon_csv_path = Path(addon_csv_path).resolve()
    trades, frames, diagnostics = _build_trade_rows()
    path_rows = _path_rows(trades, frames)
    addon_variants = _addon_grid(trades, frames, phase1=phase1)
    addon_rows: list[dict[str, Any]] = []
    # Materialise only the best displayed train+tune variant for detailed CSV;
    # all predeclared variants remain in the JSON grid.  This keeps exports inspectable.
    ranked = sorted(addon_variants, key=lambda x: (x["train"]["net_return_bps"] + x["tune"]["net_return_bps"], x["lockbox"]["net_return_bps"]), reverse=True)
    risk_ranked = sorted(addon_variants, key=lambda x: (x["shared_risk_cap_5pct"]["train"]["net_return_bps"] + x["shared_risk_cap_5pct"]["tune"]["net_return_bps"], x["shared_risk_cap_5pct"]["lockbox"]["net_return_bps"]), reverse=True)
    best_name = ranked[0]["variant"] if ranked else None
    if best_name:
        target = next(x for x in addon_variants if x["variant"] == best_name)
        for trade in trades:
            addon = _addon_for_trade(
                trade,
                frames[str(trade["symbol"])],
                min_age=int(target["min_age_bars"]),
                threshold_bps=float(target["threshold_bps"]),
                fraction=float(target["fraction_of_initial_notional"]),
                stop_mode=str(target["stop_mode"]),
                confirmation_mode=str(target["confirmation_mode"]),
            )
            addon_rows.append({**trade, **addon, "selected_for_display": True})
    if trades:
        pd.DataFrame(trades).to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    if path_rows:
        pd.DataFrame(path_rows).to_csv(path_csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    if addon_rows:
        pd.DataFrame(addon_rows).to_csv(addon_csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    values = [float(row["net_return_bps"]) for row in trades]
    by_reason: dict[str, dict[str, Any]] = {}
    for reason in sorted({str(row["exit_reason"]) for row in trades}):
        subset = [row for row in trades if str(row["exit_reason"]) == reason]
        by_reason[reason] = {
            "count": len(subset),
            "summary": _summary([float(row["net_return_bps"]) for row in subset]),
            "median_mfe_bps": float(np.nanmedian([row["mfe_bps_from_high"] for row in subset])) if subset else None,
            "median_mae_bps": float(np.nanmedian([row["mae_bps_from_low"] for row in subset])) if subset else None,
            "median_giveback_bps": float(np.nanmedian([row["mfe_to_realised_giveback_bps"] for row in subset])) if subset else None,
        }
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_50K_LIFECYCLE_ADDON_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "combo_report": str(COMBO_DEFAULT.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": FROZEN_EXTENSION_MIX,
            "core_reference_report": str(CORE_REFERENCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "core_stop_bps": None,
            "addon_stop_bps": ADDON_STOP_BPS,
            "loss_overlay": LOSS_OVERLAY.__dict__,
            "accepted_trade_count": len(trades),
            "skipped_by_overlay": int(diagnostics.get("skipped_trades", 0)),
        },
        "return_semantics": {
            "mfe_bps_from_high": "maximum intrabar high return from entry; favourable excursion, not realised PnL",
            "mae_bps_from_low": "minimum intrabar low return from entry; adverse excursion",
            "realised_gross_bps": "exit price versus entry before fees/slippage",
            "realised_net_bps": "realised gross minus declared fees and slippage",
            "mfe_to_realised_giveback_bps": "MFE minus realised gross; positive value is unrealised upside given back",
            "wallet_pnl": "not computed here; requires risk-contract sizing and overlap-aware equity replay",
        },
        "contract": {
            "entry": "frozen row entry_index/open",
            "exit": "first low hard-stop breach at adverse open/stop, otherwise scheduled close",
            "core_stop_bps": None,
            "addon_stop_bps": ADDON_STOP_BPS,
            "addon": "one fractional leg, closed trigger bar then next-bar open, own same-distance hard stop, same scheduled deadline",
            "future_path_used_for_addon_trigger": False,
        },
        "summary": _summary(values),
        "exit_reason_analysis": by_reason,
        "winner_path": {
            "count": sum(row["label"] == "WIN" for row in trades),
            "median_mfe_bps": float(np.nanmedian([row["mfe_bps_from_high"] for row in trades if row["label"] == "WIN"])) if any(row["label"] == "WIN" for row in trades) else None,
            "median_realised_net_bps": float(np.median([row["net_return_bps"] for row in trades if row["label"] == "WIN"])) if any(row["label"] == "WIN" for row in trades) else None,
            "median_giveback_bps": float(np.nanmedian([row["mfe_to_realised_giveback_bps"] for row in trades if row["label"] == "WIN"])) if any(row["label"] == "WIN" for row in trades) else None,
        },
        "loser_path": {
            "count": sum(row["label"] == "LOSS" for row in trades),
            "median_mfe_bps": float(np.nanmedian([row["mfe_bps_from_high"] for row in trades if row["label"] == "LOSS"])) if any(row["label"] == "LOSS" for row in trades) else None,
            "median_realised_net_bps": float(np.median([row["net_return_bps"] for row in trades if row["label"] == "LOSS"])) if any(row["label"] == "LOSS" for row in trades) else None,
            "median_giveback_bps": float(np.nanmedian([row["mfe_to_realised_giveback_bps"] for row in trades if row["label"] == "LOSS"])) if any(row["label"] == "LOSS" for row in trades) else None,
        },
        "addon_grid": {
            "variants": addon_variants,
            "phase": "phase1_protected_entry_flow_context" if phase1 else "full_predeclared_grid",
            "display_ranked_best": best_name,
            "risk_cap_ranked_best": risk_ranked[0]["variant"] if risk_ranked else None,
            "baseline_for_risk_cap": _summary([float(row["net_return_bps"]) for row in trades]),
            "selection_is_not_promotion": True,
            "risk_warning": "fractional add-on increases exposure; any production rule must enforce a shared wallet/symbol risk cap and liquidation-buffer check",
        },
        "csv_path": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "path_csv_path": str(path_csv_path.relative_to(ROOT)).replace("\\", "/"),
        "addon_csv_path": str(addon_csv_path.relative_to(ROOT)).replace("\\", "/"),
        "lineage": {"path_rows": len(path_rows), "trade_rows": len(trades), "core_replay": "frozen event ledger with 48h loss overlay; no core hard-stop substitution", "addon_replay": "first-low breach; adverse gap fills at bar open"},
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # Persist a compact checkpoint before hashing.  A long exploratory replay
    # must not leave only CSVs behind if the final hash/write step is
    # interrupted; the checkpoint is explicitly marked incomplete and is
    # never promotion/shadow input.
    checkpoint = dict(report)
    checkpoint["report_hash"] = None
    checkpoint["report_write_status"] = "CHECKPOINT"
    save_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    report["report_hash"] = canonical_hash(report)
    report_text = json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n"
    save_path.write_text(report_text, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--path-csv", default=str(DEFAULT_PATH_CSV))
    parser.add_argument("--addon-csv", default=str(DEFAULT_ADDON_CSV))
    parser.add_argument("--phase1", action="store_true", help="run the small first-pass grid before expanding the full matrix")
    args = parser.parse_args()
    report = run(save_path=Path(args.save), csv_path=Path(args.csv), path_csv_path=Path(args.path_csv), addon_csv_path=Path(args.addon_csv), phase1=bool(args.phase1))
    risk_best = report["addon_grid"]["risk_cap_ranked_best"]
    risk_item = next((item for item in report["addon_grid"]["variants"] if item["variant"] == risk_best), None)
    print(json.dumps({
        "summary": report["summary"],
        "exit_reason_analysis": report["exit_reason_analysis"],
        "winner_path": report["winner_path"],
        "loser_path": report["loser_path"],
        "display_ranked_best": report["addon_grid"]["display_ranked_best"],
        "risk_cap_ranked_best": risk_best,
        "risk_cap_ranked_best_full": risk_item["shared_risk_cap_5pct"]["full"] if risk_item else None,
        "csv": report["csv_path"],
        "path_csv": report["path_csv_path"],
    }, ensure_ascii=False, indent=2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
