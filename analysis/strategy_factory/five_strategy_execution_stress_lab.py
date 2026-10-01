# -*- coding: utf-8 -*-
"""Immutable economic stress and portfolio replay for five frozen strategies.

The lab never regenerates signals and never promotes live execution.  It takes
the five canonical ledgers as immutable inputs, applies explicit fee/funding/
slippage scenarios, and writes one content-addressed evidence directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.economic_optimization_lab import (  # noqa: E402
    _attach_funding,
    _funding_lookup,
    _load_candidate_ledger,
    _metrics,
)

VERSION = "five_strategy_execution_stress_lab_v4_audit_provisional"
DEFAULT_PROFILE = ROOT / "analysis/strategy_factory/optimization_profiles/five_strategy_execution_stress_v2.json"
DEFAULT_OUTPUT_ROOT = ROOT / "analysis/reports/execution_stress"
SYMBOLS = ("BTC", "ETH", "SOL")


def _canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_profile(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "five_strategy_execution_stress_profile_v2":
        raise ValueError("invalid execution stress profile")
    if payload.get("research_only") is not True or payload.get("live_promotion") is not False:
        raise ValueError("execution stress profile must remain research-only")
    return payload


def _read_dotenv() -> dict[str, str]:
    path = ROOT / ".env"
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _account_fees() -> dict[str, dict[str, float]]:
    """Fetch read-only account commission rates; never return credentials."""
    import ccxt  # imported only for an explicitly requested refresh

    env = {**_read_dotenv(), **os.environ}
    api_key = env.get("BINANCE_API_KEY") or env.get("BINANCE_FUTURES_API_KEY")
    secret = env.get("BINANCE_API_SECRET") or env.get("BINANCE_SECRET_KEY")
    if not api_key or not secret:
        raise RuntimeError("Binance read-only credentials are unavailable")
    exchange = ccxt.binanceusdm({
        "apiKey": api_key,
        "secret": secret,
        "enableRateLimit": True,
        "options": {"adjustForTimeDifference": True, "recvWindow": 10_000},
    })
    exchange.load_time_difference()
    output: dict[str, dict[str, float]] = {}
    for symbol in SYMBOLS:
        market = f"{symbol}/USDT:USDT"
        fee = exchange.fetch_trading_fee(market)
        output[symbol] = {"maker_bps": float(fee["maker"]) * 10000.0, "taker_bps": float(fee["taker"]) * 10000.0}
    return output


def build_execution_cost_snapshot(profile: Mapping[str, Any], *, refresh_account_fees: bool = False) -> dict[str, Any]:
    fallback = profile["fallback_fees_bps"]
    source = "FALLBACK_CONSERVATIVE"
    warning = None
    fees = {symbol: {"maker_bps": float(fallback["maker"]), "taker_bps": float(fallback["taker"])} for symbol in SYMBOLS}
    if refresh_account_fees:
        try:
            fees = _account_fees()
            source = "BINANCE_ACCOUNT_API"
        except Exception as exc:  # fail conservative, never fail cheap
            warning = f"account_fee_refresh_failed:{type(exc).__name__}"
    precision = {
        "BTC": {"price_tick": 0.1, "quantity_step": 0.001, "min_notional_usdt": 5.0},
        "ETH": {"price_tick": 0.01, "quantity_step": 0.001, "min_notional_usdt": 5.0},
        "SOL": {"price_tick": 0.001, "quantity_step": 0.01, "min_notional_usdt": 5.0},
    }
    stable = {
        "schema_version": "execution_cost_snapshot_v1",
        "source": source,
        "fees": fees,
        "precision": precision,
        "fee_snapshot_ttl_hours": int(profile["fee_snapshot_ttl_hours"]),
        "slippage_calibration_id": "causal_5m_range_participation_v1",
        "fallback_used": source != "BINANCE_ACCOUNT_API",
        "warning": warning,
    }
    stable["snapshot_hash"] = _canonical_hash(stable)
    stable["snapshot_id"] = "ecs_" + stable["snapshot_hash"][:16]
    # Daily snapshots are deterministic inside their declared TTL window.
    generated = pd.Timestamp.now(tz="UTC").floor("D")
    stable["generated_at"] = generated.isoformat()
    stable["expires_at"] = (generated + pd.Timedelta(hours=int(profile["fee_snapshot_ttl_hours"]))).isoformat()
    return stable


@dataclass(frozen=True)
class FiveMinuteContext:
    frame: pd.DataFrame
    lineage: dict[str, Any]


def _load_5m(symbol: str) -> FiveMinuteContext:
    path = ROOT / "data/historical" / f"{symbol}USDT_5m.parquet"
    columns = ["timestamp", "open", "high", "low", "close", "quote_volume"]
    frame = pd.read_parquet(path, columns=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    for col in columns[1:]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "open", "high", "low", "close"]).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    previous_close = frame["close"].shift(1)
    true_range = pd.concat([(frame["high"] - frame["low"]), (frame["high"] - previous_close).abs(), (frame["low"] - previous_close).abs()], axis=1).max(axis=1)
    frame["atr14_bps"] = true_range.rolling(14, min_periods=3).mean() / frame["close"] * 10000.0
    frame["range_bps"] = (frame["high"] - frame["low"]) / frame["close"] * 10000.0
    frame = frame.set_index("timestamp")
    return FiveMinuteContext(frame, {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(path), "rows": int(len(frame)), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()})


def _prior_bar(context: pd.DataFrame, timestamp: pd.Timestamp, latency_bars: int) -> pd.Series | None:
    # At timestamp T only bars closed strictly before T are knowable.
    if latency_bars != 0:
        raise ValueError("Pass the actual decision timestamp; future bars cannot calibrate slippage")
    eligible = context.index.searchsorted(timestamp - pd.Timedelta(minutes=5), side="right") - 1
    if eligible < 0 or eligible >= len(context):
        return None
    return context.iloc[int(eligible)]


def _delayed_open(context: pd.DataFrame, timestamp: pd.Timestamp, latency_bars: int) -> tuple[pd.Timestamp, float] | None:
    if latency_bars <= 0:
        return None
    target = timestamp + pd.Timedelta(minutes=5 * latency_bars)
    index = int(context.index.searchsorted(target, side="left"))
    if index < 0 or index >= len(context) or context.index[index] != target:
        return None
    return pd.Timestamp(context.index[index]), float(context.iloc[index]["open"])


def _causal_slippage_bps(bar: pd.Series | None, notional_usd: float, *, percentile: str | None = None) -> float:
    if bar is None:
        return 12.5 if percentile == "p75" else 10.0
    atr = float(bar.get("atr14_bps", 0.0) or 0.0)
    range_bps = float(bar.get("range_bps", 0.0) or 0.0)
    quote_volume = max(float(bar.get("quote_volume", 0.0) or 0.0), 1.0)
    participation = max(float(notional_usd), 0.0) / quote_volume
    estimate = 1.0 + 0.08 * atr + 0.05 * range_bps + 2500.0 * participation
    if percentile == "p75":
        estimate *= 1.35
    return float(max(estimate, 1.0))


def _stored_slippage(row: Mapping[str, Any], leg: str, notional_usd: float, percentile: str | None = None) -> float:
    """Reprice causal slippage using the actual risk-sized notional."""
    values = {
        "atr14_bps": row.get(f"{leg}_atr14_bps"),
        "range_bps": row.get(f"{leg}_range_bps"),
        "quote_volume": row.get(f"{leg}_quote_volume"),
    }
    if any(value is None or not np.isfinite(float(value)) for value in values.values()):
        return float(row.get(f"{leg}_slippage_bps", 0.0) or 0.0)
    return _causal_slippage_bps(pd.Series(values), notional_usd, percentile=percentile)


def _protective_stop_path(
    context: pd.DataFrame,
    *,
    entry_time: pd.Timestamp,
    planned_exit_time: pd.Timestamp,
    entry_price: float,
    side: str,
    stop_bps: float,
) -> dict[str, Any]:
    """Replay a causal protective stop on the observed 5m path.

    The stop is evaluated from the entry bar onward.  A bar opening beyond the
    stop fills at that adverse open; otherwise the stop price is used.  No
    future value is consulted and a missing path is reported rather than
    silently treated as a non-hit.
    """

    start = pd.Timestamp(entry_time)
    end = pd.Timestamp(planned_exit_time)
    path = context.iloc[context.index.searchsorted(start):context.index.searchsorted(end, side="right")]
    expected = max(int((end - start) / pd.Timedelta(minutes=5)) + 1, 1)
    coverage = min(100.0, 100.0 * len(path) / expected)
    complete = bool(len(path) == expected and len(path) and path.index[0] == start and path.index[-1] == end and np.all((path.index[1:] - path.index[:-1]) == pd.Timedelta(minutes=5)))
    direction = 1.0 if str(side).upper() == "LONG" else -1.0
    stop_price = float(entry_price) * (1.0 - direction * float(stop_bps) / 10_000.0)
    best_bps = 0.0
    worst_bps = 0.0
    for stamp, bar in path.iterrows():
        high_return = direction * (float(bar["high"]) / float(entry_price) - 1.0) * 10_000.0
        low_return = direction * (float(bar["low"]) / float(entry_price) - 1.0) * 10_000.0
        opened = float(bar["open"])
        open_return = direction * (opened / float(entry_price) - 1.0) * 10_000.0
        best_bps = max(best_bps, open_return)
        worst_bps = min(worst_bps, open_return)
        if direction > 0 and opened <= stop_price:
            gap = max(0.0, (stop_price - opened) / float(entry_price) * 10_000.0)
            return {"hit": True, "time": pd.Timestamp(stamp), "price": opened, "reason": "PROTECTIVE_STOP_GAP", "gap_bps": gap, "path_coverage_pct": coverage, "path_complete": complete, "mfe_bps": best_bps, "mae_bps": min(worst_bps, -float(stop_bps) - gap)}
        if direction < 0 and opened >= stop_price:
            gap = max(0.0, (opened - stop_price) / float(entry_price) * 10_000.0)
            return {"hit": True, "time": pd.Timestamp(stamp), "price": opened, "reason": "PROTECTIVE_STOP_GAP", "gap_bps": gap, "path_coverage_pct": coverage, "path_complete": complete, "mfe_bps": best_bps, "mae_bps": min(worst_bps, -float(stop_bps) - gap)}
        touched = float(bar["low"]) <= stop_price if direction > 0 else float(bar["high"]) >= stop_price
        if touched:
            return {"hit": True, "time": pd.Timestamp(stamp), "price": stop_price, "reason": "PROTECTIVE_STOP", "gap_bps": 0.0, "path_coverage_pct": coverage, "path_complete": complete, "mfe_bps": best_bps, "mae_bps": min(worst_bps, -float(stop_bps))}
        # Extrema after a stop fill are no longer position exposure. OHLC
        # cannot prove that this candle's favorable extreme preceded the stop.
        best_bps = max(best_bps, high_return, low_return)
        worst_bps = min(worst_bps, high_return, low_return)
    return {"hit": False, "time": end, "price": None, "reason": "SOURCE_EXIT", "gap_bps": 0.0, "path_coverage_pct": coverage, "path_complete": complete, "mfe_bps": best_bps, "mae_bps": worst_bps}


def _interval_funding(
    funding: tuple[np.ndarray, np.ndarray] | None,
    *,
    entry_time: pd.Timestamp,
    exit_time: pd.Timestamp,
    side: str,
) -> tuple[float, bool]:
    if funding is None:
        return 0.0, False
    times, cumulative = funding
    if len(times) == 0:
        return 0.0, False
    entry = pd.Timestamp(entry_time).tz_convert("UTC").tz_localize(None).to_datetime64()
    exit_ = pd.Timestamp(exit_time).tz_convert("UTC").tz_localize(None).to_datetime64()
    left = int(np.searchsorted(times, entry, side="right"))
    right = int(np.searchsorted(times, exit_, side="right"))
    rate_sum = float(cumulative[right] - cumulative[left])
    side_sign = 1.0 if str(side).upper() == "LONG" else -1.0
    surrounding = times[max(0, left - 1):min(len(times), right + 1)]
    no_interior_gap = bool(np.all(np.diff(surrounding) <= np.timedelta64(8, "h")))
    return -side_sign * rate_sum * 10_000.0, bool(times[0] <= entry and times[-1] >= exit_ and no_interior_gap)


def _window_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    end = frame["exit_time"].max()
    start = frame["entry_time"].min()
    holdout_start = start + (end - start) * 0.70
    windows = {
        "full": frame,
        "recent_120d": frame[frame["exit_time"] >= end - pd.Timedelta(days=120)],
        "holdout_30pct": frame[frame["exit_time"] >= holdout_start],
    }
    return {key: _metrics(value, "net_return_bps") for key, value in windows.items()}


def _scenario_trade_rows(
    raw: pd.DataFrame,
    scenario: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    contexts: Mapping[str, FiveMinuteContext],
    *,
    stop_map: Mapping[str, float] | None = None,
    funding_tables: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    minimum_rt = float(scenario.get("minimum_round_trip_cost_bps", 0.0))
    partial = float(scenario.get("partial_fill_fraction", 1.0))
    if not 0 < partial <= 1:
        raise ValueError("partial fill fraction must be in (0, 1]")
    for _, trade in raw.iterrows():
        symbol = str(trade["symbol"])
        latency = int(scenario.get("latency_5m_bars", 0))
        delayed_entry = _delayed_open(contexts[symbol].frame, pd.Timestamp(trade["entry_time"]), latency)
        delayed_exit = _delayed_open(contexts[symbol].frame, pd.Timestamp(trade["exit_time"]), latency)
        if latency > 0 and (delayed_entry is None or delayed_exit is None):
            raise ValueError("NON_COMPARABLE: missing exact latency entry/exit candle")
        actual_entry_time = delayed_entry[0] if delayed_entry else pd.Timestamp(trade["entry_time"])
        actual_exit_time = delayed_exit[0] if delayed_exit else pd.Timestamp(trade["exit_time"])
        actual_entry_price = delayed_entry[1] if delayed_entry else float(trade["entry_price"])
        actual_exit_price = delayed_exit[1] if delayed_exit else float(trade["exit_price"])
        candidate_id = str(trade["candidate_id"])
        stop_bps = float((stop_map or {}).get(candidate_id, np.inf))
        stop_result = _protective_stop_path(
            contexts[symbol].frame,
            entry_time=actual_entry_time,
            planned_exit_time=actual_exit_time,
            entry_price=actual_entry_price,
            side=str(trade["side"]),
            stop_bps=stop_bps,
        ) if np.isfinite(stop_bps) and stop_bps > 0 else {"hit": False, "time": actual_exit_time, "price": None, "reason": "SOURCE_EXIT", "gap_bps": 0.0, "path_coverage_pct": 0.0, "path_complete": False, "mfe_bps": np.nan, "mae_bps": np.nan}
        if stop_result["hit"]:
            actual_exit_time = pd.Timestamp(stop_result["time"])
            actual_exit_price = float(stop_result["price"])
        entry_bar = exit_bar = None
        fee_side = 0.0 if scenario["fee_mode"] == "zero" else float(snapshot["fees"][symbol]["taker_bps"])
        if scenario["slippage_mode"] == "zero":
            entry_slip = exit_slip = 0.0
        else:
            mode = "p75" if scenario["slippage_mode"] == "p75" else None
            entry_bar = _prior_bar(contexts[symbol].frame, actual_entry_time, 0)
            exit_bar = _prior_bar(contexts[symbol].frame, actual_exit_time, 0)
            entry_slip = _causal_slippage_bps(entry_bar, 100.0, percentile=mode)
            exit_slip = _causal_slippage_bps(exit_bar, 100.0 * partial, percentile=mode)
        if scenario.get("funding") and funding_tables is not None:
            funding, funding_covered = _interval_funding(funding_tables.get(symbol), entry_time=actual_entry_time, exit_time=actual_exit_time, side=str(trade["side"]))
        else:
            funding = float(trade.get("funding_pnl_bps", 0.0) or 0.0) if scenario.get("funding") else 0.0
            funding_covered = bool(trade.get("funding_covered", False)) if scenario.get("funding") else True
        if scenario.get("funding_mode") == "adverse_p95":
            funding = -max(abs(funding), 5.0)
        exit_fee = fee_side * actual_exit_price / actual_entry_price
        execution = fee_side + exit_fee + entry_slip + exit_slip
        stress_extra = max(0.0, minimum_rt - execution)
        if (latency > 0 and delayed_entry and delayed_exit) or stop_result["hit"]:
            direction = 1.0 if str(trade["side"]).upper() == "LONG" else -1.0
            gross = direction * (actual_exit_price / actual_entry_price - 1.0) * 10000.0
        else:
            gross = float(trade["gross_return_bps"])
        # Returns/costs share one basis: actual filled entry notional. Partial
        # fill scales quantity in portfolio replay, never just gross profit.
        net = gross - execution - stress_extra + funding
        rows.append({
            "candidate_id": candidate_id, "scenario_id": scenario["id"], "symbol": symbol,
            "side": trade["side"], "signal_time": trade.get("signal_time"), "planned_entry_time": trade["entry_time"],
            "actual_entry_time": actual_entry_time,
            "planned_exit_time": trade["exit_time"], "actual_exit_time": actual_exit_time, "entry_price": actual_entry_price, "exit_price": actual_exit_price,
            "order_profile": "TAKER_ENTRY_TAKER_EXIT", "maker_status": "NOT_APPLICABLE", "fill_fraction": partial,
            "entry_fee_bps": fee_side, "exit_fee_bps": exit_fee, "entry_slippage_bps": entry_slip,
            "exit_slippage_bps": exit_slip, "spread_cost_bps": 0.0, "funding_pnl_bps": funding,
            "return_basis": "filled_entry_notional",
            "entry_atr14_bps": float(entry_bar.get("atr14_bps", np.nan)) if entry_bar is not None else np.nan,
            "entry_range_bps": float(entry_bar.get("range_bps", np.nan)) if entry_bar is not None else np.nan,
            "entry_quote_volume": float(entry_bar.get("quote_volume", np.nan)) if entry_bar is not None else np.nan,
            "exit_atr14_bps": float(exit_bar.get("atr14_bps", np.nan)) if exit_bar is not None else np.nan,
            "exit_range_bps": float(exit_bar.get("range_bps", np.nan)) if exit_bar is not None else np.nan,
            "exit_quote_volume": float(exit_bar.get("quote_volume", np.nan)) if exit_bar is not None else np.nan,
            "minimum_round_trip_cost_bps": minimum_rt,
            "protective_stop_bps": stop_bps, "stop_triggered": bool(stop_result["hit"]),
            "exit_reason": stop_result["reason"], "stop_gap_cost_bps": float(stop_result["gap_bps"]),
            "path_coverage_pct": float(stop_result["path_coverage_pct"]), "path_complete": bool(stop_result["path_complete"]),
            "mfe_bps": float(stop_result["mfe_bps"]), "mae_bps": float(stop_result["mae_bps"]),
            "quantity_step": float(snapshot["precision"][symbol]["quantity_step"]),
            "min_notional_usdt": float(snapshot["precision"][symbol]["min_notional_usdt"]),
            "stress_extra_bps": stress_extra, "gross_return_bps": gross,
            "net_return_bps": net, "funding_covered": funding_covered,
            "skip_reason": None, "failure_reason": None,
        })
    return pd.DataFrame(rows)


def _profit_factor(values: pd.Series) -> float | None:
    wins = float(values[values > 0].sum())
    losses = abs(float(values[values < 0].sum()))
    return wins / losses if losses else None


def _compound_candidate(frame: pd.DataFrame, wallet: float, risk_pct: float, leverage: float, stop_bps: float, utilization: float) -> dict[str, Any]:
    equity = float(wallet)
    peak = equity
    max_dd = 0.0
    for value in frame.sort_values("actual_exit_time")["net_return_bps"].astype(float):
        risk_distance = stop_bps / 10000.0 + max(0.004, abs(value) * 0.0)
        multiple = min(float(leverage) * utilization, (risk_pct / 100.0) / risk_distance)
        equity = max(0.0, equity * (1.0 + multiple * value / 10000.0))
        peak = max(peak, equity)
        max_dd = max(max_dd, 100.0 * (peak - equity) / peak if peak else 100.0)
    return {"initial_equity_usd": wallet, "final_equity_usd": equity, "return_pct": (equity / wallet - 1.0) * 100.0, "max_drawdown_pct": max_dd, "ruin": equity <= 0.0}


def _risk_pareto(profile: Mapping[str, Any], ledgers: pd.DataFrame) -> pd.DataFrame:
    stop_map = {str(key): float(value) for key, value in profile["protective_stop_bps_by_candidate"].items()}
    rows = []
    sample = ledgers[ledgers["scenario_id"] == "S3_HOSTILE_100"]
    for candidate_id, trades in sample.groupby("candidate_id", sort=True):
        for wallet in profile["wallets_usd"]:
            for risk in profile["risk_grid_pct"]:
                for leverage in profile["leverage_grid"]:
                    # Individual sleeves still overlap across symbols. Do not
                    # compound all exits as if each used the full free wallet.
                    result = _portfolio_replay(trades, {**profile, "primary_wallet_usd": float(wallet)}, risk_pct=float(risk), leverage=float(leverage), global_cap_pct=max(map(float, profile["global_risk_caps_pct"])))
                    result.pop("_daily_return_fractions", None)
                    rows.append({"candidate_id": candidate_id, "scenario_id": "S3_HOSTILE_100", "wallet_usd": wallet, **result})
    return pd.DataFrame(rows)


def _portfolio_replay(frame: pd.DataFrame, profile: Mapping[str, Any], *, risk_pct: float, leverage: float, global_cap_pct: float) -> dict[str, Any]:
    """Chronological compound replay with sleeve/symbol and aggregate caps."""
    stops = {str(key): float(value) for key, value in profile["protective_stop_bps_by_candidate"].items()}
    events = frame.sort_values(["actual_entry_time", "candidate_id", "symbol"], kind="stable").to_dict("records")
    equity = float(profile["primary_wallet_usd"])
    peak = equity
    max_dd = 0.0
    open_positions: list[dict[str, Any]] = []
    realized: list[dict[str, Any]] = []
    max_margin_utilization_pct = 0.0
    closed = skipped = liquidation_events = 0
    skip_reasons: dict[str, int] = {}

    def reject(reason: str) -> None:
        nonlocal skipped
        skipped += 1
        skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

    for trade in events:
        now = pd.Timestamp(trade["actual_entry_time"])
        due = sorted((p for p in open_positions if pd.Timestamp(p["exit_time"]) <= now), key=lambda p: pd.Timestamp(p["exit_time"]))
        for position in due:
            equity_before = equity
            equity = max(0.0, equity + float(position["pnl_usd"]))
            realized.append({"time": pd.Timestamp(position["exit_time"]), "return_fraction": float(position["pnl_usd"]) / equity_before if equity_before > 0 else -1.0})
            open_positions.remove(position)
            closed += 1
            peak = max(peak, equity)
            max_dd = max(max_dd, 100.0 * (peak - equity) / peak if peak else 100.0)
        candidate_id, symbol, side = str(trade["candidate_id"]), str(trade["symbol"]), str(trade["side"])
        if any(p["candidate_id"] == candidate_id and p["symbol"] == symbol for p in open_positions):
            reject("SLEEVE_SYMBOL_LOCK")
            continue
        stop_fraction = stops[candidate_id] / 10000.0
        # Future exit-market slippage cannot participate in entry sizing.
        risk_distance = stop_fraction + max(40.0, float(trade.get("minimum_round_trip_cost_bps", 0.0)), 2.0 * float(trade["entry_fee_bps"]) + 2.0 * float(trade["entry_slippage_bps"])) / 10000.0
        requested_risk = equity * risk_pct / 100.0
        current_total = sum(p["risk_usd"] for p in open_positions)
        current_symbol = sum(p["risk_usd"] for p in open_positions if p["symbol"] == symbol)
        current_direction = sum(p["risk_usd"] for p in open_positions if p["side"] == side)
        room = min(
            equity * global_cap_pct / 100.0 - current_total,
            equity * float(profile["symbol_risk_cap_pct"]) / 100.0 - current_symbol,
            equity * float(profile["same_direction_risk_cap_pct"]) / 100.0 - current_direction,
            requested_risk,
        )
        if room <= 0:
            reject("AGGREGATE_RISK_CAP")
            continue
        reserved_margin = sum(float(p["margin_usd"]) for p in open_positions)
        available_margin = max(0.0, equity * float(profile["wallet_utilization_pct"]) / 100.0 - reserved_margin)
        fraction = float(trade.get("fill_fraction", 1.0))
        if not 0 < fraction <= 1:
            raise ValueError("invalid fill fraction")
        notional = min(room / risk_distance, available_margin * leverage) * fraction
        quantity_step = float(trade.get("quantity_step", 0.0) or 0.0)
        entry_price = float(trade.get("entry_price", 0.0) or 0.0)
        if quantity_step > 0 and entry_price > 0:
            quantity = np.floor((notional / entry_price) / quantity_step) * quantity_step
            notional = float(quantity * entry_price)
        minimum_notional = float(trade.get("min_notional_usdt", 5.0) or 5.0)
        if notional < minimum_notional:
            reject("MARGIN_CAP_OR_MIN_NOTIONAL")
            continue
        risk_usd = notional * risk_distance
        percentile = "p75" if str(trade.get("scenario_id")) == "S2_OPERATIONAL_P75" else None
        entry_slip = _stored_slippage(trade, "entry", notional, percentile=percentile)
        exit_slip = _stored_slippage(trade, "exit", notional, percentile=percentile)
        fee_cost = float(trade.get("entry_fee_bps", 0.0) or 0.0) + float(trade.get("exit_fee_bps", 0.0) or 0.0)
        minimum_rt = float(trade.get("minimum_round_trip_cost_bps", 0.0) or 0.0)
        stress_extra = max(0.0, minimum_rt - fee_cost - entry_slip - exit_slip)
        net_bps = float(trade["gross_return_bps"]) - fee_cost - entry_slip - exit_slip - stress_extra + float(trade.get("funding_pnl_bps", 0.0) or 0.0)
        margin_usd = notional / leverage
        maintenance = notional * float(profile.get("maintenance_margin_fraction", 0.005))
        mae_bps = float(trade.get("mae_bps", min(net_bps, 0.0)) or 0.0)
        worst_equity_loss = notional * max(-mae_bps, 0.0) / 10_000.0
        liquidated = worst_equity_loss >= max(margin_usd - maintenance, 0.0)
        if liquidated:
            liquidation_events += 1
        open_positions.append({"candidate_id": candidate_id, "symbol": symbol, "side": side, "exit_time": trade["actual_exit_time"], "risk_usd": risk_usd, "margin_usd": margin_usd, "pnl_usd": notional * net_bps / 10000.0, "worst_loss_usd": worst_equity_loss})
        max_margin_utilization_pct = max(max_margin_utilization_pct, 100.0 * sum(float(p["margin_usd"]) for p in open_positions) / equity if equity > 0 else 100.0)
        # Conservative open-risk mark: assume concurrently open trades can be
        # at their individually observed MAE together.  This cannot hide an
        # intratrade drawdown and is intentionally stricter than close-only DD.
        stressed_equity = max(0.0, equity - sum(float(p["worst_loss_usd"]) for p in open_positions))
        max_dd = max(max_dd, 100.0 * (peak - stressed_equity) / peak if peak else 100.0)
    for position in sorted(open_positions, key=lambda p: pd.Timestamp(p["exit_time"])):
        equity_before = equity
        equity = max(0.0, equity + float(position["pnl_usd"]))
        realized.append({"time": pd.Timestamp(position["exit_time"]), "return_fraction": float(position["pnl_usd"]) / equity_before if equity_before > 0 else -1.0})
        closed += 1
        peak = max(peak, equity)
        max_dd = max(max_dd, 100.0 * (peak - equity) / peak if peak else 100.0)
    daily_returns: list[float] = []
    if realized:
        realised_frame = pd.DataFrame(realized)
        realised_frame["day"] = pd.to_datetime(realised_frame["time"], utc=True).dt.floor("D")
        daily = realised_frame.groupby("day")["return_fraction"].apply(lambda x: float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0))
        calendar = pd.date_range(pd.Timestamp(events[0]["actual_entry_time"]).floor("D"), daily.index.max(), freq="D")
        daily_returns = daily.reindex(calendar, fill_value=0.0).tolist()
    return {"risk_pct": risk_pct, "leverage": leverage, "global_risk_cap_pct": global_cap_pct, "initial_equity_usd": float(profile["primary_wallet_usd"]), "final_equity_usd": equity, "return_pct": (equity / float(profile["primary_wallet_usd"]) - 1.0) * 100.0, "max_drawdown_pct": max_dd, "max_margin_utilization_pct": max_margin_utilization_pct, "closed_trades": closed, "skipped_trades": skipped, "skip_reasons": skip_reasons, "liquidation_events": liquidation_events, "dd_gate_pass": max_dd <= float(profile["max_equity_at_risk_drawdown_pct"]) and liquidation_events == 0, "ruin": equity <= 0.0 or liquidation_events > 0, "_daily_return_fractions": daily_returns}


def _bootstrap_daily_returns(values: list[float], paths: int, seed: int) -> dict[str, float | bool]:
    array = np.asarray(values, dtype=float)
    if not len(array) or paths < 1 or not np.isfinite(array).all() or np.any(array <= -1.0):
        return {"bootstrap_terminal_return_p05_pct": -100.0, "bootstrap_drawdown_p95_pct": 100.0, "bootstrap_gate_pass": False}
    # Keep the daily path INSIDE each calendar-week block. Multiplying the
    # whole week into a single return hides its intrablock drawdown.
    blocks = np.pad(array, (0, (-len(array)) % 7)).reshape(-1, 7)
    count = len(blocks)
    rng = np.random.default_rng(seed)
    terminals: list[np.ndarray] = []
    drawdowns: list[np.ndarray] = []
    for start in range(0, int(paths), 500):
        batch = min(500, int(paths) - start)
        sampled = blocks[rng.integers(0, count, size=(batch, count))].reshape(batch, -1)[:, :len(array)]
        curves = np.cumprod(1.0 + sampled, axis=1)
        curves = np.concatenate([np.ones((batch, 1)), curves], axis=1)
        peaks = np.maximum.accumulate(curves, axis=1)
        terminals.append((curves[:, -1] - 1.0) * 100.0)
        drawdowns.append(np.max((peaks - curves) / peaks, axis=1) * 100.0)
    terminal = np.concatenate(terminals)
    dd = np.concatenate(drawdowns)
    p05, p95 = float(np.percentile(terminal, 5)), float(np.percentile(dd, 95))
    return {"bootstrap_terminal_return_p05_pct": p05, "bootstrap_drawdown_p95_pct": p95, "bootstrap_gate_pass": bool(p05 > 0.0 and p95 <= 20.0)}


def _portfolio_matrix(profile: Mapping[str, Any], ledger: pd.DataFrame, *, bootstrap_paths: int) -> pd.DataFrame:
    sample = ledger[ledger["scenario_id"] == "S3_HOSTILE_100"]
    start = pd.to_datetime(sample["actual_entry_time"], utc=True).min()
    end = pd.to_datetime(sample["actual_exit_time"], utc=True).max()
    cutoff = start + (end - start) * 0.70
    train_sample = sample[pd.to_datetime(sample["actual_exit_time"], utc=True) < cutoff]
    holdout_sample = sample[pd.to_datetime(sample["actual_entry_time"], utc=True) >= cutoff]
    rows = []
    for risk in profile["risk_grid_pct"]:
        for leverage in profile["leverage_grid"]:
            for cap in profile["global_risk_caps_pct"]:
                result = _portfolio_replay(sample, profile, risk_pct=float(risk), leverage=float(leverage), global_cap_pct=float(cap))
                daily = result.pop("_daily_return_fractions")
                train = _portfolio_replay(train_sample, profile, risk_pct=float(risk), leverage=float(leverage), global_cap_pct=float(cap))
                holdout = _portfolio_replay(holdout_sample, profile, risk_pct=float(risk), leverage=float(leverage), global_cap_pct=float(cap))
                train_daily = train.pop("_daily_return_fractions")
                holdout.pop("_daily_return_fractions")
                # Common random numbers make portfolio configurations directly
                # comparable; identical economic paths must have identical
                # bootstrap percentiles regardless of their labels.
                result.update(_bootstrap_daily_returns(daily, bootstrap_paths, 20260904))
                train_bootstrap = _bootstrap_daily_returns(train_daily, bootstrap_paths, 20260904)
                result.update({
                    "train_return_pct": train["return_pct"], "train_max_drawdown_pct": train["max_drawdown_pct"],
                    "train_bootstrap_terminal_p05_pct": train_bootstrap["bootstrap_terminal_return_p05_pct"],
                    "train_bootstrap_drawdown_p95_pct": train_bootstrap["bootstrap_drawdown_p95_pct"],
                    "holdout_return_pct": holdout["return_pct"], "holdout_max_drawdown_pct": holdout["max_drawdown_pct"],
                    "holdout_trade_count": holdout["closed_trades"],
                    "selection_eligible": bool(
                        train["dd_gate_pass"]
                        and train_bootstrap["bootstrap_gate_pass"]
                        and int(train.get("liquidation_events", 0)) == 0
                    ),
                    "post_selection_validation_pass": bool(result["dd_gate_pass"] and result["bootstrap_gate_pass"] and holdout["dd_gate_pass"] and holdout["return_pct"] > 0.0),
                })
                result["candidate_id"] = "FIVE_STRATEGY_PORTFOLIO"
                result["scenario_id"] = "S3_HOSTILE_100"
                result["wallet_usd"] = float(profile["primary_wallet_usd"])
                rows.append(result)
    return pd.DataFrame(rows)


def _exit_attribution(profile: Mapping[str, Any]) -> dict[str, Any]:
    path = ROOT / "analysis/reports/five_strategy_profit_harvest_20260904.json"
    if not path.exists():
        return {"status": "NON_COMPARABLE", "reason": "profit_harvest_report_missing"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    output = {"source": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(path), "candidates": {}}
    gates = profile["gates"]
    for candidate_id, candidate in payload.get("candidates", {}).items():
        selected = candidate.get("selected") or {}
        metrics = selected.get("metrics") or {}
        saved = max(float(metrics.get("loser_improved_bps", 0.0)), 0.0)
        sacrificed = abs(min(float(metrics.get("winner_sacrificed_bps", 0.0)), 0.0))
        ratio = saved / sacrificed if sacrificed else (float("inf") if saved else 0.0)
        passed = bool(selected and float(metrics.get("holdout_exit_alpha_bps", 0.0)) > 0 and int(metrics.get("positive_alpha_folds", 0)) >= 5 and float(metrics.get("top1_positive_contribution_pct", 100.0)) <= float(gates["profit_exit_top1_contribution_max_pct"]) and float(metrics.get("top3_positive_contribution_pct", 100.0)) <= float(gates["profit_exit_top3_contribution_max_pct"]) and ratio >= float(gates["profit_exit_saved_to_sacrificed_min"]))
        output["candidates"][candidate_id] = {"policy": (selected.get("policy") or {}).get("name"), "trigger_count": metrics.get("trigger_count"), "net_exit_alpha_bps": metrics.get("exit_alpha_bps"), "holdout_exit_alpha_bps": metrics.get("holdout_exit_alpha_bps"), "positive_alpha_folds": metrics.get("positive_alpha_folds"), "loser_bps_saved": saved, "winner_bps_sacrificed": sacrificed, "saved_to_sacrificed_ratio": ratio, "top1_contribution_pct": metrics.get("top1_positive_contribution_pct"), "top3_contribution_pct": metrics.get("top3_positive_contribution_pct"), "status": "PASS" if passed else "RESEARCH_MORE"}
    output["status"] = "PASS" if len(output["candidates"]) == 5 and all(v["status"] == "PASS" for v in output["candidates"].values()) else "RESEARCH_MORE"
    return output


def _bootstrap(frame: pd.DataFrame, paths: int, seed: int = 20260904) -> dict[str, Any]:
    daily = frame.assign(day=pd.to_datetime(frame["actual_exit_time"], utc=True).dt.floor("D")).groupby("day")["net_return_bps"].sum().sort_index()
    if len(daily):
        daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0.0)
    blocks = [daily.iloc[i:i + 7].to_numpy(dtype=float) for i in range(0, len(daily), 7) if len(daily.iloc[i:i + 7])]
    if not blocks:
        return {"paths": 0, "terminal_bps_p05": None, "drawdown_bps_p95": None}
    rng = np.random.default_rng(seed)
    terminal, drawdowns = [], []
    target = len(daily)
    for _ in range(int(paths)):
        picked = []
        while sum(len(x) for x in picked) < target:
            picked.append(blocks[int(rng.integers(0, len(blocks)))])
        values = np.concatenate(picked)[:target]
        curve = np.concatenate(([0.0], np.cumsum(values)))
        terminal.append(float(curve[-1]))
        drawdowns.append(float(np.max(np.maximum.accumulate(curve) - curve)))
    return {"paths": int(paths), "block_days": 7, "terminal_bps_p05": float(np.percentile(terminal, 5)), "drawdown_bps_p95": float(np.percentile(drawdowns, 95))}


def run(profile_path: Path = DEFAULT_PROFILE, *, refresh_account_fees: bool = False, bootstrap_paths: int | None = None) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    profile = _read_profile(profile_path)
    economic_path = ROOT / profile["economic_profile"]
    economic = json.loads(economic_path.read_text(encoding="utf-8"))
    catalog_path = ROOT / profile["catalog"]
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    candidate_ids = [str(item["strategy_id"]) for item in catalog["strategies"]]
    if set(candidate_ids) != set(economic["candidate_ledgers"]):
        raise ValueError("five-strategy catalog/ledger mismatch")
    snapshot = build_execution_cost_snapshot(profile, refresh_account_fees=refresh_account_fees)
    contexts = {symbol: _load_5m(symbol) for symbol in SYMBOLS}
    funding_tables = {symbol: _funding_lookup(symbol)[:2] for symbol in SYMBOLS}
    stop_map = {str(key): float(value) for key, value in profile["protective_stop_bps_by_candidate"].items()}
    frames = []
    lineage: dict[str, Any] = {}
    for candidate_id in candidate_ids:
        raw, source = _load_candidate_ledger(candidate_id, economic["candidate_ledgers"][candidate_id])
        raw, funding_lineage = _attach_funding(raw)
        lineage[candidate_id] = {"ledger": source, "funding": funding_lineage}
        for scenario in profile["scenarios"]:
            frames.append(_scenario_trade_rows(raw, scenario, snapshot, contexts, stop_map=stop_map, funding_tables=funding_tables))
    ledger = pd.concat(frames, ignore_index=True)
    summaries: dict[str, Any] = {}
    for candidate_id in candidate_ids:
        summaries[candidate_id] = {"scenarios": {}}
        for scenario in profile["scenarios"]:
            sample = ledger[(ledger["candidate_id"] == candidate_id) & (ledger["scenario_id"] == scenario["id"])].copy()
            sample = sample.rename(columns={"actual_exit_time": "exit_time", "actual_entry_time": "entry_time"})
            metrics = _window_metrics(sample)
            coverage = 100.0 * float(sample["funding_covered"].mean()) if scenario.get("funding") else 100.0
            path_coverage = 100.0 * float(sample["path_complete"].mean())
            comparable = coverage >= float(profile["funding_min_coverage_pct"]) and path_coverage >= float(profile.get("path_coverage_min_pct", 99.0))
            hard_pass = (not scenario.get("hard_gate")) or (comparable and all(metrics[key]["net_return_bps"] > 0 for key in ("full", "recent_120d", "holdout_30pct")) and (metrics["full"]["profit_factor"] or 0.0) >= float(profile["gates"]["minimum_profit_factor"]))
            summaries[candidate_id]["scenarios"][scenario["id"]] = {"metrics": metrics, "funding_coverage_pct": coverage, "path_coverage_pct": path_coverage, "protective_stop_count": int(sample["stop_triggered"].sum()), "stop_gap_count": int(sample["exit_reason"].eq("PROTECTIVE_STOP_GAP").sum()), "status": "PASS" if hard_pass else ("NON_COMPARABLE" if not comparable else "FAIL")}
    paths = int(bootstrap_paths if bootstrap_paths is not None else profile["gates"]["bootstrap_paths"])
    risk = _risk_pareto(profile, ledger)
    portfolio = _portfolio_matrix(profile, ledger, bootstrap_paths=paths)
    risk = pd.concat([risk, portfolio], ignore_index=True, sort=False)
    exit_attribution = _exit_attribution(profile)
    s3 = ledger[ledger["scenario_id"] == "S3_HOSTILE_100"]
    bootstrap = _bootstrap(s3, paths)
    all_hard = all(all(data["scenarios"][scenario["id"]]["status"] == "PASS" for scenario in profile["scenarios"] if scenario.get("hard_gate")) for data in summaries.values())
    required_risk_ids = candidate_ids + ["FIVE_STRATEGY_PORTFOLIO"]
    risk_pass = bool(risk[(risk["wallet_usd"] == float(profile["primary_wallet_usd"])) & risk["dd_gate_pass"]].groupby("candidate_id").size().reindex(required_risk_ids, fill_value=0).gt(0).all())
    eligible_portfolio = portfolio[portfolio["selection_eligible"]].sort_values(["train_bootstrap_terminal_p05_pct", "train_max_drawdown_pct", "leverage", "risk_pct", "global_risk_cap_pct"], ascending=[False, True, True, True, True])
    selected_train = eligible_portfolio.iloc[0].to_dict() if len(eligible_portfolio) else None
    bootstrap_pass = bool(selected_train and selected_train.get("post_selection_validation_pass"))
    portfolio_best = selected_train if bootstrap_pass else None
    # Simultaneous-MAE stress and close-only bootstrap are not synchronous
    # mark-to-market validation. Never advertise economic readiness yet.
    decision = "RESEARCH_MORE"
    report = {"schema_version": VERSION, "research_only": True, "live_promotion": False, "decision": decision, "candidate_count": len(candidate_ids), "candidates": summaries, "exit_attribution": exit_attribution, "portfolio_best_under_20pct_dd": portfolio_best, "portfolio_block_bootstrap": bootstrap, "risk_gate_pass": risk_pass, "hard_scenario_gate_pass": all_hard, "bootstrap_gate_pass": bootstrap_pass, "fee_snapshot_id": snapshot["snapshot_id"], "maker_status": "RESEARCH_ONLY_TELEMETRY_REQUIRED", "warnings": [snapshot["warning"]] if snapshot.get("warning") else []}
    report["audit_blockers"] = ["synchronous_5m_mark_to_market_not_validated", "maintenance_tiers_and_partial_cancel_reconciliation_not_validated", "frozen_ledgers_require_purged_signal_evidence", "real_rolling_refit_and_independent_signal_implementation_missing", "adverse_p95_funding_is_proxy_not_calibrated_percentile", "legacy_exit_timestamp_semantics_require_normalization"]
    report["selected_train_profile"] = selected_train
    report["drawdown_method"] = "simultaneous_individual_mae_stress_not_mark_to_market"
    report["bootstrap_method"] = "realized_daily_calendar_week_blocks_not_full_portfolio_resimulation"
    manifest_inputs = {"version": VERSION, "code_sha256": _sha256(Path(__file__)), "profile_sha256": _sha256(profile_path), "economic_profile_sha256": _sha256(economic_path), "catalog_sha256": _sha256(catalog_path), "cost_snapshot_hash": snapshot["snapshot_hash"], "bootstrap_paths": paths, "candidate_lineage": lineage, "five_minute_lineage": {key: value.lineage for key, value in contexts.items()}}
    manifest = {"schema_version": "execution_stress_manifest_v1", "run_id": "execution_stress_" + _canonical_hash(manifest_inputs)[:16], "inputs": manifest_inputs, "row_count": int(len(ledger)), "time_range": {"start": pd.to_datetime(ledger["planned_entry_time"], utc=True).min().isoformat(), "end": pd.to_datetime(ledger["planned_exit_time"], utc=True).max().isoformat()}, "artifacts": {}}
    return report, snapshot, ledger, risk, manifest


def write_run(report: dict[str, Any], snapshot: dict[str, Any], ledger: pd.DataFrame, risk: pd.DataFrame, manifest: dict[str, Any], output_root: Path = DEFAULT_OUTPUT_ROOT) -> Path:
    target = output_root / manifest["run_id"]
    content_hash = _canonical_hash({"report": report, "snapshot_hash": snapshot.get("snapshot_hash"), "ledger": ledger.to_json(date_format="iso"), "risk": risk.to_json(date_format="iso")})
    if target.exists():
        existing_path = target / "manifest.json"
        if not existing_path.is_file():
            raise FileExistsError(f"Incomplete immutable run exists: {target}")
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        if existing.get("decision_content_hash") != content_hash or (target / "INVALIDATED.json").exists():
            raise FileExistsError(f"Refusing to overwrite differing/invalidated immutable run: {target}")
        for artifact in (existing.get("artifacts") or {}).values():
            artifact_path = ROOT / artifact["path"]
            if not artifact_path.is_file() or _sha256(artifact_path) != artifact["sha256"]:
                raise ValueError(f"Existing run artifact corrupted: {artifact_path}")
        return target
    target.mkdir(parents=True, exist_ok=False)
    manifest["decision_content_hash"] = content_hash
    candidate_summary = target / "candidate_summary.json"
    cost_snapshot = target / "execution_cost_snapshot.json"
    portfolio_summary = target / "portfolio_summary.json"
    trades_path = target / "scenario_trades.parquet"
    risk_path = target / "risk_pareto.parquet"
    maker_path = target / "maker_research.json"
    gate_path = target / "gate_audit.json"
    shadow_profile_path = target / "shadow_economic_profile.json"
    candidate_summary.write_text(json.dumps({"candidates": report["candidates"]}, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    cost_snapshot.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    portfolio_summary.write_text(json.dumps({key: value for key, value in report.items() if key != "candidates"}, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    ledger.to_parquet(trades_path, index=False)
    risk.to_parquet(risk_path, index=False)
    maker_path.write_text(json.dumps({"status": report["maker_status"], "selection": None, "reason": "historical_5m_touch_cannot_prove_queue_or_full_fill"}, indent=2) + "\n", encoding="utf-8")
    gate_path.write_text(json.dumps({"decision": report["decision"], "hard_scenario_gate_pass": report["hard_scenario_gate_pass"], "risk_gate_pass": report["risk_gate_pass"], "bootstrap_gate_pass": report["bootstrap_gate_pass"], "live_eligibility": "BLOCKED"}, indent=2) + "\n", encoding="utf-8")
    selected = report.get("portfolio_best_under_20pct_dd")
    economic_profile = {
        "schema_version": "shadow_economic_profile_v1",
        "status": "SHADOW_ECONOMIC_READY" if report["decision"] == "SHADOW_ECONOMIC_READY" and selected else "BLOCKED",
        "research_only": True,
        "live_execution_enabled": False,
        "source_run_id": manifest["run_id"],
        "cost_snapshot_id": snapshot["snapshot_id"],
        "order_profile": "TAKER_ENTRY_TAKER_EXIT",
        "risk_budget_pct": float(selected["risk_pct"]) / 100.0 if selected else None,
        "leverage_cap": float(selected["leverage"]) if selected else None,
        "global_open_risk_cap_pct": float(selected["global_risk_cap_pct"]) / 100.0 if selected else None,
        "symbol_open_risk_cap_pct": 0.10,
        "same_direction_open_risk_cap_pct": 0.15,
        "wallet_utilization_pct": 0.85,
        "max_equity_at_risk_drawdown_pct": 0.20,
        "selection_basis": "train_only_selection_then_previously_inspected_holdout_validation",
        "maker_execution": "DISABLED_PENDING_SHADOW_TELEMETRY",
    }
    economic_profile["profile_hash"] = _canonical_hash(economic_profile)
    shadow_profile_path.write_text(json.dumps(economic_profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    artifacts = [candidate_summary, cost_snapshot, portfolio_summary, trades_path, risk_path, maker_path, gate_path, shadow_profile_path]
    manifest["artifacts"] = {path.name: {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(path), "bytes": path.stat().st_size} for path in artifacts}
    manifest["manifest_hash"] = _canonical_hash({key: value for key, value in manifest.items() if key != "manifest_hash"})
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--refresh-account-fees", action="store_true")
    parser.add_argument("--bootstrap-paths", type=int)
    args = parser.parse_args()
    result = run(Path(args.profile).resolve(), refresh_account_fees=args.refresh_account_fees, bootstrap_paths=args.bootstrap_paths)
    target = write_run(*result, output_root=Path(args.output_root).resolve())
    print(json.dumps({"run_id": result[-1]["run_id"], "decision": result[0]["decision"], "output": str(target)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
