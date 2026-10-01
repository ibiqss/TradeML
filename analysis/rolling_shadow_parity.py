# -*- coding: utf-8 -*-
"""Rolling canonical parity for closed shadow-paper trades.

The immutable research ledger ends at its research ``as_of`` date, so a new
forward trade cannot have an exact row there.  This module rebuilds that row
from the signal's immutable input snapshot, the bundle execution profile and
subsequent public closed klines.  It never changes a trade or promotes a
strategy; it only stores a comparable parity observation.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pandas as pd

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash, write_json_atomic
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events
from live_trading.strategies import RegimeShadowCandidateStrategy, normalize_binance_symbol


SCHEMA_VERSION = "rolling_shadow_parity_v1"
BINANCE_FUTURES_KLINES = "https://fapi.binance.com/fapi/v1/klines"


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _timeframe_delta(timeframe: str) -> pd.Timedelta:
    value = str(timeframe).lower().strip()
    mapping = {
        "1m": pd.Timedelta(minutes=1),
        "5m": pd.Timedelta(minutes=5),
        "15m": pd.Timedelta(minutes=15),
        "30m": pd.Timedelta(minutes=30),
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1),
    }
    if value not in mapping:
        raise ValueError(f"unsupported timeframe: {timeframe}")
    return mapping[value]


def frame_from_snapshot(payload: dict[str, Any]) -> pd.DataFrame:
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("snapshot_rows_missing")
    frame = pd.DataFrame(rows)
    if "timestamp" not in frame.columns:
        raise ValueError("snapshot_timestamp_missing")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    return frame[~frame.index.duplicated(keep="last")]


def fetch_binance_klines(
    symbol: str,
    timeframe: str,
    start: pd.Timestamp,
    bars: int,
    *,
    timeout: int = 20,
) -> pd.DataFrame:
    """Fetch public USD-M klines without API keys or private account calls."""

    requested = max(1, int(bars))
    cursor = _utc(start)
    collected: list[list[Any]] = []
    while len(collected) < requested:
        limit = min(1500, requested - len(collected))
        query = urllib.parse.urlencode(
            {
                "symbol": normalize_binance_symbol(symbol),
                "interval": str(timeframe).lower(),
                "startTime": int(cursor.timestamp() * 1000),
                "limit": limit,
            }
        )
        request = urllib.request.Request(
            f"{BINANCE_FUTURES_KLINES}?{query}",
            headers={"User-Agent": "TradeBOTU-rolling-parity/1"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            batch = json.loads(response.read().decode("utf-8"))
        if not isinstance(batch, list) or not batch:
            break
        collected.extend(batch)
        next_cursor = pd.Timestamp(int(batch[-1][0]), unit="ms", tz="UTC") + _timeframe_delta(timeframe)
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(batch) < limit:
            break
    columns = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ]
    frame = pd.DataFrame(collected[:requested], columns=columns)
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    for column in ("open", "high", "low", "close", "volume", "taker_buy_volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.set_index("timestamp")[["open", "high", "low", "close", "volume", "taker_buy_volume"]]


def _profile(bundle: dict[str, Any]) -> ExecutionProfile:
    raw = dict(bundle.get("execution_profile") or {})
    fields = ExecutionProfile.__dataclass_fields__
    values = {key: value for key, value in raw.items() if key in fields}
    values["required_context"] = tuple(values.get("required_context") or ())
    return ExecutionProfile(**values)


def _exit_spec(bundle: dict[str, Any], profile: ExecutionProfile) -> ExitSpec:
    policy = ((bundle.get("strategy_parameters") or {}).get("exit_policy") or {})

    def positive(name: str) -> float | None:
        value = policy.get(name)
        if value is None:
            return None
        number = float(value)
        return number if number > 0 else None

    return ExitSpec(
        name=str(policy.get("type") or "rolling_parity_exit"),
        horizon_bars=int(policy.get("time_stop_bars") or policy.get("max_horizon_bars") or profile.horizon_bars),
        stop_atr_mult=positive("stop_atr_mult"),
        target_rr=positive("target_rr"),
        retrace_fraction=positive("retrace_fraction"),
        break_even_rr=positive("break_even_rr"),
        trailing_activation_rr=positive("trailing_activation_rr"),
        trailing_atr_mult=positive("trailing_atr_mult"),
    )


def recompute_signal(snapshot_frame: pd.DataFrame, bundle: dict[str, Any]) -> dict[str, Any]:
    component = str(bundle.get("component") or "")
    config = SimpleNamespace(
        symbol=str(bundle.get("symbols", [""])[0]),
        timeframe=str(bundle.get("timeframe") or (bundle.get("execution_profile") or {}).get("timeframe") or "1h"),
        strategy_mode="regime_live_candidates",
        live_candidate_id="ALL_REGIME_CANDIDATES_2026_08_11",
        research_paper_components=[component],
    )
    # The bundle can contain several symbols.  Snapshot provenance owns the
    # actual symbol and the caller replaces this field before invocation.
    decision = RegimeShadowCandidateStrategy(config).analyze_candidates(snapshot_frame).get(component)
    if decision is None:
        return {"status": "SIGNAL_MISMATCH", "reason": "component_not_evaluated"}
    metadata = dict(decision.metadata or {})
    expected_side = str(bundle.get("side") or "").upper()
    if str(decision.signal or "").upper() != expected_side:
        return {
            "status": "SIGNAL_MISMATCH",
            "reason": decision.reason,
            "actual_decision": decision.signal,
            "expected_side": expected_side,
            "metadata": metadata,
        }
    if str(metadata.get("candidate_id") or "") != str(bundle.get("candidate_id") or ""):
        return {
            "status": "SIGNAL_MISMATCH",
            "reason": "candidate_id_mismatch",
            "metadata": metadata,
        }
    return {"status": "MATCH", "reason": decision.reason, "metadata": metadata}


def canonical_trade_reference(
    snapshot_payload: dict[str, Any],
    bundle: dict[str, Any],
    future_bars: pd.DataFrame,
) -> dict[str, Any]:
    snapshot = frame_from_snapshot(snapshot_payload)
    symbol = str(snapshot_payload.get("symbol") or "")
    component = str(bundle.get("component") or "")
    config = SimpleNamespace(
        symbol=symbol,
        timeframe=str(bundle.get("timeframe") or "1h"),
        strategy_mode="regime_live_candidates",
        live_candidate_id="ALL_REGIME_CANDIDATES_2026_08_11",
        research_paper_components=[component],
    )
    decision = RegimeShadowCandidateStrategy(config).analyze_candidates(snapshot).get(component)
    signal_check = recompute_signal_for_decision(decision, bundle)
    canonical_signal_time = _utc(snapshot.index[-1])
    observed_signal_time = _utc(snapshot_payload.get("candle_time") or canonical_signal_time)
    base = {
        "schema_version": SCHEMA_VERSION,
        "candidate_id": bundle.get("candidate_id"),
        "candidate_version": bundle.get("candidate_version"),
        "run_id": bundle.get("run_id"),
        "bundle_id": bundle.get("bundle_id"),
        "bundle_hash": bundle.get("bundle_hash"),
        "scenario_id": bundle.get("parity_scenario_id"),
        "component": component,
        "symbol": symbol,
        "side": bundle.get("side"),
        "canonical_signal_time": canonical_signal_time.isoformat(),
        "observed_signal_time": observed_signal_time.isoformat(),
        "signal_input_hash": snapshot_payload.get("input_hash"),
        "signal_recompute": signal_check,
    }
    if signal_check["status"] != "MATCH":
        return {**base, "status": "SIGNAL_MISMATCH"}

    combined = pd.concat([snapshot, future_bars], axis=0, sort=False)
    combined.index = pd.to_datetime(combined.index, utc=True)
    combined = combined[~combined.index.duplicated(keep="first")].sort_index()
    for column in ("open", "high", "low", "close", "volume"):
        combined[column] = pd.to_numeric(combined[column], errors="coerce")
    previous = combined["close"].shift(1)
    true_range = pd.concat(
        [
            combined["high"] - combined["low"],
            (combined["high"] - previous).abs(),
            (combined["low"] - previous).abs(),
        ],
        axis=1,
    ).max(axis=1)
    calculated_atr = true_range.rolling(14, min_periods=14).mean()
    if "atr14" not in combined.columns:
        combined["atr14"] = calculated_atr
    else:
        combined["atr14"] = pd.to_numeric(combined["atr14"], errors="coerce").fillna(calculated_atr)
    combined.attrs["symbol"] = normalize_binance_symbol(symbol).removesuffix("USDT")
    combined.attrs["timeframe"] = str(bundle.get("timeframe") or "1h")
    signal_index = int(combined.index.get_loc(canonical_signal_time))
    profile = _profile(bundle)
    exit_spec = _exit_spec(bundle, profile)
    rows = replay_events(
        combined,
        [signal_index],
        side=str(bundle.get("side") or "").upper(),
        profile=profile,
        exit_spec=exit_spec,
        latency_bars=int(profile.entry_latency_bars),
        scenario=str(bundle.get("research_scenario_id") or "base"),
        timeframe=profile.timeframe,
    )
    coverage_mode = "complete_horizon"
    if not rows:
        # An observed protective stop/target is final even when the strategy's
        # maximum time horizon has not elapsed yet.  Pad only to let the
        # canonical engine inspect the already available prefix; accept the
        # result exclusively when it exits inside that real prefix.  A time
        # exit or an exit in padded bars remains pending.
        available_end = _utc(combined.index[-1])
        deadline = canonical_signal_time + _timeframe_delta(profile.timeframe) * profile.horizon_bars
        if available_end < deadline and len(combined):
            missing_index = pd.date_range(
                available_end + _timeframe_delta(profile.timeframe),
                deadline,
                freq=_timeframe_delta(profile.timeframe),
                tz="UTC",
            )
            if len(missing_index):
                last_close = float(combined["close"].iloc[-1])
                padding = pd.DataFrame(
                    {
                        "open": last_close,
                        "high": last_close,
                        "low": last_close,
                        "close": last_close,
                        "volume": 0.0,
                        "atr14": float(combined["atr14"].iloc[-1]),
                    },
                    index=missing_index,
                )
                padded = pd.concat([combined, padding], axis=0, sort=False)
                padded.attrs.update(combined.attrs)
                tentative = replay_events(
                    padded,
                    [signal_index],
                    side=str(bundle.get("side") or "").upper(),
                    profile=profile,
                    exit_spec=exit_spec,
                    latency_bars=int(profile.entry_latency_bars),
                    scenario=str(bundle.get("research_scenario_id") or "base"),
                    timeframe=profile.timeframe,
                )
                if tentative:
                    tentative_exit = _utc(tentative[0]["exit_time"])
                    if tentative_exit <= available_end and tentative[0].get("exit_reason") != "MAX_TIME":
                        rows = tentative
                        coverage_mode = "causally_final_early_exit"
    if not rows:
        expected_end = canonical_signal_time + _timeframe_delta(profile.timeframe) * profile.horizon_bars
        return {
            **base,
            "status": "PENDING_REFERENCE",
            "reason": "canonical_horizon_not_complete_or_gap",
            "expected_coverage_end": expected_end.isoformat(),
            "available_end": _utc(combined.index[-1]).isoformat(),
        }
    reference = rows[0]
    risk_policy = ((bundle.get("strategy_parameters") or {}).get("risk_policy") or {})
    expected_notional_multiple = float(profile.leverage)
    if bool(risk_policy.get("risk_sizing", False)) and reference.get("initial_stop_price") is not None:
        stop_pct = abs(float(reference["entry_price"]) - float(reference["initial_stop_price"])) / float(reference["entry_price"])
        risk_budget = float(risk_policy.get("risk_budget_pct") or 0.0)
        wallet_utilization = float(risk_policy.get("wallet_utilization") or 1.0)
        cost_buffer = float(risk_policy.get("cost_buffer_pct") or 0.0)
        if risk_budget > 0 and stop_pct > 0:
            expected_notional_multiple = min(
                float(profile.leverage) * wallet_utilization,
                risk_budget / (stop_pct + max(cost_buffer, 0.0)),
            )
    reference["risk_notional_multiple"] = float(expected_notional_multiple)
    reference["risk_sized_wallet_pnl_pct"] = float(reference["net_return_bps"]) / 100.0 * float(expected_notional_multiple)
    return {
        **base,
        "status": "REFERENCE_READY",
        "reference_coverage_mode": coverage_mode,
        "reference": reference,
    }


def recompute_signal_for_decision(decision: Any, bundle: dict[str, Any]) -> dict[str, Any]:
    if decision is None:
        return {"status": "SIGNAL_MISMATCH", "reason": "component_not_evaluated"}
    metadata = dict(decision.metadata or {})
    expected_side = str(bundle.get("side") or "").upper()
    if str(decision.signal or "").upper() != expected_side:
        return {
            "status": "SIGNAL_MISMATCH",
            "reason": decision.reason,
            "actual_decision": decision.signal,
            "expected_side": expected_side,
            "metadata": metadata,
        }
    if str(metadata.get("candidate_id") or "") != str(bundle.get("candidate_id") or ""):
        return {"status": "SIGNAL_MISMATCH", "reason": "candidate_id_mismatch", "metadata": metadata}
    return {"status": "MATCH", "reason": decision.reason, "metadata": metadata}


def compare_trade(reference_payload: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    result = dict(reference_payload)
    if result.get("status") != "REFERENCE_READY":
        return result
    expected = dict(result["reference"])
    timeframe = str((actual.get("timeframe") or "") or "5m")
    delta = _timeframe_delta(timeframe)
    observed_signal = _utc(actual.get("signal_time"))
    canonical_signal = _utc(result["canonical_signal_time"])
    actual_entry_time = _utc(actual.get("entry_time"))
    expected_entry_time = _utc(expected["entry_time"])
    actual_exit_time = _utc(actual.get("exit_time"))
    expected_exit_time = _utc(expected["exit_time"])
    actual_entry = float(actual.get("raw_entry_price") or actual.get("entry_price"))
    actual_exit = float(actual.get("raw_exit_price") or actual.get("exit_price"))
    expected_entry = float(expected["entry_price"])
    expected_exit = float(expected["exit_price"])
    actual_bps = actual.get("net_return_bps")
    if actual_bps is None and actual.get("pnl_pct") is not None:
        multiple = float(actual.get("notional_multiple") or 1.0)
        actual_bps = float(actual["pnl_pct"]) / max(multiple, 1e-12) * 100.0
    comparisons = {
        "signal_timing_delta_bars": float((observed_signal - canonical_signal) / delta),
        "entry_timing_delta_bars": float((actual_entry_time - expected_entry_time) / delta),
        "exit_timing_delta_bars": float((actual_exit_time - expected_exit_time) / delta),
        "entry_price_delta_bps": (actual_entry / expected_entry - 1.0) * 10000.0,
        "exit_price_delta_bps": (actual_exit / expected_exit - 1.0) * 10000.0,
        "actual_net_return_bps": float(actual_bps) if actual_bps is not None else None,
        "expected_net_return_bps": float(expected["net_return_bps"]),
        "pnl_delta_bps": (float(actual_bps) - float(expected["net_return_bps"])) if actual_bps is not None else None,
        "actual_wallet_pnl_pct": float(actual.get("pnl_pct")) if actual.get("pnl_pct") is not None else None,
        "expected_wallet_pnl_pct": float(expected.get("risk_sized_wallet_pnl_pct")) if expected.get("risk_sized_wallet_pnl_pct") is not None else None,
        "wallet_pnl_delta_pct": (
            float(actual.get("pnl_pct")) - float(expected.get("risk_sized_wallet_pnl_pct"))
            if actual.get("pnl_pct") is not None and expected.get("risk_sized_wallet_pnl_pct") is not None
            else None
        ),
        "sign_agreement": ((float(actual_bps) > 0) == (float(expected["net_return_bps"]) > 0)) if actual_bps is not None else None,
        "actual_exit_reason": actual.get("exit_reason"),
        "expected_exit_reason": expected.get("exit_reason"),
    }
    timing_mismatch = abs(comparisons["signal_timing_delta_bars"]) > 1e-9 or abs(comparisons["entry_timing_delta_bars"]) > 1e-9
    exit_aliases = {"SL": "STOP", "STOP": "STOP", "TP": "TARGET", "TARGET": "TARGET"}
    actual_reason = exit_aliases.get(str(comparisons["actual_exit_reason"]), str(comparisons["actual_exit_reason"]))
    expected_reason = exit_aliases.get(str(comparisons["expected_exit_reason"]), str(comparisons["expected_exit_reason"]))
    execution_mismatch = (
        abs(comparisons["entry_price_delta_bps"]) > 1.0
        or abs(comparisons["exit_price_delta_bps"]) > 1.0
        or (comparisons["pnl_delta_bps"] is not None and abs(comparisons["pnl_delta_bps"]) > 2.0)
        or actual_reason != expected_reason
    )
    result["status"] = "TIMING_MISMATCH" if timing_mismatch else ("EXECUTION_MISMATCH" if execution_mismatch else "EXACT_MATCH")
    result["comparison"] = comparisons
    return result


def load_runtime_trades(runtime_dir: Path) -> list[dict[str, Any]]:
    database = sqlite3.connect(runtime_dir / "runtime.sqlite3")
    try:
        rows = database.execute(
            "SELECT event_type,payload_json FROM runtime_events "
            "WHERE event_type IN ('research_paper_entry','research_paper_exit') "
            "ORDER BY monotonic_sequence"
        ).fetchall()
    finally:
        database.close()
    entries: dict[tuple[str, str, str], dict[str, Any]] = {}
    exits: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for event_type, raw in rows:
        try:
            envelope = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        payload = envelope.get("event") if isinstance(envelope.get("event"), dict) else envelope
        symbol = str(payload.get("symbol") or "")
        component = str(payload.get("component") or "")
        entry_time = str(payload.get("entry_time") or "")
        if event_type == "research_paper_entry" and entry_time:
            entries[(symbol, component, entry_time)] = dict(payload)
        elif event_type == "research_paper_exit" and entry_time and payload.get("exit_time"):
            key = (symbol, component, entry_time, str(payload.get("exit_time")))
            exits[key] = dict(payload)
    trades: list[dict[str, Any]] = []
    for key, trade in exits.items():
        entry = entries.get((key[0], key[1], key[2]), {})
        merged = {**entry, **trade}
        reference = merged.get("backtest_reference") or {}
        for field in ("candidate_id", "candidate_version"):
            if not merged.get(field):
                merged[field] = reference.get(field)
        trades.append(merged)
    return sorted(trades, key=lambda item: str(item.get("exit_time") or ""))


def _add_parity_snapshot(runtime_dir: Path, payload: dict[str, Any]) -> str:
    """Append through SQLite without importing the live core package.

    ``live_trading.core.__init__`` intentionally initializes the whole bot,
    including its file logger.  A read-only systemd parity job must not need
    release-directory log write access merely to append one indexed result.
    """

    parity_id = str(payload.get("parity_id") or canonical_hash(payload))
    database = sqlite3.connect(runtime_dir / "runtime.sqlite3", timeout=10.0)
    try:
        database.execute("PRAGMA journal_mode=WAL")
        database.execute("PRAGMA synchronous=FULL")
        database.execute(
            """INSERT OR IGNORE INTO parity_snapshots
            (parity_id,runtime_id,run_id,candidate_version,scenario_id,signal_key,status,payload_json,created_at)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                parity_id,
                runtime_dir.name,
                payload.get("run_id"),
                payload.get("candidate_version"),
                payload.get("scenario_id"),
                payload.get("signal_key"),
                payload.get("status", "OBSERVED"),
                json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        database.commit()
    finally:
        database.close()
    return parity_id


def _bundle_registry(root: Path, registry_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for item in registry.get("candidates", []):
        path = item.get("shadow_bundle") or (item.get("evidence_bundle") or {}).get("path")
        if not path:
            continue
        bundle_path = Path(path)
        if not bundle_path.is_absolute():
            bundle_path = root / bundle_path
        if not bundle_path.exists():
            continue
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        result[(str(bundle.get("candidate_id") or ""), str(bundle.get("component") or ""))] = bundle
    return result


def _snapshot_for_trade(runtime_dir: Path, trade: dict[str, Any]) -> Path | None:
    observed = _utc(trade.get("signal_time"))
    symbol = str(trade.get("symbol") or "")
    database = sqlite3.connect(runtime_dir / "runtime.sqlite3")
    try:
        rows = database.execute(
            "SELECT symbol,candle_time,payload_json FROM candle_input_snapshots WHERE symbol=?",
            (symbol,),
        ).fetchall()
    finally:
        database.close()
    for _, candle_time, raw in rows:
        if _utc(candle_time) != observed:
            continue
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        path = runtime_dir / str(payload.get("snapshot_path") or "")
        if path.exists():
            return path
    stamp = observed.strftime("%Y%m%dT%H%M%SZ")
    safe = normalize_binance_symbol(symbol)
    matches = sorted((runtime_dir / "replay_snapshots").glob(f"{safe}_{stamp}*.json"))
    return matches[-1] if matches else None


def run_rolling_parity(
    *,
    root: Path,
    runtime_dir: Path,
    registry_path: Path,
    fetcher: Callable[[str, str, pd.Timestamp, int], pd.DataFrame] = fetch_binance_klines,
) -> dict[str, Any]:
    bundles = _bundle_registry(root, registry_path)
    results: list[dict[str, Any]] = []
    artifact_dir = runtime_dir / "parity_inputs"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for trade in load_runtime_trades(runtime_dir):
        candidate_id = str(trade.get("candidate_id") or "")
        component = str(trade.get("component") or "")
        bundle = bundles.get((candidate_id, component))
        signal_key = ":".join(
            [normalize_binance_symbol(trade.get("symbol")), str(trade.get("signal_time")), component]
        )
        if bundle is None:
            results.append({"status": "NON_COMPARABLE", "reason": "bundle_lineage_missing", "signal_key": signal_key})
            continue
        if (
            str(trade.get("horizon_mode") or "") != "entry_inclusive"
            or not trade.get("execution_profile_id")
            or str(trade.get("candidate_version") or "") != str(bundle.get("candidate_version") or "")
        ):
            results.append(
                {
                    "status": "NON_COMPARABLE",
                    "reason": "legacy_or_recovery_execution_contract",
                    "signal_key": signal_key,
                    "candidate_id": candidate_id,
                    "component": component,
                    "actual_entry_time": trade.get("entry_time"),
                }
            )
            continue
        snapshot_path = _snapshot_for_trade(runtime_dir, trade)
        if snapshot_path is None:
            results.append({"status": "NON_COMPARABLE", "reason": "signal_snapshot_missing", "signal_key": signal_key})
            continue
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        frame = frame_from_snapshot(snapshot)
        canonical_signal = _utc(frame.index[-1])
        profile = _profile(bundle)
        future_start = canonical_signal + _timeframe_delta(profile.timeframe)
        future = fetcher(trade["symbol"], profile.timeframe, future_start, profile.horizon_bars + 2)
        raw_reference = canonical_trade_reference(snapshot, bundle, future)
        actual = {**trade, "timeframe": profile.timeframe}
        parity = compare_trade(raw_reference, actual)
        parity["signal_key"] = signal_key
        parity["actual_trade"] = {
            key: trade.get(key)
            for key in (
                "signal_time", "entry_time", "exit_time", "raw_entry_price", "entry_price",
                "raw_exit_price", "exit_price", "exit_reason", "net_return_bps", "pnl_pct",
                "notional_multiple",
            )
        }
        input_rows = [
            {"timestamp": _utc(index).isoformat(), **{key: (None if pd.isna(value) else value) for key, value in row.items()}}
            for index, row in future.iterrows()
        ]
        input_payload = {
            "schema_version": "rolling_parity_input_v1",
            "source": "binance_usdm_public_klines",
            "symbol": trade["symbol"],
            "timeframe": profile.timeframe,
            "signal_snapshot": str(snapshot_path.relative_to(runtime_dir)),
            "signal_input_hash": snapshot.get("input_hash"),
            "rows": input_rows,
        }
        input_hash = canonical_hash(input_payload)
        input_path = artifact_dir / f"{hashlib.sha256(signal_key.encode()).hexdigest()[:16]}_{input_hash[:16]}.json"
        write_json_atomic(input_path, input_payload)
        parity["rolling_input_hash"] = input_hash
        parity["rolling_input_path"] = str(input_path.relative_to(runtime_dir).as_posix())
        parity["parity_id"] = canonical_hash(
            {
                "signal_key": signal_key,
                "bundle_hash": bundle.get("bundle_hash"),
                "signal_input_hash": snapshot.get("input_hash"),
                "rolling_input_hash": input_hash,
            }
        )
        _add_parity_snapshot(runtime_dir, parity)
        results.append(parity)

    comparable = [item for item in results if item.get("status") not in {"NON_COMPARABLE", "PENDING_REFERENCE"}]
    paired = [item for item in comparable if (item.get("comparison") or {}).get("actual_net_return_bps") is not None]
    correlation = None
    if len(paired) >= 3:
        actual = np.asarray([item["comparison"]["actual_net_return_bps"] for item in paired], dtype=float)
        expected = np.asarray([item["comparison"]["expected_net_return_bps"] for item in paired], dtype=float)
        if float(np.std(actual)) > 0 and float(np.std(expected)) > 0:
            correlation = float(np.corrcoef(actual, expected)[0, 1])
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "runtime_id": runtime_dir.name,
        "summary": {
            "trade_count": len(results),
            "comparable_count": len(comparable),
            "exact_matches": sum(item.get("status") == "EXACT_MATCH" for item in results),
            "timing_mismatches": sum(item.get("status") == "TIMING_MISMATCH" for item in results),
            "execution_mismatches": sum(item.get("status") == "EXECUTION_MISMATCH" for item in results),
            "signal_mismatches": sum(item.get("status") == "SIGNAL_MISMATCH" for item in results),
            "non_comparable": sum(item.get("status") == "NON_COMPARABLE" for item in results),
            "direction_agreement": (
                float(np.mean([bool(item["comparison"]["sign_agreement"]) for item in paired]))
                if paired else None
            ),
            "return_correlation": correlation,
            "correlation_status": "MEASURED" if correlation is not None else "INSUFFICIENT_SAMPLE",
        },
        "trades": results,
    }
    write_json_atomic(runtime_dir / "rolling_parity_report.json", report)
    return report
