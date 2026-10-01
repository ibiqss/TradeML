"""Independent-source and economic validation for three frozen references.

This is a validation-only runner.  It never searches parameters, creates a
shadow bundle, edits a catalog, or enables live execution.  The source trade
sets are loaded from immutable research artifacts only to measure economic
cost drag.  Because a trade ledger is not a signal implementation, the
independent-signal check remains explicit and fail-closed unless a separate
raw-signal artifact for the exact identity exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from analysis.strategy_factory.research_governance import COST_STRESS_SCENARIO_DEFINITIONS

ROOT = Path(__file__).resolve().parents[2]
VERSION = "three_reference_independent_economic_validation_v1"
SYMBOLS = ("BTC", "ETH", "SOL")
START = pd.Timestamp("2024-08-22T09:00:00Z")
TRAIN_END = pd.Timestamp("2026-01-15T09:00:00Z")
END = pd.Timestamp("2026-08-22T09:00:00Z")
RECENT_DAYS = 120
S3_MIN_COST = 100.0
S4_MIN_COST = 200.0

REFERENCES: dict[str, dict[str, Any]] = {
    "LONG_FROZEN_CORE_69K": {
        "side": "LONG",
        "regimes": ["SIDEWAYS_LOWVOL", "TRANSITION"],
        "source": "archive/strategy_surface_overflow_20260903/long_69k_parent_execution_readiness_ledger_20260831.csv",
        "source_format": "long_parent_readiness_csv",
        "blueprint": "analysis/strategy_factory/blueprints/long_69k_parent_core_v1.json",
        "stop_bps": 1000.0,
        "independent": {
            "status": "NOT_VALIDATED",
            "mode": "same_family_raw_reconstruction",
            "reason": "Existing raw manifest reconstructs the parent but does not provide a separately implemented signal generator.",
            "artifact": "analysis/reports/long_69k_raw_strategy_manifest_20260904.json",
        },
    },
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": {
        "side": "SHORT",
        "regimes": ["SIDEWAYS_LOWVOL"],
        "source": "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json",
        "source_format": "embedded_canonical_validation",
        "canonical_experiment": "short_70k_causal_ranker_SIDEWAYS_LOWVOL_96",
        "blueprint": "analysis/strategy_factory/blueprints/short_sideways_feature_guard_v2.json",
        "stop_bps": None,
        "independent": {
            "status": "NOT_VALIDATED",
            "mode": "missing_exact_raw_replay",
            "reason": "Available standalone replay is a different feature-guard identity; no exact H96 sideways ranker raw replay is present.",
            "artifact": None,
        },
    },
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": {
        "side": "SHORT",
        "regimes": ["TRANSITION"],
        "source": "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json",
        "source_format": "embedded_canonical_validation",
        "canonical_experiment": "short_70k_causal_ranker_TRANSITION_96",
        "blueprint": "analysis/strategy_factory/blueprints/short_transition_targeted_causal_ranker_v2.json",
        "stop_bps": None,
        "independent": {
            "status": "NOT_VALIDATED",
            "mode": "raw_replay_parity_failed",
            "reason": "The available q70 symbol-latency raw replay produced 204 trades versus 202 canonical trades; exact identity parity is not proven.",
            "artifact": "analysis/reports/independent_signal_replays/short_70k_targeted_causal_ranker_raw_replay.json",
        },
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def load_5m(symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = ROOT / "data/historical" / f"{symbol}USDT_5m.parquet"
    frame = pd.read_parquet(path, columns=["timestamp", "open", "high", "low", "close", "quote_volume"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    for col in ("open", "high", "low", "close", "quote_volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"{symbol}: 5m context contains missing/non-numeric cells")
    if frame["timestamp"].duplicated().any():
        raise ValueError(f"{symbol}: 5m context contains duplicate timestamps")
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError(f"{symbol}: 5m context timestamps are not sorted")
    if len(frame) > 1 and not frame["timestamp"].diff().dropna().eq(pd.Timedelta(minutes=5)).all():
        raise ValueError(f"{symbol}: 5m context contains a continuity gap")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any() or (frame["quote_volume"] < 0).any():
        raise ValueError(f"{symbol}: 5m context contains non-positive market values")
    if (frame["high"] < frame["low"]).any():
        raise ValueError(f"{symbol}: 5m context contains high/low inversions")
    if (
        (frame["high"] < frame[["open", "close"]].max(axis=1))
        | (frame["low"] > frame[["open", "close"]].min(axis=1))
    ).any():
        raise ValueError(f"{symbol}: 5m context violates OHLC envelope")
    previous = frame["close"].shift(1)
    true_range = pd.concat(
        [(frame["high"] - frame["low"]), (frame["high"] - previous).abs(), (frame["low"] - previous).abs()], axis=1
    ).max(axis=1)
    frame["atr14_bps"] = true_range.rolling(14, min_periods=3).mean() / frame["close"] * 10000.0
    frame["range_bps"] = (frame["high"] - frame["low"]) / frame["close"] * 10000.0
    frame = frame.set_index("timestamp")
    return frame, {"path": rel(path), "sha256": sha256(path), "rows": int(len(frame)), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()}


def load_funding(symbol: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    path = ROOT / "data/futures_context" / f"{symbol}USDT_funding.parquet"
    frame = pd.read_parquet(path, columns=["timestamp", "funding_rate"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["funding_rate"] = pd.to_numeric(frame["funding_rate"], errors="coerce")
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"{symbol}: funding context contains missing/non-numeric cells")
    if frame["timestamp"].duplicated().any():
        raise ValueError(f"{symbol}: funding context contains duplicate timestamps")
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError(f"{symbol}: funding context timestamps are not sorted")
    if len(frame) > 1 and (frame["timestamp"].diff().dropna() > pd.Timedelta(hours=8, seconds=1)).any():
        raise ValueError(f"{symbol}: funding context contains a settlement gap")
    if not np.isfinite(frame["funding_rate"].to_numpy(dtype=float)).all():
        raise ValueError(f"{symbol}: funding context contains non-finite rates")
    times = frame["timestamp"].dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    cumulative = np.concatenate(([0.0], np.cumsum(frame["funding_rate"].to_numpy(dtype=float))))
    return times, cumulative, {"path": rel(path), "sha256": sha256(path), "rows": int(len(frame)), "start": frame["timestamp"].min().isoformat(), "end": frame["timestamp"].max().isoformat()}


def load_reference(candidate_id: str, spec: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not isinstance(spec, Mapping) or not isinstance(spec.get("source"), str) or not spec.get("source"):
        raise ValueError(f"{candidate_id}: reference source path is required")
    path = (ROOT / spec["source"]).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f"{candidate_id}: reference source escapes project root")
    source_format = spec.get("source_format")
    if source_format in {"long_parent_csv", "long_parent_readiness_csv"}:
        frame = pd.read_csv(path)
        if source_format == "long_parent_readiness_csv":
            frame = frame.loc[frame["scenario"].astype(str).eq("raw_reference")].copy()
            frame = frame.rename(columns={"entry_time": "entry_time", "exit_time": "exit_time", "entry_price": "entry_price", "exit_price": "exit_price", "net_return_bps": "net_return_bps"})
            required = {"symbol", "signal_time", "entry_time", "exit_time", "entry_price", "exit_price", "net_return_bps"}
        else:
            required = {"symbol", "signal_time", "parent_entry_time", "parent_exit_time", "parent_entry_price", "parent_exit_price", "parent_net_return_bps"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{candidate_id} source missing columns: {missing}")
        if source_format == "long_parent_csv":
            frame = frame.rename(columns={"parent_entry_time": "entry_time", "parent_exit_time": "exit_time", "parent_entry_price": "entry_price", "parent_exit_price": "exit_price", "parent_net_return_bps": "net_return_bps"})
        frame["side"] = "LONG"
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{candidate_id}: canonical reference payload must be an object")
        matches = [item for item in payload.get("canonical_validation", []) if item.get("spec", {}).get("experiment_id") == spec.get("canonical_experiment")]
        if len(matches) != 1:
            raise ValueError(f"{candidate_id}: canonical experiment not uniquely found")
        frame = pd.DataFrame(matches[0].get("trades", []))
        frame["side"] = str(spec.get("side", ""))
    if frame.empty:
        raise ValueError(f"{candidate_id}: empty source trades")
    for col in ("signal_time", "entry_time", "exit_time"):
        frame[col] = pd.to_datetime(frame[col], utc=True, errors="coerce")
        if frame[col].isna().any():
            raise ValueError(f"{candidate_id}: source contains invalid {col} timestamps")
    for col in ("entry_price", "exit_price", "net_return_bps", "gross_return_bps"):
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "gross_return_bps" not in frame or frame["gross_return_bps"].isna().all():
        direction = np.where(frame["side"].eq("LONG"), 1.0, -1.0)
        frame["gross_return_bps"] = direction * (frame["exit_price"] / frame["entry_price"] - 1.0) * 10000.0
    frame = frame.loc[(frame["entry_time"] >= START) & (frame["exit_time"] <= END)].copy()
    if frame.empty:
        raise ValueError(f"{candidate_id}: source has no trades in the registered scope")
    frame["candidate_id"] = candidate_id
    frame["side"] = frame["side"].astype(str).str.upper()
    expected_side = str(spec.get("side", "")).upper()
    if expected_side not in {"LONG", "SHORT"} or not frame["side"].eq(expected_side).all():
        raise ValueError(f"{candidate_id}: source side disagrees with the registered reference")
    if not frame["symbol"].astype(str).str.upper().isin(SYMBOLS).all():
        raise ValueError(f"{candidate_id}: source contains an unregistered symbol")
    if not (frame["signal_time"] <= frame["entry_time"]).all() or not (frame["entry_time"] <= frame["exit_time"]).all():
        raise ValueError(f"{candidate_id}: source contains invalid signal/entry/exit chronology")
    if not frame["signal_time"].is_monotonic_increasing:
        raise ValueError(f"{candidate_id}: source trades are not chronologically ordered")
    if frame.duplicated(["symbol", "signal_time"]).any():
        raise ValueError(f"{candidate_id}: source contains duplicate signal identities")
    if (frame[["entry_price", "exit_price"]] <= 0).any().any():
        raise ValueError(f"{candidate_id}: source contains non-positive prices")
    if (frame["signal_time"] < START).any() or (frame["signal_time"] >= END).any():
        raise ValueError(f"{candidate_id}: source signal timestamps are outside the registered scope")
    if not np.isfinite(frame[["entry_price", "exit_price", "net_return_bps", "gross_return_bps"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{candidate_id}: non-finite source values")
    physical = np.where(frame["side"].eq("LONG"), 1.0, -1.0) * (frame["exit_price"] / frame["entry_price"] - 1.0) * 10000.0
    frame["source_gross_delta_bps"] = physical - frame["gross_return_bps"]
    if not np.isclose(frame["source_gross_delta_bps"], 0.0, atol=1e-5).all():
        raise ValueError(f"{candidate_id}: price/gross arithmetic mismatch")
    # Preserve the source ledger's deterministic order for baseline DD parity.
    # Economic scenario rows are never used to generate signals.
    return frame.reset_index(drop=True), {"path": rel(path), "sha256": sha256(path), "rows": int(len(frame)), "source_format": spec["source_format"]}


def prior_bar(context: pd.DataFrame, stamp: pd.Timestamp) -> pd.Series | None:
    index = int(context.index.searchsorted(pd.Timestamp(stamp) - pd.Timedelta(minutes=5), side="right") - 1)
    return context.iloc[index] if 0 <= index < len(context) else None


def delayed_open(context: pd.DataFrame, stamp: pd.Timestamp, bars: int) -> tuple[pd.Timestamp, float] | None:
    target = pd.Timestamp(stamp) + pd.Timedelta(minutes=5 * int(bars))
    index = int(context.index.searchsorted(target, side="left"))
    if 0 <= index < len(context) and context.index[index] == target:
        return pd.Timestamp(context.index[index]), float(context.iloc[index]["open"])
    return None


def slip(bar: pd.Series | None, notional: float, p75: bool = False) -> float:
    if bar is None:
        return 12.5 if p75 else 10.0
    atr = float(bar.get("atr14_bps", 0.0) or 0.0)
    rng = float(bar.get("range_bps", 0.0) or 0.0)
    volume = max(float(bar.get("quote_volume", 0.0) or 0.0), 1.0)
    value = 1.0 + 0.08 * atr + 0.05 * rng + 2500.0 * max(notional, 0.0) / volume
    return float(max(value * (1.35 if p75 else 1.0), 1.0))


def funding_cost(times: np.ndarray, cumulative: np.ndarray, entry: pd.Timestamp, exit_: pd.Timestamp, side: str) -> tuple[float, bool]:
    if len(times) == 0:
        return 0.0, False
    left_stamp = pd.Timestamp(entry).tz_convert("UTC").tz_localize(None).to_datetime64()
    right_stamp = pd.Timestamp(exit_).tz_convert("UTC").tz_localize(None).to_datetime64()
    left = int(np.searchsorted(times, left_stamp, side="right"))
    right = int(np.searchsorted(times, right_stamp, side="right"))
    rate = float(cumulative[right] - cumulative[left])
    sign = 1.0 if str(side).upper() == "LONG" else -1.0
    surrounding = times[max(0, left - 1): min(len(times), right + 1)]
    # Funding exports carry millisecond timestamp jitter; allow one second
    # around the nominal eight-hour settlement interval, but still reject a
    # genuinely missing settlement (16h+).
    gap_ok = bool(len(surrounding) <= 1 or np.all(np.diff(surrounding) <= np.timedelta64(8, "h") + np.timedelta64(1, "s")))
    covered = bool(times[0] <= left_stamp and times[-1] >= right_stamp and gap_ok)
    return -sign * rate * 10000.0, covered


def stop_path(context: pd.DataFrame, entry_time: pd.Timestamp, end_time: pd.Timestamp, entry_price: float, side: str, stop_bps: float | None) -> dict[str, Any]:
    if stop_bps is None:
        return {"hit": False, "time": end_time, "price": None, "reason": "SOURCE_EXIT", "gap_bps": 0.0, "coverage": 0.0, "complete": False}
    start_i = int(context.index.searchsorted(entry_time, side="left"))
    end_i = int(context.index.searchsorted(end_time, side="right"))
    path = context.iloc[start_i:end_i]
    expected = max(int((end_time - entry_time) / pd.Timedelta(minutes=5)) + 1, 1)
    continuity = bool(len(path) < 2 or pd.Series(path.index).diff().dropna().eq(pd.Timedelta(minutes=5)).all())
    complete = bool(len(path) == expected and len(path) > 0 and path.index[0] == entry_time and path.index[-1] == end_time and continuity)
    coverage = min(100.0, 100.0 * len(path) / expected)
    direction = 1.0 if str(side).upper() == "LONG" else -1.0
    stop_price = entry_price * (1.0 - direction * float(stop_bps) / 10000.0)
    for stamp, bar in path.iterrows():
        opened = float(bar["open"])
        if (direction > 0 and opened <= stop_price) or (direction < 0 and opened >= stop_price):
            gap = abs(direction * (opened - stop_price) / entry_price * 10000.0)
            return {"hit": True, "time": pd.Timestamp(stamp), "price": opened, "reason": "PROTECTIVE_STOP_GAP", "gap_bps": max(0.0, gap), "coverage": coverage, "complete": complete}
        touched = float(bar["low"]) <= stop_price if direction > 0 else float(bar["high"]) >= stop_price
        if touched:
            return {"hit": True, "time": pd.Timestamp(stamp), "price": stop_price, "reason": "PROTECTIVE_STOP", "gap_bps": 0.0, "coverage": coverage, "complete": complete}
    return {"hit": False, "time": end_time, "price": None, "reason": "SOURCE_EXIT", "gap_bps": 0.0, "coverage": coverage, "complete": complete}


def scenario_rows(raw: pd.DataFrame, candidate_id: str, stop_bps: float | None, scenario: Mapping[str, Any], contexts: Mapping[str, pd.DataFrame], funding: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    latency = int(scenario["latency_5m_bars"])
    fill_fraction = float(scenario.get("partial_fill_fraction", 1.0))
    if not 0.0 < fill_fraction <= 1.0:
        raise ValueError("partial_fill_fraction must be in (0, 1]")
    notional_usdt = float(scenario.get("notional_usdt", 10_000.0))
    if not math.isfinite(notional_usdt) or notional_usdt <= 0.0:
        raise ValueError("notional_usdt must be positive and finite")
    for trade in raw.to_dict("records"):
        context = contexts[str(trade["symbol"])]
        delayed_entry = delayed_open(context, trade["entry_time"], latency) if latency else None
        delayed_exit = delayed_open(context, trade["exit_time"], latency) if latency else None
        if latency and (delayed_entry is None or delayed_exit is None):
            rows.append({"candidate_id": candidate_id, "scenario_id": scenario["id"], "status": "NON_COMPARABLE", "reason": "missing_exact_5m_latency_candle"})
            continue
        entry_time, entry_price = delayed_entry if delayed_entry else (pd.Timestamp(trade["entry_time"]), float(trade["entry_price"]))
        exit_time, exit_price = delayed_exit if delayed_exit else (pd.Timestamp(trade["exit_time"]), float(trade["exit_price"]))
        stop = stop_path(context, entry_time, exit_time, entry_price, str(trade["side"]), stop_bps)
        if stop["hit"]:
            exit_time, exit_price = pd.Timestamp(stop["time"]), float(stop["price"])
        entry_bar = prior_bar(context, entry_time)
        exit_bar = prior_bar(context, exit_time)
        if scenario["id"] == "S0_ZERO":
            entry_slip = exit_slip = 0.0
            fee_entry = fee_exit = 0.0
        else:
            entry_slip = slip(entry_bar, notional_usdt, scenario["id"] in {"S2_OPERATIONAL_P75"})
            # A partial exit is modelled as two explicit fills: the requested
            # fraction and a forced residual close at the same source exit.
            # Slippage is measured for each notional leg and then weighted by
            # its filled fraction; it is no longer a hidden change to one
            # scalar exit notional.
            exit_slip_filled = slip(
                exit_bar,
                notional_usdt * fill_fraction,
                scenario["id"] in {"S2_OPERATIONAL_P75"},
            )
            residual_fraction = 1.0 - fill_fraction
            exit_slip_residual = (
                slip(
                    exit_bar,
                    notional_usdt * residual_fraction,
                    scenario["id"] in {"S2_OPERATIONAL_P75"},
                )
                if residual_fraction
                else 0.0
            )
            exit_slip = fill_fraction * exit_slip_filled + residual_fraction * exit_slip_residual
            fee_entry = 5.0
            fee_exit = 5.0 * exit_price / entry_price * (fill_fraction + residual_fraction)
        funding_pnl, funding_covered = funding_cost(*funding[str(trade["symbol"])], entry_time, exit_time, str(trade["side"])) if scenario["funding"] else (0.0, True)
        direction = 1.0 if str(trade["side"]).upper() == "LONG" else -1.0
        gross_full = direction * (exit_price / entry_price - 1.0) * 10000.0 if latency or stop["hit"] else float(trade["gross_return_bps"])
        gross_filled = gross_full * fill_fraction
        gross_residual = gross_full * (1.0 - fill_fraction)
        gross = gross_filled + gross_residual
        execution = fee_entry + fee_exit + entry_slip + exit_slip
        extra = max(0.0, float(scenario.get("minimum_round_trip_cost_bps", 0.0)) - execution)
        net = gross - execution - extra + funding_pnl
        rows.append({
            "candidate_id": candidate_id, "scenario_id": scenario["id"], "status": "OK", "symbol": trade["symbol"], "side": trade["side"],
            "signal_time": trade["signal_time"], "planned_entry_time": trade["entry_time"], "actual_entry_time": entry_time,
            "planned_exit_time": trade["exit_time"], "actual_exit_time": exit_time, "entry_price": entry_price, "exit_price": exit_price,
            "gross_return_bps": gross, "entry_fee_bps": fee_entry, "exit_fee_bps": fee_exit, "entry_slippage_bps": entry_slip,
            "exit_slippage_bps": exit_slip, "funding_pnl_bps": funding_pnl, "funding_covered": funding_covered,
            "stop_bps": stop_bps, "stop_triggered": bool(stop["hit"]), "exit_reason": stop["reason"], "stop_gap_cost_bps": stop["gap_bps"],
            "path_coverage_pct": stop["coverage"], "path_complete": stop["complete"], "minimum_round_trip_cost_bps": float(scenario.get("minimum_round_trip_cost_bps", 0.0)),
            "latency_5m_bars": latency, "funding_enabled": bool(scenario["funding"]),
            "net_return_bps": net, "source_net_return_bps": float(trade["net_return_bps"]), "cost_drag_vs_source_bps": net - float(trade["net_return_bps"]),
            "fill_fraction": fill_fraction,
            "entry_fill_fraction": 1.0,
            "exit_fill_fraction": fill_fraction,
            "residual_close_fraction": 1.0 - fill_fraction,
            "filled_notional_usdt": notional_usdt * fill_fraction,
            "residual_notional_usdt": notional_usdt * (1.0 - fill_fraction),
            "gross_filled_bps": gross_filled,
            "gross_residual_bps": gross_residual,
            "account_pnl_usdt": net * notional_usdt / 10000.0,
            "partial_fill_model": "forced_residual_close_at_source_exit" if fill_fraction < 1.0 else "full_fill",
        })
    return pd.DataFrame(rows)


def metrics(frame: pd.DataFrame) -> dict[str, Any]:
    values = pd.to_numeric(frame.loc[frame["status"].eq("OK"), "net_return_bps"], errors="coerce").dropna().to_numpy(dtype=float)
    wins, losses = values[values > 0], values[values < 0]
    curve = np.concatenate(([0.0], np.cumsum(values)))
    dd = float(np.max(np.maximum.accumulate(curve) - curve)) if len(curve) else 0.0
    return {"trade_count": int(len(values)), "net_bps": float(values.sum()), "gross_winner_bps": float(wins.sum()), "gross_loser_bps": float(losses.sum()), "max_dd_bps": dd, "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() else None, "win_rate_pct": float(100.0 * len(wins) / len(values)) if len(values) else None}


def block_bootstrap(frame: pd.DataFrame, paths: int = 10000, seed: int = 20260907) -> dict[str, Any]:
    sample = frame.loc[frame["status"].eq("OK"), ["actual_exit_time", "net_return_bps"]].copy()
    if sample.empty:
        return {"status": "NOT_VALIDATED", "reason": "no_scenario_rows"}
    sample["day"] = pd.to_datetime(sample["actual_exit_time"], utc=True).dt.floor("D")
    daily = sample.groupby("day", sort=True)["net_return_bps"].sum().to_numpy(dtype=float)
    if len(daily) < 7:
        return {"status": "NOT_VALIDATED", "reason": "fewer_than_7_daily_blocks", "days": int(len(daily))}
    rng = np.random.default_rng(seed)
    block = 7
    terminals = np.empty(paths, dtype=float)
    drawdowns = np.empty(paths, dtype=float)
    for i in range(paths):
        picked: list[float] = []
        while len(picked) < len(daily):
            start = int(rng.integers(0, len(daily) - block + 1))
            picked.extend(daily[start:start + block].tolist())
        values = np.asarray(picked[:len(daily)])
        curve = np.concatenate(([0.0], np.cumsum(values)))
        terminals[i] = curve[-1]
        drawdowns[i] = np.max(np.maximum.accumulate(curve) - curve)
    return {"status": "DIAGNOSTIC_ONLY", "paths": paths, "block_days": 7, "days": int(len(daily)), "terminal_p05_bps": float(np.percentile(terminals, 5)), "drawdown_p95_bps": float(np.percentile(drawdowns, 95)), "reason": "candidate-level close-return bootstrap; not synchronous portfolio mark-to-market"}


SCENARIOS = [{"id": scenario_id, **definition} for scenario_id, definition in {
    "S0_ZERO": {"latency_5m_bars": 0, "funding": False, "minimum_round_trip_cost_bps": 0.0, "partial_fill_fraction": 1.0},
    **COST_STRESS_SCENARIO_DEFINITIONS,
}.items()]


def run(output_dir: Path, bootstrap_paths: int = 10000) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    contexts: dict[str, pd.DataFrame] = {}
    context_lineage: dict[str, Any] = {}
    funding: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    funding_lineage: dict[str, Any] = {}
    for symbol in SYMBOLS:
        contexts[symbol], context_lineage[symbol] = load_5m(symbol)
        times, cumulative, info = load_funding(symbol)
        funding[symbol] = (times, cumulative)
        funding_lineage[symbol] = info
    cost_snapshot = {"schema_version": "execution_cost_snapshot_v1", "source": "FALLBACK_CONSERVATIVE", "fees_bps_per_side": {s: {"maker": 2.0, "taker": 5.0} for s in SYMBOLS}, "slippage_calibration": "causal_5m_range_participation_v1", "funding": "historical_signed", "fallback_used": True, "warning": "Binance account fee API was not queried; conservative 5 bps taker/side is used.", "generated_at": pd.Timestamp.now(tz="UTC").isoformat()}
    cost_snapshot["snapshot_hash"] = hashlib.sha256(json.dumps(cost_snapshot, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    cost_snapshot["snapshot_id"] = "ecs_" + cost_snapshot["snapshot_hash"][:16]
    candidate_outputs: dict[str, Any] = {}
    all_rows: list[pd.DataFrame] = []
    for candidate_id, spec in REFERENCES.items():
        raw, source = load_reference(candidate_id, spec)
        scenario_metrics: dict[str, Any] = {}
        scenario_frames: list[pd.DataFrame] = []
        for scenario in SCENARIOS:
            frame = scenario_rows(raw, candidate_id, spec["stop_bps"], scenario, contexts, funding)
            scenario_frames.append(frame)
            ok = frame.loc[frame.get("status", pd.Series(dtype=str)).eq("OK")] if "status" in frame else frame.iloc[0:0]
            total_rows = int(len(frame))
            evaluated_rows = int(len(ok))
            non_comparable_rows = total_rows - evaluated_rows
            scenario_result = metrics(frame) if evaluated_rows else None
            if len(ok):
                coverage = float(100.0 * ok["funding_covered"].mean()) if scenario["funding"] else 100.0
                comparable = non_comparable_rows == 0 and ((not scenario["funding"]) or coverage >= 99.0)
                scenario_metrics[scenario["id"]] = {"metrics": scenario_result, "funding_coverage_pct": coverage, "path_coverage_pct": float(100.0 * ok["path_complete"].mean()) if spec["stop_bps"] is not None else None, "source_trade_count": int(len(raw)), "total_rows": total_rows, "evaluated_trade_count": evaluated_rows, "non_comparable_count": non_comparable_rows, "coverage_pct": float(100.0 * evaluated_rows / len(raw)) if len(raw) else 0.0, "status": ("NON_COMPARABLE" if not comparable else ("POSITIVE_REFERENCE" if scenario_result["net_bps"] > 0 else "NEGATIVE_REFERENCE")), "validation_status": "DIAGNOSTIC_ONLY" if scenario["id"] == "S4_TAIL_200" else "ECONOMIC_REFERENCE", "bootstrap": block_bootstrap(frame, bootstrap_paths)}
            else:
                scenario_metrics[scenario["id"]] = {"status": "NON_COMPARABLE", "reason": "no valid rows", "source_trade_count": int(len(raw)), "total_rows": total_rows, "evaluated_trade_count": evaluated_rows, "non_comparable_count": non_comparable_rows, "coverage_pct": float(100.0 * evaluated_rows / len(raw)) if len(raw) else 0.0}
        scenarios_frame = pd.concat(scenario_frames, ignore_index=True)
        all_rows.append(scenarios_frame)
        s1 = scenarios_frame[scenarios_frame["scenario_id"].eq("S1_ACCOUNT_REALISTIC")]
        source_metrics = metrics(raw.rename(columns={"net_return_bps": "net_return_bps", "gross_return_bps": "gross_return_bps"}).assign(status="OK"))
        s1_coverage = float(scenario_metrics.get("S1_ACCOUNT_REALISTIC", {}).get("funding_coverage_pct", 0.0))
        candidate_outputs[candidate_id] = {"source": source, "source_metrics": source_metrics, "scenarios": scenario_metrics, "independent_signal": spec["independent"], "stop_declared": spec["stop_bps"] is not None, "economic_status": "ECONOMIC_NON_COMPARABLE_FUNDING_COVERAGE" if s1_coverage < 99.0 else ("ECONOMIC_DIAGNOSTIC_COMPLETE" if len(s1) else "NON_COMPARABLE")}
        (output_dir / f"{candidate_id.lower()}_diagnostic.json").write_text(json.dumps(candidate_outputs[candidate_id], ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        (output_dir / f"{candidate_id.lower()}_summary.md").write_text(render_candidate_md(candidate_id, candidate_outputs[candidate_id]), encoding="utf-8")
    ledger = pd.concat(all_rows, ignore_index=True)
    ledger_path = output_dir / "scenario_trades.parquet"
    ledger.to_parquet(ledger_path, index=False)
    snapshot_path = output_dir / "execution_cost_snapshot.json"
    snapshot_path.write_text(json.dumps(cost_snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lineage = {"schema_version": "three_reference_validation_lineage_v1", "code_version": VERSION, "context_5m": context_lineage, "funding": funding_lineage, "source_artifacts": {cid: {"path": v["source"]["path"], "sha256": v["source"]["sha256"]} for cid, v in candidate_outputs.items()}, "cost_snapshot": {"path": rel(snapshot_path), "sha256": sha256(snapshot_path)}}
    lineage_path = output_dir / "lineage.json"
    lineage_path.write_text(json.dumps(lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"schema_version": VERSION, "generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "scope": {"start": START.isoformat(), "end": END.isoformat(), "train_end": TRAIN_END.isoformat(), "symbols": list(SYMBOLS), "timeframe": "1h", "economic_context": "5m"}, "candidate_count": len(candidate_outputs), "candidates": candidate_outputs, "artifacts": {"scenario_trades": {"path": rel(ledger_path), "sha256": sha256(ledger_path)}, "execution_cost_snapshot": {"path": rel(snapshot_path), "sha256": sha256(snapshot_path)}, "lineage": {"path": rel(lineage_path), "sha256": sha256(lineage_path)}}, "decision": "RESEARCH_MORE", "live_eligibility": "BLOCKED", "observation_permission": "NOT_GRANTED", "warnings": ["Source trade ledgers are economic inputs, not independent signal implementations.", "S0–S4 replay is candidate-level; synchronous portfolio mark-to-market and untouched holdout are not validated.", "Funding and fees use conservative fallback where account-specific fee API was not queried."]}
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(render_readme(summary), encoding="utf-8")
    return summary


def render_candidate_md(candidate_id: str, value: Mapping[str, Any]) -> str:
    lines = [f"# {candidate_id}", "", f"Economic status: **{value['economic_status']}**", f"Independent signal: **{value['independent_signal']['status']}** — {value['independent_signal']['reason']}", "", "| Scenario | Trades | Net bps | PF | Max DD bps | Coverage |", "|---|---:|---:|---:|---:|---:|"]
    for sid, result in value["scenarios"].items():
        m = result.get("metrics", {})
        lines.append(f"| {sid} | {m.get('trade_count', 0)} | {m.get('net_bps', 0):,.2f} | {m.get('profit_factor') if m.get('profit_factor') is not None else '—'} | {m.get('max_dd_bps', 0):,.2f} | {result.get('funding_coverage_pct', '—')} |")
    lines.extend(["", "Bu tablo ekonomik maliyet duyarlılığıdır; kalite/pass veya shadow/live izni değildir.", ""])
    return "\n".join(lines)


def render_readme(summary: Mapping[str, Any]) -> str:
    lines = ["# Three-reference independent/economic validation", "", "Decision: **RESEARCH_MORE**; live eligibility: **BLOCKED**.", "", "The economic replay is complete for the three immutable references. No candidate was promoted, repackaged, or added to shadow.", "", "Independent signal status is deliberately fail-closed: a materialised ledger or same-family replay cannot prove an independent signal implementation.", "", "| Candidate | Economic | Independent signal |", "|---|---|---|"]
    for cid, data in summary["candidates"].items():
        lines.append(f"| `{cid}` | {data['economic_status']} | {data['independent_signal']['status']} |")
    lines.extend(["", "S1 uses conservative 5 bps taker fee/side, causal 5m slippage and historical signed funding. S2–S4 add latency and hostile round-trip cost floors. Bootstrap is candidate-level diagnostic only.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "analysis/reports/three_reference_validation_v1"))
    parser.add_argument("--bootstrap-paths", type=int, default=10000)
    args = parser.parse_args()
    summary = run(Path(args.output_dir).resolve(), bootstrap_paths=int(args.bootstrap_paths))
    print(json.dumps({"decision": summary["decision"], "output_dir": args.output_dir, "candidates": list(summary["candidates"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
