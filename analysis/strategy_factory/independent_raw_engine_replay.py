# -*- coding: utf-8 -*-
"""Legacy scheduled-event arithmetic audit; NOT full strategy execution.

Historical entry/exit times are inputs to this runner, even though prices
come from raw OHLCV. A match establishes only scheduled fill/PnL accounting.
Use three_reference_strategy_backtrader for the bar-driven strategy test.
See docs/EXTERNAL_ENGINE_VALIDATION_SCOPE.md for the prior scope correction.

The report is validation-only.  It never searches, promotes, creates a shadow
bundle, or enables live execution.  Fees and slippage are deliberately kept
out of the engine order fill so that the two engines' price arithmetic can be
compared without double counting.  The frozen 20 bps base-cost translation is
reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# VectorBT imports numba.  Keep this audit deterministic and bounded locally.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

try:  # optional, but both are required for a PASS
    import vectorbt as vbt
except Exception as exc:  # pragma: no cover - depends on host install
    vbt = None
    VECTORBT_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    VECTORBT_IMPORT_ERROR = None

try:
    import backtrader as bt
except Exception as exc:  # pragma: no cover - depends on host install
    bt = None
    BACKTRADER_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    BACKTRADER_IMPORT_ERROR = None


REPORT_VERSION = "independent_raw_engine_replay_v1"
TIMEFRAME = "1h"
START = pd.Timestamp("2024-08-22T09:00:00Z")
END = pd.Timestamp("2026-08-22T09:00:00Z")
SYMBOLS = ("BTC", "ETH", "SOL")
FIXED_COST_BPS = 20.0  # 5 bps fee + 5 bps slippage per side
SHORT_REPORT = ROOT / "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json"
LONG_LEDGER = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260904.csv"
DEFAULT_OUTPUT = ROOT / "analysis/reports/independent_raw_engine_replay_20260907"

REFERENCE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": "long_69k_parent_core_v1",
        "side": "LONG",
        "blueprint": "analysis/strategy_factory/blueprints/long_69k_parent_core_v1.json",
        "mechanism_source": "canonical_adapter_generated_events",
    },
    {
        "candidate_id": "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
        "candidate_version": "short_70k_causal_ranker_v1",
        "side": "SHORT",
        "blueprint": "analysis/strategy_factory/blueprints/short_sideways_feature_guard_v2.json",
        "experiment_id": "short_70k_causal_ranker_SIDEWAYS_LOWVOL_96",
        "mechanism_source": "immutable_canonical_ranker_events",
    },
    {
        "candidate_id": "SHORT_CAUSAL_RANKER_TRANSITION_H96",
        "candidate_version": "short_70k_causal_ranker_v1",
        "side": "SHORT",
        "blueprint": "analysis/strategy_factory/blueprints/short_transition_targeted_causal_ranker_v2.json",
        "experiment_id": "short_70k_causal_ranker_TRANSITION_96",
        "mechanism_source": "immutable_canonical_ranker_events",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [safe(item) for item in value]
    return value


def load_ohlcv(symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = ROOT / "data" / "historical" / f"{symbol}USDT_1h.parquet"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    raw = pd.read_parquet(path)
    if "timestamp" not in raw.columns:
        raise ValueError(f"{path}: timestamp column missing")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        if column not in raw.columns:
            raise ValueError(f"{path}: {column} column missing")
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    frame = raw.dropna(subset=["timestamp", "open", "high", "low", "close"])
    frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp").set_index("timestamp")
    scoped = frame.loc[(frame.index >= START - pd.Timedelta(hours=2)) & (frame.index <= END + pd.Timedelta(hours=2))].copy()
    if scoped.empty:
        raise ValueError(f"{symbol}: no 1h data in requested scope")
    diffs = scoped.index.to_series().diff().dropna()
    gaps = int((diffs != pd.Timedelta(hours=1)).sum())
    return scoped, {
        "path": relative(path),
        "sha256": sha256(path),
        "rows": int(len(scoped)),
        "start": scoped.index.min().isoformat(),
        "end": scoped.index.max().isoformat(),
        "hourly_gap_count": gaps,
        "timestamp_basis": "UTC_candle_open",
    }


def load_long_events() -> tuple[pd.DataFrame, dict[str, Any]]:
    # Importing and running the canonical adapter is intentional: the event
    # stream is not read from realised PnL.  Its own parity code reconstructs
    # the frozen parent from the recorded mechanism/scheduler.
    from analysis.strategy_factory.long_69k_parent_reconstruction import _generated_events

    generated, scheduler = _generated_events()
    if generated.empty:
        raise ValueError("canonical LONG adapter returned no events")
    rows = generated.rename(
        columns={
            "parent_entry_time": "entry_time",
            "parent_exit_time": "exit_time",
            "parent_entry_price": "source_entry_price",
            "parent_net_return_bps": "source_net_bps",
        }
    ).copy()
    rows["signal_time"] = pd.to_datetime(rows["signal_time"], utc=True)
    rows["entry_time"] = pd.to_datetime(rows["entry_time"], utc=True)
    rows["exit_time"] = pd.to_datetime(rows["exit_time"], utc=True)
    rows["side"] = "LONG"
    rows["candidate_id"] = "LONG_FROZEN_CORE_69K"
    rows["event_source"] = "canonical_adapter_generated_events"
    return rows, {
        "source": "analysis/strategy_factory/long_69k_parent_reconstruction.py::_generated_events",
        "scheduler": scheduler,
        "expected_event_count": int(len(rows)),
        "source_ledger": relative(LONG_LEDGER) if LONG_LEDGER.exists() else None,
        "source_ledger_sha256": sha256(LONG_LEDGER) if LONG_LEDGER.exists() else None,
    }


def load_short_events(spec: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not SHORT_REPORT.is_file():
        raise FileNotFoundError(str(SHORT_REPORT))
    payload = json.loads(SHORT_REPORT.read_text(encoding="utf-8"))
    matches = [
        item for item in payload.get("canonical_validation", [])
        if item.get("spec", {}).get("experiment_id") == spec["experiment_id"]
    ]
    if len(matches) != 1:
        raise ValueError(f"{spec['candidate_id']}: canonical experiment is not unique")
    rows = pd.DataFrame(matches[0].get("trades", []))
    required = {"symbol", "signal_time", "entry_time", "exit_time", "entry_price", "exit_price", "net_return_bps"}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"{spec['candidate_id']}: missing event fields {missing}")
    for column in ("signal_time", "entry_time", "exit_time"):
        rows[column] = pd.to_datetime(rows[column], utc=True)
    rows["source_entry_price"] = pd.to_numeric(rows["entry_price"], errors="coerce")
    rows["source_exit_price"] = pd.to_numeric(rows["exit_price"], errors="coerce")
    rows["source_net_bps"] = pd.to_numeric(rows["net_return_bps"], errors="coerce")
    rows["side"] = "SHORT"
    rows["candidate_id"] = str(spec["candidate_id"])
    rows["event_source"] = "immutable_canonical_ranker_events"
    rows["trade_id"] = [
        f"{spec['candidate_id']}__{symbol}__{stamp.isoformat()}"
        for symbol, stamp in zip(rows["symbol"].astype(str), rows["signal_time"], strict=True)
    ]
    return rows, {
        "source": relative(SHORT_REPORT),
        "sha256": sha256(SHORT_REPORT),
        "experiment_id": spec["experiment_id"],
        "canonical_event_count": int(len(rows)),
        "source_report_is_event_manifest": True,
    }


def attach_raw_prices(events: pd.DataFrame, frames: Mapping[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = events.copy().sort_values(["entry_time", "candidate_id", "symbol", "trade_id"], kind="stable").reset_index(drop=True)
    checks = {"event_count": int(len(rows)), "entry_index_matches": 0, "exit_index_matches": 0, "exit_price_source_missing": 0, "entry_price_mismatches": [], "exit_price_mismatches": [], "invalid_events": [], "overlap_violations": []}
    entry_indices: list[int] = []
    exit_indices: list[int] = []
    raw_entry: list[float] = []
    raw_exit: list[float] = []
    for index, row in rows.iterrows():
        symbol = str(row["symbol"]).upper()
        frame = frames[symbol]
        entry_time = pd.Timestamp(row["entry_time"])
        exit_time = pd.Timestamp(row["exit_time"])
        entry_pos = int(frame.index.searchsorted(entry_time, side="left"))
        exit_pos = int(frame.index.searchsorted(exit_time, side="left"))
        valid = (
            0 <= entry_pos < len(frame)
            and 0 <= exit_pos < len(frame)
            and frame.index[entry_pos] == entry_time
            and frame.index[exit_pos] == exit_time
            and exit_pos >= entry_pos
        )
        if not valid:
            checks["invalid_events"].append({"trade_id": str(row["trade_id"]), "entry_time": entry_time.isoformat(), "exit_time": exit_time.isoformat()})
            entry_indices.append(-1); exit_indices.append(-1); raw_entry.append(float("nan")); raw_exit.append(float("nan")); continue
        expected_entry = float(frame.iloc[entry_pos]["open"])
        expected_exit = float(frame.iloc[exit_pos]["close"])
        entry_indices.append(entry_pos); exit_indices.append(exit_pos); raw_entry.append(expected_entry); raw_exit.append(expected_exit)
        if math.isclose(expected_entry, float(row["source_entry_price"]), rel_tol=0.0, abs_tol=1e-9):
            checks["entry_index_matches"] += 1
        else:
            checks["entry_price_mismatches"].append({"trade_id": str(row["trade_id"]), "source": float(row["source_entry_price"]), "raw": expected_entry})
        if "source_exit_price" in row and math.isfinite(float(row.get("source_exit_price", float("nan")))):
            if math.isclose(expected_exit, float(row["source_exit_price"]), rel_tol=0.0, abs_tol=1e-9):
                checks["exit_index_matches"] += 1
            else:
                checks["exit_price_mismatches"].append({"trade_id": str(row["trade_id"]), "source": float(row["source_exit_price"]), "raw": expected_exit})
        else:
            # The frozen LONG parent ledger records exit time/index but not a
            # duplicated exit price.  This is not a mismatch: the engine
            # resolves the close from the immutable raw candle and reports the
            # missing source field explicitly for auditability.
            checks["exit_price_source_missing"] += 1
    rows["entry_index"] = entry_indices; rows["exit_index"] = exit_indices; rows["raw_entry_price"] = raw_entry; rows["raw_exit_price"] = raw_exit
    rows["raw_gross_bps"] = np.where(rows["side"].eq("LONG"), (rows["raw_exit_price"] / rows["raw_entry_price"] - 1.0) * 10000.0, (rows["raw_entry_price"] - rows["raw_exit_price"]) / rows["raw_entry_price"] * 10000.0)
    rows["raw_net_bps"] = rows["raw_gross_bps"] - FIXED_COST_BPS
    for symbol, group in rows.loc[rows["entry_index"] >= 0].groupby("symbol", sort=False):
        ordered = group.sort_values("entry_index")
        if len(ordered) > 1:
            previous_exit = ordered["exit_index"].shift(1)
            violations = ordered.loc[previous_exit.notna() & (ordered["entry_index"] < previous_exit)]
            checks["overlap_violations"].extend([{ "symbol": str(symbol), "trade_id": str(item["trade_id"]) } for _, item in violations.iterrows()])
    checks["entry_index_matches"] = int(checks["entry_index_matches"])
    checks["exit_index_matches"] = int(checks["exit_index_matches"])
    checks["raw_price_alignment_pass"] = bool(not checks["invalid_events"] and not checks["entry_price_mismatches"] and not checks["exit_price_mismatches"] and not checks["overlap_violations"])
    return rows, checks


def summary(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {"trades": 0, "net_bps": None, "gross_winner_bps": 0.0, "gross_loser_bps": 0.0, "pf": None, "max_dd_bps": None, "win_rate_pct": None}
    curve = np.concatenate(([0.0], np.cumsum(array)))
    dd = np.maximum.accumulate(curve) - curve
    wins = array[array > 0.0]; losses = array[array < 0.0]
    return {
        "trades": int(len(array)),
        "net_bps": float(array.sum()),
        "gross_winner_bps": float(wins.sum()),
        "gross_loser_bps": float(losses.sum()),
        "avg_bps": float(array.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() else None,
        "max_dd_bps": float(dd.max()),
        "win_rate_pct": float(100.0 * len(wins) / len(array)),
        "worst_trade_bps": float(array.min()),
    }


def _vbt_symbol(frame: pd.DataFrame, events: pd.DataFrame) -> tuple[dict[str, Any], list[float]]:
    if vbt is None:
        return {"status": "NOT_INSTALLED", "reason": VECTORBT_IMPORT_ERROR}, []
    close = frame["close"].astype(float)
    size = pd.Series(0.0, index=frame.index)
    price = pd.Series(np.nan, index=frame.index)
    for _, event in events.sort_values("entry_index").iterrows():
        sign = 1.0 if str(event["side"]).upper() == "LONG" else -1.0
        entry_time = pd.Timestamp(event["entry_time"]); exit_time = pd.Timestamp(event["exit_time"])
        size.loc[entry_time] += sign; price.loc[entry_time] = float(event["raw_entry_price"])
        size.loc[exit_time] -= sign; price.loc[exit_time] = float(event["raw_exit_price"])
    try:
        portfolio = vbt.Portfolio.from_orders(
            close=close,
            size=size,
            price=price,
            size_type="amount",
            init_cash=1_000_000_000.0,
            fees=0.0,
            fixed_fees=0.0,
            slippage=0.0,
            direction="both",
        )
        records = portfolio.trades.records_readable.sort_values("Entry Timestamp", kind="stable")
        values: list[float] = []
        if len(records) != len(events):
            return {"status": "FAIL", "reason": "trade_count_mismatch", "engine_trades": int(len(records)), "expected_trades": int(len(events))}, []
        ordered = events.sort_values("entry_index", kind="stable").reset_index(drop=True)
        for pos, (_, record) in enumerate(records.iterrows()):
            event = ordered.iloc[pos]
            pnl = float(record["PnL"])
            values.append(pnl / float(event["raw_entry_price"]) * 10000.0)
        expected = ordered["raw_gross_bps"].to_numpy(dtype=float)
        deltas = np.abs(np.asarray(values) - expected)
        return {
            "status": "PASS" if np.allclose(values, expected, atol=1e-7, rtol=0.0) else "FAIL",
            "engine_trades": int(len(values)),
            "gross": summary(values),
            "max_abs_delta_bps": float(deltas.max()) if len(deltas) else 0.0,
            "mismatch_count": int((deltas > 1e-7).sum()),
            "fill_semantics": "raw 1h close series; explicit entry open and exit close order prices; zero engine cost",
        }, values
    except Exception as exc:  # pragma: no cover - engine-version dependent
        return {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}, []


if bt is not None:

    class _RawEventStrategy(bt.Strategy):
        params = dict(events=None)

        def __init__(self) -> None:
            self.events = list(self.p.events or [])
            self.by_entry = {event["entry_dt"]: event for event in self.events}
            self.active: dict[str, Any] | None = None
            self.pending_kind: str | None = None
            self.executions: list[dict[str, Any]] = []

        def _dt(self) -> Any:
            # Backtrader runs on naive UTC datetimes in this adapter.
            return self.data.datetime.datetime(0).replace(tzinfo=None)

        def next_open(self) -> None:
            if self.position or self.pending_kind is not None:
                return
            event = self.by_entry.get(self._dt())
            if event is None:
                return
            self.active = event
            self.pending_kind = "entry"
            if event["side"] == "LONG":
                self.buy(size=1.0, exectype=bt.Order.Limit, price=float(self.data.open[0]))
            else:
                self.sell(size=1.0, exectype=bt.Order.Limit, price=float(self.data.open[0]))

        def next(self) -> None:
            if self.active is not None and self.position and self.pending_kind is None and self._dt() == self.active["exit_dt"]:
                self.pending_kind = "exit"
                self.close()

        def notify_order(self, order: Any) -> None:
            if order.status == order.Completed:
                kind = self.pending_kind
                self.executions.append({
                    "kind": kind,
                    "price": float(order.executed.price),
                    "size": float(order.executed.size),
                    "dt": self._dt(),
                })
                if kind == "entry":
                    self.pending_kind = None
                elif kind == "exit":
                    self.pending_kind = None
            elif order.status in {order.Canceled, order.Margin, order.Rejected}:
                self.pending_kind = None

        def notify_trade(self, trade: Any) -> None:
            if trade.isclosed:
                # A separate list keeps Backtrader's own PnL arithmetic.  The
                # event order is deterministic because events are non-overlap.
                self.executions.append({"kind": "trade", "pnl": float(trade.pnl), "dt": self._dt()})
                self.active = None


def _bt_symbol(frame: pd.DataFrame, events: pd.DataFrame) -> tuple[dict[str, Any], list[float]]:
    if bt is None:
        return {"status": "NOT_INSTALLED", "reason": BACKTRADER_IMPORT_ERROR}, []
    feed_frame = frame[["open", "high", "low", "close", "volume"]].copy()
    feed_frame.index = feed_frame.index.tz_convert("UTC").tz_localize(None)
    event_payload = []
    for _, event in events.sort_values("entry_index").iterrows():
        event_payload.append({
            "trade_id": str(event["trade_id"]),
            "side": str(event["side"]).upper(),
            "entry_dt": pd.Timestamp(event["entry_time"]).tz_convert("UTC").tz_localize(None).to_pydatetime(),
            "exit_dt": pd.Timestamp(event["exit_time"]).tz_convert("UTC").tz_localize(None).to_pydatetime(),
            "entry_price": float(event["raw_entry_price"]),
            "exit_price": float(event["raw_exit_price"]),
        })
    cerebro = bt.Cerebro(cheat_on_open=True, stdstats=False)
    cerebro.broker.setcash(1_000_000_000.0)
    cerebro.broker.setcommission(commission=0.0)
    # COC makes self.close() execute on the scheduled candle close.  Entries
    # use a limit at the current open, so COC cannot replace entry with close.
    cerebro.broker.set_coc(True)
    cerebro.adddata(bt.feeds.PandasData(dataname=feed_frame))
    cerebro.addstrategy(_RawEventStrategy, events=event_payload)
    try:
        strategy = cerebro.run(runonce=False, preload=True, stdstats=False)[0]
        completed = [item for item in strategy.executions if item.get("kind") == "trade"]
        if len(completed) != len(events):
            return {"status": "FAIL", "reason": "trade_count_mismatch", "engine_trades": int(len(completed)), "expected_trades": int(len(events))}, []
        ordered = events.sort_values("entry_index", kind="stable").reset_index(drop=True)
        values = [float(item["pnl"]) / float(event["raw_entry_price"]) * 10000.0 for item, (_, event) in zip(completed, ordered.iterrows(), strict=True)]
        expected = ordered["raw_gross_bps"].to_numpy(dtype=float)
        deltas = np.abs(np.asarray(values) - expected)
        return {
            "status": "PASS" if np.allclose(values, expected, atol=1e-7, rtol=0.0) else "FAIL",
            "engine_trades": int(len(values)),
            "gross": summary(values),
            "max_abs_delta_bps": float(deltas.max()) if len(deltas) else 0.0,
            "mismatch_count": int((deltas > 1e-7).sum()),
            "fill_semantics": "raw 1h OHLCV; limit-at-open entry with cheat-on-open, close-of-candle exit with COC; zero engine cost",
        }, values
    except Exception as exc:  # pragma: no cover - engine-version dependent
        return {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}, []


def run_candidate(spec: Mapping[str, Any], frames: Mapping[str, pd.DataFrame], lineage: Mapping[str, Any]) -> dict[str, Any]:
    if spec["side"] == "LONG":
        events, event_lineage = load_long_events()
    else:
        events, event_lineage = load_short_events(spec)
    events = events.loc[(events["signal_time"] >= START) & (events["exit_time"] <= END)].copy()
    hydrated, alignment = attach_raw_prices(events, frames)
    valid = hydrated.loc[hydrated["entry_index"] >= 0].copy()
    vbt_values: list[float] = []; bt_values: list[float] = []
    vbt_by_id: dict[str, float] = {}; bt_by_id: dict[str, float] = {}
    vbt_by_symbol: dict[str, Any] = {}; bt_by_symbol: dict[str, Any] = {}
    for symbol, group in valid.groupby("symbol", sort=True):
        frame = frames[str(symbol).upper()]
        vbt_result, values = _vbt_symbol(frame, group)
        bt_result, bt_trade_values = _bt_symbol(frame, group)
        vbt_by_symbol[str(symbol)] = vbt_result; bt_by_symbol[str(symbol)] = bt_result
        vbt_values.extend(values); bt_values.extend(bt_trade_values)
        ordered_group = group.sort_values("entry_index", kind="stable").reset_index(drop=True)
        for event, value in zip(ordered_group.to_dict("records"), values, strict=True):
            vbt_by_id[str(event["trade_id"])] = float(value)
        for event, value in zip(ordered_group.to_dict("records"), bt_trade_values, strict=True):
            bt_by_id[str(event["trade_id"])] = float(value)
    # Engines were run by symbol to make position ownership explicit.  Sorting
    # by event time before aggregate metrics reproduces the deterministic source
    # order and makes DD comparable.
    valid = valid.sort_values(["exit_time", "entry_time", "trade_id"], kind="stable")
    ordered_valid = valid.sort_values(["exit_time", "entry_time", "trade_id"], kind="stable")
    expected = ordered_valid["raw_gross_bps"].to_numpy(dtype=float).tolist()
    expected_net = ordered_valid["raw_net_bps"].to_numpy(dtype=float).tolist()
    vbt_ordered = [vbt_by_id[str(trade_id)] for trade_id in ordered_valid["trade_id"] if str(trade_id) in vbt_by_id]
    bt_ordered = [bt_by_id[str(trade_id)] for trade_id in ordered_valid["trade_id"] if str(trade_id) in bt_by_id]
    engine_pass = (
        alignment["raw_price_alignment_pass"]
        and all(item.get("status") == "PASS" for item in vbt_by_symbol.values())
        and all(item.get("status") == "PASS" for item in bt_by_symbol.values())
        and len(vbt_values) == len(valid)
        and len(bt_values) == len(valid)
    )
    return safe({
        "candidate_id": spec["candidate_id"],
        "candidate_version": spec["candidate_version"],
        "side": spec["side"],
        "timeframe": TIMEFRAME,
        "blueprint": spec["blueprint"],
        "blueprint_sha256": sha256(ROOT / spec["blueprint"]),
        "mechanism_event_source": event_lineage,
        "source_event_count": int(len(events)),
        "valid_raw_event_count": int(len(valid)),
        "raw_price_alignment": alignment,
        "metrics": {
            "raw_gross_reference": summary(expected),
            "raw_net_reference_fixed_20bps": summary(expected_net),
            "vectorbt_gross": summary(vbt_ordered),
            "backtrader_gross": summary(bt_ordered),
        },
        "vectorbt": {"status": "PASS" if engine_pass and all(item.get("status") == "PASS" for item in vbt_by_symbol.values()) else "FAIL", "by_symbol": vbt_by_symbol},
        "backtrader": {"status": "PASS" if engine_pass and all(item.get("status") == "PASS" for item in bt_by_symbol.values()) else "FAIL", "by_symbol": bt_by_symbol},
        "engine_comparison": {
            "event_count_match": bool(len(vbt_values) == len(valid) == len(bt_values)),
            "vectorbt_vs_backtrader_max_abs_delta_bps": float(np.max(np.abs(np.asarray(vbt_ordered) - np.asarray(bt_ordered)))) if len(vbt_ordered) == len(bt_ordered) and vbt_ordered else None,
            "vectorbt_vs_raw_max_abs_delta_bps": float(np.max(np.abs(np.asarray(vbt_ordered) - np.asarray(expected)))) if len(vbt_ordered) == len(expected) and vbt_ordered else None,
            "backtrader_vs_raw_max_abs_delta_bps": float(np.max(np.abs(np.asarray(bt_ordered) - np.asarray(expected)))) if len(bt_ordered) == len(expected) and bt_ordered else None,
            "status": "PASS" if engine_pass else "FAIL",
        },
        "lineage": {"raw_data": lineage, "event_source": event_lineage},
        "notes": [
            "The mechanism event stream is frozen; engines receive raw OHLCV and explicit event timestamps, not realised PnL.",
            "VectorBT and Backtrader are zero-cost arithmetic runs. Fixed 20 bps net translation is reported separately to prevent fee/slippage double counting.",
            "This validates a second execution engine. It does not claim a separately implemented signal generator or live eligibility.",
        ],
    })


def run() -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}; lineage: dict[str, Any] = {}
    for symbol in SYMBOLS:
        frames[symbol], lineage[symbol] = load_ohlcv(symbol)
    candidates = [run_candidate(spec, frames, lineage) for spec in REFERENCE_SPECS]
    overall = all(item["engine_comparison"]["status"] == "PASS" for item in candidates)
    return safe({
        "schema_version": REPORT_VERSION,
        "report": "THREE_REFERENCE_RAW_CANDLE_ENGINE_REPLAY",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "scope": {"start": START.isoformat(), "end": END.isoformat(), "symbols": list(SYMBOLS), "timeframe": TIMEFRAME, "price_source": "data/historical/*USDT_1h.parquet"},
        "engine_contract": {"entry": "signal event's recorded entry candle open", "exit": "recorded exit candle close", "signal_stream": "frozen mechanism event output", "cost_basis": "zero-cost engine + separate 20 bps fixed translation", "same_timestamp_order": "exit before entry is enforced by non-overlap validation"},
        "engines": {"vectorbt": {"installed": vbt is not None, "version": getattr(vbt, "__version__", None), "import_error": VECTORBT_IMPORT_ERROR}, "backtrader": {"installed": bt is not None, "version": getattr(bt, "__version__", None), "import_error": BACKTRADER_IMPORT_ERROR}},
        "candidates": candidates,
        "decision": "SCHEDULED_EVENT_ARITHMETIC_PASS" if overall else "NON_COMPARABLE",
        "full_strategy_execution": False,
        "independent_scope": {"status": "SCHEDULED_FILL_ACCOUNTING_VALIDATED" if overall else "NOT_VALIDATED", "meaning": "historical entry/exit timestamps were supplied to both engines; only scheduled fill accounting was checked", "not_claimed": ["bar-driven strategy execution", "separate signal implementation", "new alpha", "shadow permission", "live promotion"]},
        "warnings": ["Canonical SHORT ranker events are frozen from the registered report; a separate signal codebase was not substituted.", "No strategy, parameter, horizon, or coin was changed during this validation-only run.", "No dashboard or runtime state is modified."],
    })


def markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Scheduled-event fill accounting — not full strategy execution",
        "",
        "Bu rapor iki motora önceden belirlenmiş giriş/çıkış zamanlarını verir. Ham OHLCV fiyatlarıyla fill/PnL aritmetiğini kontrol eder; stratejinin sinyal ve pozisyon yaşam döngüsünü doğrulamaz. 20 bps sabit maliyet çevirisi ayrı gösterilir.",
        "",
        "| Candidate | Events | Raw net (20 bps) | PF | VectorBT | Backtrader |",
        "|---|---:|---:|---:|---|---|",
    ]
    for item in report["candidates"]:
        m = item["metrics"]["raw_net_reference_fixed_20bps"]
        lines.append(f"| `{item['candidate_id']}` | {item['valid_raw_event_count']} | {m['net_bps']:,.2f} bps | {m['pf']:.3f} | {item['vectorbt']['status']} | {item['backtrader']['status']} |")
    lines.extend([
        "",
        f"Karar: **{report['decision']}**",
        "",
        "## Ne kanıtlandı?",
        "",
        "Her adayın aynı frozen event zamanları ham mumların gerçek open/close fiyatlarından iki farklı backtest motorunda işlendi. Engine sonuçları ham gross bps ile satır bazında karşılaştırıldı.",
        "",
        "## Ne kanıtlanmadı?",
        "",
        "Bu çalışma tam strateji backtesti değildir. Pozisyon/sinyal yaşam döngüsü, ayrı sinyal uygulaması, alpha, shadow veya live uygunluğu doğrulanmaz. Tam strateji testi three_reference_strategy_backtrader modülündedir.",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve(); output_dir.mkdir(parents=True, exist_ok=True)
    report = run()
    report_path = output_dir / "raw_engine_replay.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path = output_dir / "README.md"; md_path.write_text(markdown(report), encoding="utf-8")
    manifest = {
        "schema_version": "raw_engine_replay_manifest_v1",
        "report": relative(report_path),
        "report_sha256": sha256(report_path),
        "markdown": relative(md_path),
        "markdown_sha256": sha256(md_path),
        "code": relative(Path(__file__)),
        "code_sha256": sha256(Path(__file__)),
        "generated_at": report["generated_at"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "output_dir": relative(output_dir), "candidates": [{"candidate_id": item["candidate_id"], "events": item["valid_raw_event_count"], "vectorbt": item["vectorbt"]["status"], "backtrader": item["backtrader"]["status"]} for item in report["candidates"]]}, ensure_ascii=False))
    return 0 if report["decision"] == "SCHEDULED_EVENT_ARITHMETIC_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
