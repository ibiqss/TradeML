"""Bar-driven Backtrader strategy, not a replay of preselected trades.

Input contains OHLCV and contemporaneous setup/context lines ONLY. Orders,
position ownership, delayed entries, horizon extensions and loss pauses are
owned here. Historical trade ledgers are deliberately not an input.
The optional legacy reservation scheduler preserves the LONG research recipe's
opportunity clock even for paused/skipped opportunities; it is not a fill.
"""
from __future__ import annotations

from collections import deque
from datetime import timezone as _timezone
import hashlib
import math
from collections.abc import Mapping
from numbers import Real

import backtrader as bt
import numpy as np
import pandas as pd


class SetupFeed(bt.feeds.PandasDirectData):
    lines = ("setup", "oi6", "shock", "context_available")
    # Dataframe columns are explicitly ordered in run_engine. The official
    # tuple feed avoids hundreds of thousands of pandas scalar extractions.
    params = (("datetime", 0), ("open", 1), ("high", 2), ("low", 3),
              ("close", 4), ("volume", 5), ("openinterest", -1),
              ("setup", 6), ("oi6", 7), ("shock", 8),
              ("context_available", 9))


def utc(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


_HOUR = pd.Timedelta(hours=1)
_ISO = {}


def _iso(stamp):
    """``stamp.isoformat()``, remembered for UTC instants (the same bar instants are formatted many times)."""
    if stamp.tzinfo is not _timezone.utc:
        return stamp.isoformat()
    text = _ISO.get(stamp.value)
    if text is None:
        if len(_ISO) > 1_000_000:
            _ISO.clear()
        text = _ISO[stamp.value] = stamp.isoformat()
    return text


class ReferenceStrategy(bt.Strategy):
    params = dict(side="SHORT", delay=0, horizon=96, extensions=None,
                  loss_pause=False, legacy_reservations=False, cost_bps=20.0,
                  exit_mode="close", notional=1000.0, signal_policies=None)

    def __init__(self):
        self.active = {}
        self.pending = {}
        self.real = {}
        self.cooldown = {}
        self.losses = deque()
        self.pause_until = pd.Timestamp.min.tz_localize("UTC")
        self.rows = []
        self.audit = []
        self.decisions = []
        self.orders = []
        self.errors = []
        self.last_seen = {}

    def stamp(self, data):
        return utc(bt.num2date(data.datetime[0]))

    def log(self, event, symbol, timestamp, **values):
        self.audit.append(dict(event=event, symbol=symbol, time=timestamp.isoformat(), **values))

    def notify_order(self, order):
        if order.status in (order.Submitted, order.Accepted):
            return
        symbol = order.data._name
        stamp = utc(bt.num2date(order.executed.dt)) if order.executed.dt else self.stamp(order.data)
        signal_time = (order.info.get("signal_time") if order.info.get("kind") == "entry"
                       else self.real.get(symbol, {}).get("signal_time"))
        self.orders.append(dict(symbol=symbol, kind=order.info.get("kind"), status=order.getstatusname(),
                                time=stamp.isoformat(), price=float(order.executed.price), size=float(order.executed.size),
                                signal_time=signal_time))
        if order.status != order.Completed:
            self.errors.append(f"{symbol}: {order.getstatusname()}")
            self.env.runstop()
            return
        if order.info.get("kind") == "entry":
            self.real[symbol] = dict(signal_time=order.info.signal_time, entry_time=stamp.isoformat(),
                                     entry_price=float(order.executed.price), size=abs(float(order.executed.size)))
            if self.p.signal_policies is not None:
                self.real[symbol].update(order.info.rule_component)
        elif order.info.get("kind") == "exit":
            row = self.real.pop(symbol)
            direction = 1 if self.p.side == "LONG" else -1
            exit_price = float(order.executed.price)
            gross = direction * (exit_price / row["entry_price"] - 1) * 10000
            row.update(symbol=symbol, side=self.p.side, exit_time=stamp.isoformat(), exit_price=exit_price,
                       gross_return_bps=gross, cost_bps=self.p.cost_bps,
                       net_return_bps=gross-self.p.cost_bps, exit_reason=order.info.reason,
                       bars_held=int(order.info.bars_held), outcome_available_at=(stamp + pd.Timedelta(hours=1 if order.info.close_fill else 0)).isoformat())
            self.rows.append(row)
            available = utc(row["outcome_available_at"])
            if self.p.loss_pause and row["net_return_bps"] < 0:
                self.losses.append(available)
                self.losses = deque(sorted(t for t in self.losses if t >= available-pd.Timedelta(hours=48)))
                if len(self.losses) >= 2:
                    self.pause_until = max(self.pause_until, available+pd.Timedelta(hours=48))
                    self.log("pause", symbol, available, until=self.pause_until.isoformat())

    def prenext(self):
        # Backtrader otherwise skips candles before the last feed starts.
        # A candidate's earlier symbol candles still need decisions and may
        # open/close positions independently of later-starting feeds.
        self.next()

    def _owner_horizon(self, pending):
        """Base holding horizon of the position's owner (one shared horizon here)."""
        return self.p.horizon

    def _loss_pause_blocks(self, available):
        return self.p.loss_pause and available < self.pause_until

    def _extend_position(self, data, active, age, available):
        """Legacy behavior; the funded v8 override owns its actual position."""
        if age != self.p.horizon or not self.p.extensions or not bool(data.context_available[0]):
            return
        rule = self.p.extensions.get(data._name)
        context = dict(oi6=float(data.oi6[0]), shock=float(data.shock[0]),
                       close_ret_bps=(float(data.close[0])/active["entry_price"]-1)*10000)
        passed = bool(rule)
        for condition in (rule or {}).get("conditions", []):
            val = context.get(condition["feature"], float("nan"))
            passed &= math.isfinite(val) and (val >= condition["threshold"] if condition["operator"] == "ge" else val <= condition["threshold"])
        if passed:
            active["horizon"] = int(rule["horizon"])
            self.log("extension", data._name, available, real=active["real"], context=context, horizon=active["horizon"])

    def next(self):
        # Broker notifications for fills are delivered before next. No
        # hypothetical exit price or future winner/loser is used by the pause.
        for data in sorted(self.datas, key=lambda d: d._name):
            if len(data) == 0:
                continue
            symbol, i, now = data._name, len(data)-1, self.stamp(data)
            if self.last_seen.get(symbol) == i:
                continue
            self.last_seen[symbol] = i
            available = now+_HOUR
            pending = self.pending.get(symbol)
            if pending and i == pending["entry_i"]:
                if symbol in self.active:
                    raise RuntimeError("overlapping scheduler position")
                base = self._owner_horizon(pending)
                self.active[symbol] = dict(pending, entry_price=float(data.open[0]), horizon=base, base_horizon=base)
                del self.pending[symbol]

            active = self.active.get(symbol)
            if active:
                age = i-active["entry_i"]+1
                self._extend_position(data, active, age, available)
                if age == active["horizon"]:
                    if active["real"]:
                        if symbol not in self.real:
                            raise RuntimeError("missing broker position at horizon")
                        # A lifecycle signal exit (v8 v2 only) is decided at this
                        # close and therefore always fills at the next open.
                        signal_exit = active.get("exit_reason")
                        at_close = self.p.exit_mode == "close" and not signal_exit
                        self.close(data=data, coc=at_close, kind="exit", close_fill=at_close,
                                   reason=signal_exit or ("MAX_TIME_EXTENDED" if age > active["base_horizon"] else "MAX_TIME"),
                                   bars_held=age)
                    del self.active[symbol]

            # Record exactly one decision for every processed candle, including
            # absent setups and suppressed setups. Trade events alone cannot
            # reveal a missed signal while a position is open.
            decision, reason = "NO_SIGNAL", "setup_false"
            setup = bool(data.setup[0])
            context_available = bool(data.context_available[0])
            if not context_available:
                decision, reason = "BLOCKED", "required_context_unavailable"
            elif setup and i <= self.cooldown.get(symbol, -1):
                decision, reason = "BLOCKED", "scheduler_cooldown"
            # Each setup is evaluated at this bar's CLOSE, never on next_open.
            elif setup:
                due = i+self.p.delay+1
                # Legacy LONG has two opportunity clocks, independent of
                # whether a loss pause permits actual execution.
                if self.p.legacy_reservations:
                    self.cooldown[symbol] = i+self.p.delay+self.p.horizon
                active = self.active.get(symbol)
                overlaps = active and due <= active["entry_i"]+active["horizon"]-1
                if overlaps or symbol in self.pending or (symbol in self.real and not active):
                    decision, reason = "BLOCKED", "position_occupied"
                    self.log("position_block", symbol, available)
                else:
                    allowed = not self._loss_pause_blocks(available)
                    decision = "SIGNAL" if allowed else "BLOCKED"
                    reason = "scheduled" if allowed else "loss_pause"
                    self.log("signal", symbol, available, allowed=allowed, signal_time=now.isoformat())
                    if allowed or self.p.legacy_reservations:
                        self.pending[symbol] = dict(entry_i=due, signal_time=now.isoformat(), real=allowed)
                        if self.p.signal_policies is not None:
                            self.pending[symbol]["rule_component"] = self.p.signal_policies[symbol][now.isoformat()]
                        if not self.p.legacy_reservations:
                            self.cooldown[symbol] = due+self._owner_horizon(self.pending[symbol])-1

            pending = self.pending.get(symbol)
            if pending and pending["real"] and i == pending["entry_i"]-1:
                # Unit quantity, not wallet compounding: engine PnL is later
                # normalized by the actual entry notional for raw bps parity.
                policy = pending.get("rule_component")
                action = self.buy if (policy["side"] if policy else self.p.side) == "LONG" else self.sell
                extra = {"rule_component": policy} if policy else {}
                action(data=data, size=1.0, coc=False, kind="entry", signal_time=pending["signal_time"], **extra)
            self.decisions.append(dict(
                symbol=symbol, bar_open=_iso(now), bar_close=_iso(available),
                decision_at=_iso(available), decision=decision, reason=reason,
                setup=setup, availability_basis="bar-close-assumed",
            ))

    def stop(self):
        self.unfinished = dict(open=list(self.real), pending=[s for s,p in self.pending.items() if p["real"]],
                               broker_positions={d._name: self.getposition(d).size for d in self.datas if self.getposition(d).size})


_ENGINE_CONFIG_DEFAULTS = dict(side="SHORT", delay=0, horizon=96, extensions=None,
                               loss_pause=False, legacy_reservations=False,
                               cost_bps=20.0, exit_mode="close", notional=1000.0)
_ENGINE_CONFIG_KEYS = frozenset(_ENGINE_CONFIG_DEFAULTS)
_ENGINE_CONTEXT_COLUMNS = ("oi6", "shock")
_ENGINE_CONDITION_FEATURES = frozenset((*_ENGINE_CONTEXT_COLUMNS, "close_ret_bps"))


def _require_engine_int(value, label, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"invalid execution configuration: {label}")
    return int(value)


def _require_engine_real(value, label, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"invalid execution configuration: {label}")
    number = float(value)
    if not math.isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(f"invalid execution configuration: {label}")
    return number


def _validate_engine_config(config):
    unknown = sorted(set(config) - _ENGINE_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"invalid execution configuration: unknown parameter(s) {unknown}")
    effective = dict(_ENGINE_CONFIG_DEFAULTS, **config)
    if effective["side"] not in {"LONG", "SHORT", "MIXED"}:
        raise ValueError("invalid execution configuration: side")
    _require_engine_int(effective["delay"], "delay")
    horizon = _require_engine_int(effective["horizon"], "horizon", minimum=1)
    if effective["exit_mode"] not in {"close", "next_open"}:
        raise ValueError("invalid execution configuration: exit_mode")
    for name in ("loss_pause", "legacy_reservations"):
        if type(effective[name]) is not bool:
            raise ValueError(f"invalid execution configuration: {name}")
    _require_engine_real(effective["cost_bps"], "cost_bps", minimum=0.0)
    _require_engine_real(effective["notional"], "notional", minimum=0.0)

    extensions = effective["extensions"]
    if extensions is None:
        return
    if not isinstance(extensions, Mapping):
        raise ValueError("invalid execution configuration: extensions")
    for symbol, rule in extensions.items():
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("invalid execution configuration: extension symbol")
        if rule is None:
            continue
        if not isinstance(rule, Mapping):
            raise ValueError(f"invalid execution configuration: extension {symbol}")
        extension_horizon = _require_engine_int(rule.get("horizon"), f"extension {symbol} horizon", minimum=1)
        if extension_horizon < horizon:
            raise ValueError(f"invalid execution configuration: extension {symbol} horizon shorter than main horizon")
        conditions = rule.get("conditions", [])
        if not isinstance(conditions, (list, tuple)):
            raise ValueError(f"invalid execution configuration: extension {symbol} conditions")
        for condition in conditions:
            if not isinstance(condition, Mapping):
                raise ValueError(f"invalid execution configuration: extension {symbol} condition")
            if condition.get("feature") not in _ENGINE_CONDITION_FEATURES:
                raise ValueError(f"invalid execution configuration: extension {symbol} feature")
            if condition.get("operator") not in {"ge", "le"}:
                raise ValueError(f"invalid execution configuration: extension {symbol} operator")
            _require_engine_real(condition.get("threshold"), f"extension {symbol} threshold")


def _validated_engine_frame(symbol, source):
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("invalid execution input: symbol")
    if not isinstance(source, pd.DataFrame):
        raise ValueError(f"{symbol}: input frame must be a DataFrame")
    if not source.columns.is_unique:
        raise ValueError(f"{symbol}: input frame columns must be unique")
    columns = ["open", "high", "low", "close", "volume", "setup", "oi6", "shock"]
    missing = [column for column in columns if column not in source.columns]
    if missing:
        raise ValueError(f"{symbol}: input frame missing columns: {missing}")
    if source.empty:
        raise ValueError(f"{symbol}: input frame is empty")
    index = source.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError(f"{symbol}: index must be a timezone-aware UTC DatetimeIndex")
    if str(index.tz) != "UTC":
        raise ValueError(f"{symbol}: index must be UTC-normalized")
    if index.hasnans:
        raise ValueError(f"{symbol}: index contains NaT")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(f"{symbol}: unordered/duplicate candles")
    if not (index == index.floor("h")).all():
        raise ValueError(f"{symbol}: index is not hourly-normalized")
    if len(index) > 1 and not (index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{symbol}: candle gap")

    # Column access through an attrs-free view of the same data: pandas would
    # otherwise deep-copy the registered lifecycle metadata on every access.
    bare = pd.DataFrame(source, copy=False)
    frame = bare[columns].copy()
    frame.attrs = {}
    if "context_available" in bare.columns:
        context_values = bare["context_available"].tolist()
        if any(not isinstance(value, (bool, np.bool_)) for value in context_values):
            raise ValueError(f"{symbol}: context_available must contain only bool values")
        frame["context_available"] = np.asarray(context_values, dtype=bool)
    else:
        frame["context_available"] = np.ones(len(frame), dtype=bool)
    for column in ("open", "high", "low", "close", "volume", *_ENGINE_CONTEXT_COLUMNS):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            label = "context" if column in _ENGINE_CONTEXT_COLUMNS else column
            raise ValueError(f"{symbol}: invalid {label}")
    prices = frame[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if (prices <= 0).any():
        raise ValueError(f"{symbol}: invalid OHLC")
    if ((frame["high"] < frame[["open", "close"]].max(axis=1)) |
            (frame["low"] > frame[["open", "close"]].min(axis=1))).any():
        raise ValueError(f"{symbol}: invalid OHLC envelope")
    if (frame["volume"] <= 0).any():
        raise ValueError(f"{symbol}: invalid volume")
    if not frame["setup"].isin([0, 1, False, True]).all():
        raise ValueError(f"{symbol}: missing/invalid setup state")
    frame.index = index.tz_localize(None)
    return frame


def _update_input_hash(hasher, symbol, index, frame):
    encoded = symbol.encode("utf-8")
    hasher.update(len(encoded).to_bytes(4, "big"))
    hasher.update(encoded)
    hasher.update(len(index).to_bytes(8, "big"))
    hasher.update(np.asarray(index.asi8, dtype="<i8").tobytes())
    for column in ("open", "high", "low", "close", "volume", "setup", "oi6", "shock"):
        hasher.update(column.encode("ascii"))
        hasher.update(np.asarray(frame[column], dtype="<f8").tobytes())
    hasher.update(b"context_available")
    hasher.update(np.asarray(frame["context_available"], dtype=np.uint8).tobytes())


def hash_engine_inputs(frames):
    """Hash consumed columns plus explicitly opt-in v8 lifecycle inputs."""
    if not isinstance(frames, Mapping) or not frames:
        raise ValueError("invalid execution input: non-empty frame mapping required")
    hasher = hashlib.sha256()
    for symbol, source in sorted(frames.items()):
        frame = _validated_engine_frame(symbol, source)
        _update_input_hash(hasher, symbol, source.index, frame)
        if "rule_lifecycle_inputs" in source.attrs:
            from research.execution.rule_lifecycle_inputs import engine_metadata, canonical_bytes
            payload = canonical_bytes(engine_metadata(source))
            hasher.update(b"rule_lifecycle_inputs_v1")
            hasher.update(len(payload).to_bytes(8, "big"))
            hasher.update(payload)
    return hasher.hexdigest()


def run_engine(frames, **config):
    """No entry/exit ledger accepted; reject gaps and non-price inputs."""
    if not isinstance(frames, Mapping) or not frames:
        raise ValueError("invalid execution input: non-empty frame mapping required")
    _validate_engine_config(config)
    if any("rule_lifecycle_inputs" in frame.attrs for frame in frames.values()):
        raise ValueError("registered rule lifecycle requires the funded economic engine")
    if config.get("side") == "MIXED":
        raise ValueError("mixed rule portfolios require the funded economic engine")
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(100_000_000)
    cerebro.broker.set_coc(True)
    input_hasher = hashlib.sha256()
    expected_decision_keys = set()
    expected_decision_count = 0
    for symbol, source in sorted(frames.items()):
        frame = _validated_engine_frame(symbol, source)
        _update_input_hash(input_hasher, symbol, source.index, frame)
        expected_decision_count += len(source)
        expected_decision_keys.update((symbol, stamp.isoformat()) for stamp in source.index)
        cerebro.adddata(SetupFeed(dataname=frame), name=symbol)
    cerebro.addstrategy(ReferenceStrategy, **config)
    result = cerebro.run(runonce=False, preload=False)[0]
    if result.errors:
        raise RuntimeError(str(result.errors))
    actual_decision_keys = {(row["symbol"], row["bar_open"]) for row in result.decisions}
    if (len(result.decisions) != expected_decision_count
            or actual_decision_keys != expected_decision_keys):
        raise RuntimeError("incomplete or duplicate candle decision trace")
    # Backtrader's own realized cash movement must agree with order-price PnL.
    gross_cash = sum((r["exit_price"]-r["entry_price"])*r["size"]*(1 if r["side"] == "LONG" else -1) for r in result.rows)
    cash_delta = cerebro.broker.getvalue()-100_000_000
    return dict(trades=result.rows, events=result.audit, decisions=result.decisions,
                engine_input_hash=input_hasher.hexdigest(),
                orders=result.orders, unfinished=result.unfinished,
                broker_gross_cash_pnl=cash_delta, reconstructed_gross_cash_pnl=gross_cash,
                broker_cash_match=abs(cash_delta-gross_cash)<1e-5 if not result.unfinished["open"] else None)
