"""Sized/funded extension of the shared Backtrader reference lifecycle.

No trade list is an input. Hourly mark stops use an explicitly adverse range
fill, not a claim about the unknown intrabar quote sequence. Exchange rules
are either supplied as dated facts or explicitly absent in a diagnostic model.
"""
from __future__ import annotations

from collections import deque
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import functools
import math
import hashlib
import json

import backtrader as bt
import numpy as np
import pandas as pd

from analysis.strategy_factory.backtrader_reference_strategy import (
    ReferenceStrategy, SetupFeed, _validated_engine_frame, _validate_engine_config,
    hash_engine_inputs, utc, _iso,
)


PROFILE_SCHEMA = "fixed_margin_mark_stop_cash_funding_v1"
PORTFOLIO_PROFILE_SCHEMA = "fixed_margin_mark_stop_cash_funding_v2"
LEGACY_RELEASE_PROFILE_SCHEMA = "registered_rule_execution_profile_v1"
RELEASE_PROFILE_SCHEMA = "registered_rule_execution_profile_v2"
RELEASE_PROFILE_SCHEMAS = frozenset({LEGACY_RELEASE_PROFILE_SCHEMA, RELEASE_PROFILE_SCHEMA})
SUBBAR_STOP_MODEL = "mark_cross_first_5m_close_diagnostic_v1"
PORTFOLIO_FIELDS = {"max_positions", "max_positions_per_symbol", "max_open_stop_risk_pct"}
RELEASE_FIELDS = {"profile_id", "timeframe", "horizon_bars", "entry_latency_bars", "entry_rule", "exit_index_rule", "pnl_units", "profile_hash"}
PROFILE_FIELDS = {
    "schema_version", "initial_equity_usdt", "margin_per_trade_usdt", "leverage",
    "stop_fraction", "fee_bps_per_side", "slippage_bps_per_side", "cost_reserve_usdt",
    "max_total_drawdown_pct", "max_daily_drawdown_pct", "max_weekly_drawdown_pct",
    "max_gross_exposure_pct", "max_margin_pct", "max_maintenance_utilization_pct",
    "max_funding_debit_pct", "exchange_rules_mode", "stop_fill_model", "symbol_priority", "portfolio_start",
}


def validate_profile(profile):
    released = isinstance(profile, dict) and profile.get("schema_version") in RELEASE_PROFILE_SCHEMAS
    portfolio = isinstance(profile, dict) and profile.get("schema_version") in {PORTFOLIO_PROFILE_SCHEMA, RELEASE_PROFILE_SCHEMA}
    observed = isinstance(profile, dict) and profile.get("stop_fill_model") == "observed_depth_mark_events_v1"
    if not isinstance(profile, dict) or set(profile) != PROFILE_FIELDS | (RELEASE_FIELDS if released else set()) | (PORTFOLIO_FIELDS if portfolio else set()) | ({"event_execution"} if observed else set()):
        raise ValueError("economic profile requires its exact versioned fields")
    if profile["schema_version"] not in {PROFILE_SCHEMA, PORTFOLIO_PROFILE_SCHEMA} | RELEASE_PROFILE_SCHEMAS:
        raise ValueError("unsupported economic profile schema")
    if released:
        expected_hash = hashlib.sha256(json.dumps({k: v for k,v in profile.items() if k != "profile_hash"}, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if (profile["profile_hash"] != expected_hash or not isinstance(profile["profile_id"], str) or not profile["profile_id"].strip()
                or profile["timeframe"] != "1h" or type(profile["horizon_bars"]) is not int or profile["horizon_bars"] <= 0
                or type(profile["entry_latency_bars"]) is not int or not 0 <= profile["entry_latency_bars"] <= 10000
                or profile["entry_rule"] != "observed_receipt_next_open"
                or profile["exit_index_rule"] not in {"timed_next_open", "timed_close"}
                or profile["pnl_units"] != "entry_notional_bps_and_wallet_usdt"):
            raise ValueError("invalid exact rule release profile/clock/hash")
    for key in PROFILE_FIELDS - {"schema_version", "exchange_rules_mode", "stop_fill_model", "symbol_priority", "portfolio_start"}:
        value = profile[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"economic profile invalid {key}")
    for key in ("initial_equity_usdt", "margin_per_trade_usdt", "leverage", "stop_fraction"):
        if profile[key] <= 0:
            raise ValueError(f"economic profile positive {key} required")
    if not 0 < profile["stop_fraction"] < 1 or profile["leverage"] < 1:
        raise ValueError("invalid protective stop/leverage")
    for key in ("max_total_drawdown_pct", "max_daily_drawdown_pct", "max_weekly_drawdown_pct",
                "max_gross_exposure_pct", "max_margin_pct", "max_maintenance_utilization_pct", "max_funding_debit_pct"):
        if not 0 < profile[key] <= 100:
            raise ValueError(f"invalid risk limit {key}")
    if profile["margin_per_trade_usdt"] + profile["cost_reserve_usdt"] > profile["initial_equity_usdt"]:
        raise ValueError("initial equity cannot reserve the requested margin/cost")
    if profile["exchange_rules_mode"] not in {"dated_rules_required", "continuous_quantity_diagnostic_only"}:
        raise ValueError("unsupported exchange rules mode")
    if profile["stop_fill_model"] not in {"mark_cross_adverse_trade_range_v1", "observed_depth_mark_events_v1", SUBBAR_STOP_MODEL}:
        raise ValueError("unsupported stop fill model")
    # v2 shared wallet is admitted: this broker evaluates entries, wallet
    # limits, drawdown halts and maintenance only at hour boundaries and has
    # no intrahour liquidation, so a leg's 5m stop time changes only that
    # leg's fill price and funding cut-off. Cross-leg intrahour order cannot
    # change any shared state. Release/runtime profiles stay excluded.
    if profile["stop_fill_model"] == SUBBAR_STOP_MODEL and profile["schema_version"] not in {PROFILE_SCHEMA, PORTFOLIO_PROFILE_SCHEMA}:
        raise ValueError("CAPABILITY_REQUIRED: 5m delayed stop model is a v1/v2 diagnostic profile only, not a release profile")
    if observed:
        from research.execution.event_contract import validate_policy
        validate_policy(profile["event_execution"])
        if profile["exchange_rules_mode"] != "dated_rules_required":
            raise ValueError("observed execution requires dated filters and maintenance tiers")
    priority = profile["symbol_priority"]
    if (not isinstance(priority, list) or not priority or any(not isinstance(s, str) or not s for s in priority)
            or len(priority) != len(set(priority))):
        raise ValueError("unique symbol priority required")
    if portfolio:
        if (type(profile["max_positions"]) is not int or not 1 <= profile["max_positions"] <= len(priority)
                or type(profile["max_positions_per_symbol"]) is not int or profile["max_positions_per_symbol"] != 1):
            raise ValueError("portfolio requires a bounded position count and one net position per symbol")
        limit = profile["max_open_stop_risk_pct"]
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or not 0 < limit <= 100:
            raise ValueError("invalid aggregate open-stop risk limit")
    if profile["portfolio_start"] is not None:
        start = pd.Timestamp(profile["portfolio_start"])
        if pd.isna(start) or start.tzinfo is None or start.utcoffset().total_seconds() != 0:
            raise ValueError("portfolio start must be explicitly UTC")
    return dict(profile)


def position_limit(profile):
    """Historical v1 is still single-position; v2 never infers a limit."""
    return profile.get("max_positions", 1)


def validate_exchange_rules(rules, symbols):
    if rules is None:
        return
    fields = {"valid_from", "valid_until", "quantity_step", "price_tick", "minimum_quantity",
              "maximum_quantity", "minimum_notional", "maintenance_rate"}
    if not isinstance(rules, dict) or set(rules) - set(symbols):
        raise ValueError("historical exchange rules contain an unregistered symbol")
    for symbol, rows in rules.items():
        if not isinstance(rows, list):
            raise ValueError("historical exchange rules must be dated rows")
        periods = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != fields:
                raise ValueError("historical exchange rule requires its exact fields")
            start, end = pd.Timestamp(row["valid_from"]), pd.Timestamp(row["valid_until"])
            if any(pd.isna(t) or t.tzinfo is None or t.utcoffset().total_seconds() != 0 for t in (start, end)) or start >= end:
                raise ValueError("historical exchange rule interval must be positive and UTC")
            for key in fields - {"valid_from", "valid_until"}:
                value = row[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("invalid historical exchange rule: " + key)
            if (row["quantity_step"] <= 0 or row["price_tick"] <= 0 or row["maximum_quantity"] <= 0
                    or row["maximum_quantity"] < row["minimum_quantity"] or not 0 < row["maintenance_rate"] < 1):
                raise ValueError("invalid historical exchange rule bounds")
            periods.append((start, end))
        periods.sort()
        if any(right[0] < left[1] for left, right in zip(periods, periods[1:])):
            raise ValueError("overlapping historical exchange rules")


_HOUR = pd.Timedelta(hours=1)
_NANOSECOND = pd.Timedelta(nanoseconds=1)
_BAR_TIMES = {}


def _bar_time(number):
    """``utc(bt.num2date(number))``, converted once per bar clock value (read many times per bar)."""
    stamp = _BAR_TIMES.get(number)
    if stamp is None:
        if len(_BAR_TIMES) > 1_000_000:
            _BAR_TIMES.clear()
        stamp = _BAR_TIMES[number] = utc(bt.num2date(number))
    return stamp


class EconomicFeed(SetupFeed):
    lines = ("mark_open", "mark_high", "mark_low", "mark_close")
    params = (("mark_open", 10), ("mark_high", 11), ("mark_low", 12), ("mark_close", 13))


class EconomicBroker(bt.brokers.BackBroker):
    """Mark-triggered protective orders and actual event-time funding cashflows."""
    def __init__(self, profile, funding):
        super().__init__()
        self.profile = profile
        self.funding = funding
        self.processed_funding = set()
        self.cash_events = []
        self.entry_refs = {}
        self.entry_funding = {}
        self.inside_done = set()
        self.exchange_rules = None
        self.live_entries = {}
        self.protective_orders = {}
        self.funding_debit_multiplier = 1.

    def transmit(self, order, check=True):
        result = super().transmit(order, check=check)
        if order.info.get("kind") == "entry": self.live_entries[order.data] = order
        elif order.exectype == bt.Order.Stop: self.protective_orders[order.data] = order
        return result

    def portfolio_usage(self, now, *, opening=False, reserve_entries=False, exclude_entry=None):
        """One wallet, including unfilled orders; no same-candle cash reuse.

        Stop risk is mark-to-trigger plus declared closing cost/reserve, NOT
        a guaranteed loss bound through gaps, stale quotes or liquidation.
        """
        gross = margin = stop_risk = mm = reserved_cash = closing_cash = 0.0
        occupied = set()
        rate = (self.profile["fee_bps_per_side"] + self.profile["slippage_bps_per_side"])/10000
        for data, p in self.positions.items():
            if not p: continue
            occupied.add(data._name)
            quote = getattr(self, "last_quote", {}).get(data._name)
            mark = quote["mark_price"] if quote else float(data.mark_open[0] if opening else data.mark_close[0])
            notional = abs(p.size)*mark
            gross += notional
            margin += abs(p.size)*p.price/self.profile["leverage"]
            protection = self.protective_orders.get(data)
            sign = 1 if p.size > 0 else -1
            if protection is not None and protection.alive():
                stop = protection.created.price
            elif protection is not None:
                # Protection cancelled for this leg's pending exit: no stop distance, as in _wallet_limits.
                stop = mark
            else:
                stop = p.price*(1-sign*self.profile["stop_fraction"])
            stop_risk += abs(p.size)*max(0., sign*(mark-stop)) + notional*rate + self.profile["cost_reserve_usdt"]
            closing_cash += notional*rate + self.profile["cost_reserve_usdt"]
            mm += self._maintenance(data._name, now, notional)
        if reserve_entries:
            for order in self.live_entries.values():
                if order is exclude_entry or not order.alive() or order.info.get("kind") != "entry": continue
                quantity = abs(order.executed.remsize)
                if quantity <= 1e-12: continue
                occupied.add(order.data._name)
                notional = quantity*order.created.price
                gross += notional
                margin += notional/self.profile["leverage"]
                reserve = 0. if self.positions[order.data] else self.profile["cost_reserve_usdt"]
                reserved_cash += notional/self.profile["leverage"] + notional*rate + reserve
                # A volatility-sized entry reserves its own stop distance.
                fraction = (order.info.get("sizing") or {}).get("stop_fraction", self.profile["stop_fraction"])
                stop_risk += notional*(fraction+2*rate) + reserve
                mm += self._maintenance(order.data._name, now, notional)
        return dict(gross_notional_usdt=gross, reserved_margin_usdt=margin, open_stop_risk_usdt=stop_risk,
                    maintenance_usdt=mm, pending_cash_usdt=reserved_cash, closing_cost_reserve_usdt=closing_cash,
                    occupied_symbols=occupied)

    def _maintenance(self, symbol, now, notional):
        if hasattr(self, "facts"):
            from research.execution.event_contract import maintenance
            return maintenance(self.facts["maintenance"], symbol, now, notional)
        rules = [r for r in (self.exchange_rules or {}).get(symbol, []) if _utc_text(r["valid_from"]) <= now < _utc_text(r["valid_until"])]
        return notional*rules[0]["maintenance_rate"] if len(rules) == 1 else 0.0

    def _fund(self, *, inside, symbol=None, through=None):
        for data in self.cerebro.datas:
            if not len(data) or (symbol is not None and data._name != symbol):
                continue
            now = _bar_time(data.datetime[0])
            bucket = self.funding.get((data._name, now), ())
            if through is not None and through == now + _HOUR:
                bucket = [*bucket, *self.funding.get((data._name, through), ())]
            for event in bucket:
                if (event["timestamp"] > now) != inside:
                    continue
                if through is not None and event["timestamp"] > through:
                    continue
                key = (data._name, event["timestamp"])
                if key in self.processed_funding:
                    continue
                self.processed_funding.add(key)
                position = self.positions[data]
                if not position:
                    continue
                # An entry exactly at settlement follows funding; an exit at
                # settlement follows funding. Millisecond timestamps stay exact.
                amount = -position.size * event["mark_price"] * event["funding_rate"]
                if amount < 0: amount *= self.funding_debit_multiplier
                self.cash += amount
                ref = self.entry_refs[data]
                self.entry_funding[ref] = self.entry_funding.get(ref, 0.0) + amount
                self.cash_events.append(dict(symbol=data._name, time=event["timestamp"].isoformat(),
                    quantity=float(position.size), rate=event["funding_rate"], mark_price=event["mark_price"],
                    amount_usdt=amount, entry_ref=ref, availability_basis="source_event_time_not_receipt_proof"))

    def next(self):
        self._fund(inside=False)
        super().next()
        self._fund(inside=True)
        self._get_value()

    def _try_exec(self, order):
        if not order.alive():
            return
        super()._try_exec(order)
        if order.status == order.Completed and order.info.get("kind") == "entry":
            self.entry_refs[order.data] = order.ref

    def cancel_bracket(self, parent):
        """Cancel an entry bracket submitted at this open but not processed yet.

        BackBroker.cancel only sees orders already moved to ``pending``; a
        same-open submission still sits in ``submitted`` and would execute.
        """
        orders = [parent] + [o for o in self._pchildren.get(parent.ref, ()) if o is not parent]
        for order in orders:
            if order in self.submitted:
                self.submitted.remove(order)
                order.cancel()
                self.notify(order)
            elif order.alive():
                self.cancel(order, bracket=True)
        self._pchildren.pop(parent.ref, None)

    def _bracketize(self, order, cancel=False):
        # Shared broker normally activates bracket stops one bar late. Activate
        # the protection immediately after entry and test the ENTRY bar too.
        parent = order.parent is None
        if parent and not cancel and order.info.get("kind") == "entry":
            children = list(self._pchildren[order.ref])[1:]
            self._pchildren[order.ref].popleft()
            for child in children:
                child.activate()
                self._try_exec(child)
            return
        super()._bracketize(order, cancel=cancel)

    def _try_exec_stop(self, order, popen, phigh, plow, pcreated, pclose):
        if order.info.get("reason") != "PROTECTIVE_MARK_STOP":
            return super()._try_exec_stop(order, popen, phigh, plow, pcreated, pclose)
        data = order.data
        if not self.positions[data]:
            self.cancel(order)
            return
        long = order.issell()
        if self.profile["stop_fill_model"] == SUBBAR_STOP_MODEL:
            from research.execution.subbar_stops import first_stop
            opened = _bar_time(data.datetime[0])
            fill = first_stop(self.stop_subbars[data._name], opened, pcreated, long=long)
            if fill is None:
                return
            self._fund(inside=True, symbol=data._name, through=fill["fill_at"])
            order.addinfo(close_fill=False, event_fill_at=fill["fill_at"].isoformat(),
                stop_gap=fill["gap"], stop_fill_model=SUBBAR_STOP_MODEL,
                stop_trigger_interval_start=fill["trigger_interval_start"],
                stop_trigger_interval_end=fill["trigger_interval_end"], stop_price_basis=fill["price_basis"])
            self._execute(order, ago=0, price=fill["price"], dtcoc=bt.date2num(fill["fill_at"].to_pydatetime()))
            return
        gap = data.mark_open[0] <= pcreated if long else data.mark_open[0] >= pcreated
        cross = data.mark_low[0] <= pcreated if long else data.mark_high[0] >= pcreated
        if not cross:
            return
        if not gap:
            # Only THIS leg's in-hour settlement precedes its intrabar fill; another symbol may still
            # exit at this open (gap) and must not be charged a settlement after its exit.
            self._fund(inside=True, symbol=data._name)
        # Unknown mark/trade intrabar alignment: use the adverse executable
        # trade-candle extreme, never an invented guaranteed stop-price fill.
        price = popen if gap else plow if long else phigh
        order.addinfo(close_fill=not gap, stop_gap=bool(gap), stop_fill_model=self.profile["stop_fill_model"])
        self._execute(order, ago=0, price=price)


class EconomicStrategy(ReferenceStrategy):
    params = dict(economic_profile=None, exchange_rules=None, rule_lifecycle=None, lifecycle_inputs=None)

    def __init__(self):
        super().__init__()
        self.profile = self.p.economic_profile
        self.entry_queue = {}
        self.protections = {}
        self.take_profits = {}
        self._debit_seen, self._debit_total = 0, 0
        self.maker_entries = {}
        self.exit_pending = {}
        self.risk_exit_requests = []
        self.timeline = []
        self.peak = float(self.profile["initial_equity_usdt"])
        self.period_peaks = {}
        self.period_halts = set()
        self.total_halt = False
        self.funding_halt = False
        self.breaches = []
        self.lifecycle_decisions = []
        self.signal_exit_decisions = []
        self.continuation_decisions = []
        self.closed_outcomes = []
        self.loss_state = None
        if self.p.rule_lifecycle is not None and self.p.rule_lifecycle["loss_pause"] is not None:
            from research.execution.rule_lifecycle import ClosedLossPause
            self.loss_state = ClosedLossPause(self.p.rule_lifecycle["loss_pause"])

    def stamp(self, data):
        return _bar_time(data.datetime[0])

    def _loss_pause_blocks(self, available):
        if self.p.rule_lifecycle is None:
            return super()._loss_pause_blocks(available)
        return self.loss_state is not None and self.loss_state.blocked(available.isoformat())

    def _signal_lifecycle(self, data, active, age, available):
        """v2 closed-signal exit, then continuation; True when an exit is due.

        The exit wins over continuation on the same bar. Exits always fill at
        the next open: a rule known at a close cannot fill at that close.
        """
        from research.execution.rule_lifecycle import continuation_decision, signal_exit_decision
        from research.execution.rule_lifecycle_inputs import SINGLE_OWNER
        row = self.real.get(data._name)
        if not active["real"] or row is None or not self.getposition(data):
            raise RuntimeError("signal lifecycle requires actual open broker position ownership")
        owner = row.get("component_id", SINGLE_OWNER)
        inputs = self.p.lifecycle_inputs[data._name]
        stamp = _iso(self.stamp(data))
        decided = _iso(available)
        exit_policy = self.p.rule_lifecycle["signal_exits"][owner]
        if exit_policy is not None:
            decision = signal_exit_decision(exit_policy, base_horizon=active["base_horizon"], age=age, horizon=active["horizon"],
                decision_at=decided, envelope=inputs["signal_exit_inputs"][owner][stamp])
            if decision["status"] != "NOT_DUE":
                self.signal_exit_decisions.append(dict(symbol=data._name, entry_time=row["entry_time"], owner=owner, **decision))
            if decision["status"] == "EXIT":
                active.update(horizon=age, exit_reason="SIGNAL_EXIT")
                # The old timed reservation no longer applies once the exit is
                # scheduled; a new setup may be evaluated from the next bar.
                self.cooldown[data._name] = len(data) - 1
                self.log("signal_exit", data._name, available, real=True, owner=owner, age=age)
                return True
        policy = self.p.rule_lifecycle["continuations"][owner]
        if policy is not None and age == active["horizon"]:
            decision = continuation_decision(policy, base_horizon=active["base_horizon"], age=age, horizon=active["horizon"],
                decision_at=decided, envelope=inputs["continuation_inputs"][owner][stamp])
            self.continuation_decisions.append(dict(symbol=data._name, entry_time=row["entry_time"], owner=owner, **decision))
            if decision["status"] == "CONTINUED":
                active["horizon"] = decision["horizon_bars"]
                self.log("continuation", data._name, available, real=True, owner=owner, horizon=active["horizon"])
        return False

    def _owner_horizon(self, pending):
        contract = self.p.rule_lifecycle
        if contract is None or "base_horizons" not in contract:
            return self.p.horizon
        from research.execution.rule_lifecycle_inputs import SINGLE_OWNER
        owner = (pending.get("rule_component") or {}).get("component_id", SINGLE_OWNER)
        return contract["base_horizons"][owner]

    def _extend_position(self, data, active, age, available):
        if self.p.rule_lifecycle is None:
            return super()._extend_position(data, active, age, available)
        if data._name not in self.real and data._name in self.maker_entries:
            return  # passive entry still resting: no position to manage yet
        from research.execution.rule_lifecycle_inputs import signal_policies_present
        if signal_policies_present(self.p.rule_lifecycle) and self._signal_lifecycle(data, active, age, available):
            return
        if age != active["base_horizon"]:
            return
        from research.execution.rule_lifecycle import checkpoint_decision
        from research.execution.rule_lifecycle_inputs import SINGLE_OWNER, POSITION_RETURN
        row = self.real.get(data._name)
        if not active["real"] or row is None or not self.getposition(data):
            raise RuntimeError("checkpoint requires actual open broker position ownership")
        owner = row.get("component_id", SINGLE_OWNER)
        policy = self.p.rule_lifecycle["checkpoints"][owner]
        if policy is None:
            return
        # Measurement envelopes are still indexed by their ORIGINAL close,
        # not by delayed signal ownership or a future exit's price.
        measurements = dict(self.p.lifecycle_inputs[data._name]["measurements"][owner][self.stamp(data).isoformat()])
        sign = 1 if row.get("side", self.p.side) == "LONG" else -1
        measurements[POSITION_RETURN] = dict(value=sign*(float(data.close[0])/row["entry_price"]-1)*10000,
                                             available_at=available.isoformat())
        decision = checkpoint_decision(policy, base_horizon=active["base_horizon"], age=age,
                                       decision_at=available.isoformat(), measurements=measurements)
        self.lifecycle_decisions.append(dict(symbol=data._name, entry_time=row["entry_time"],
                                             owner=owner, **decision))
        if decision["status"] == "EXTENDED":
            active["horizon"] = decision["horizon_bars"]
            self.log("extension", data._name, available, real=True, owner=owner,
                     horizon=active["horizon"], context=decision["measurements"])

    def _equity(self, *, opening=False):
        # Cash already reserves leveraged margin and deducts execution costs.
        equity = self.broker.getcash()
        for data in self.datas:
            position = self.getposition(data)
            if position:
                mark = float(data.mark_open[0] if opening else data.mark_close[0])
                equity += abs(position.size) * position.price / self.profile["leverage"]
                equity += position.size * (mark - position.price)
        return float(equity)

    def _periods(self, stamp):
        # Called several times per bar for the same few instants; strftime is the cost.
        memo = self.__dict__.setdefault("_period_memo", {})
        # Both labels depend only on the UTC calendar date: key UTC instants by their day number.
        key = stamp.value // 86_400_000_000_000 if stamp.tzinfo is not None and str(stamp.tzinfo) == "UTC" else stamp
        periods = memo.get(key)
        if periods is None:
            if len(memo) > 64: memo.clear()
            periods = memo[key] = ("day:" + stamp.strftime("%Y-%m-%d"), "week:" + stamp.strftime("%G-%V"))
        return periods

    def _halted(self, stamp):
        return self.total_halt or self.funding_halt or getattr(self.broker,"halted",False) or bool(set(self._periods(stamp)) & self.period_halts)

    def buy(self, data=None, size=None, **kw):
        if kw.get("kind") == "entry":
            self.entry_queue[data._name] = dict(kw)
            return None
        return super().buy(data=data, size=size, **kw)

    def sell(self, data=None, size=None, **kw):
        if kw.get("kind") == "entry":
            self.entry_queue[data._name] = dict(kw)
            return None
        return super().sell(data=data, size=size, **kw)

    def _dated_rule(self, symbol, now):
        matches = [row for row in (self.p.exchange_rules or {}).get(symbol, [])
                   if _utc_text(row["valid_from"]) <= now < _utc_text(row["valid_until"])]
        if len(matches) > 1:
            raise ValueError("overlapping historical exchange rules")
        return matches[0] if matches else None

    def _position_risk(self, data, intent, equity, base_notional, now):
        """v2 volatility-scaled stop/sizing for the entry owner.

        None: the owner has no position-risk policy (fixed profile sizing).
        False: the policy exists but the signal bar's closed volatility is
        unknown, non-positive or not yet received at this open -> no entry.
        """
        contract = self.p.rule_lifecycle
        if contract is None or "position_risks" not in contract:
            return None  # before any lifecycle import: non-v8 workers do not stage those sources
        from research.execution.rule_lifecycle import position_risk_sizing
        from research.execution.rule_lifecycle_inputs import SINGLE_OWNER
        owner = intent.get("rule_component", {}).get("component_id", SINGLE_OWNER)
        policy = contract["position_risks"][owner]
        if policy is None:
            return None
        envelope = self.p.lifecycle_inputs[data._name]["volatility_inputs"][owner].get(intent["signal_time"])
        if envelope is None or envelope["value"] is None or utc(envelope["available_at"]) > now:
            return False
        sizing = position_risk_sizing(policy, volatility=envelope["value"], equity=equity, base_notional=base_notional)
        return False if sizing is None else dict(sizing, volatility_available_at=envelope["available_at"])

    def _position_shape(self, intent):
        """Per-owner take-profit policy and size multiplier (v2 contracts)."""
        contract = self.p.rule_lifecycle
        if contract is None or "take_profits" not in contract:
            return dict(take_profit=None, size_multiplier=1.0)
        from research.execution.rule_lifecycle_inputs import SINGLE_OWNER
        owner = intent.get("rule_component", {}).get("component_id", SINGLE_OWNER)
        return dict(take_profit=contract["take_profits"][owner], size_multiplier=contract["size_multipliers"][owner],
                    maker_entry=contract["maker_entries"][owner])

    def _close_linked_siblings(self, symbol, row):
        """When one linked leg closes for any reason, close its open siblings
        (same group, same entry) at the next open with reason LINKED_EXIT."""
        group = self._link_group(row.get("component_id"))
        if group is None:
            return
        for other, sibling in list(self.real.items()):
            if other == symbol or sibling["entry_time"] != row["entry_time"] or self._link_group(sibling.get("component_id")) != group:
                continue
            existing = self.exit_pending.get(other)
            if existing is not None and existing.alive():
                continue
            self.close(data=self.getdatabyname(other), coc=False, kind="exit", close_fill=False, reason="LINKED_EXIT", bars_held=0)
            self.active.pop(other, None)
            self.log("linked_exit", other, utc(row["exit_time"]) if "exit_time" in row else self.stamp(self.getdatabyname(other)), leg=symbol)

    def _wallet_limits(self, intent, sign, notional, stop_fraction, equity, rate):
        """v2 component risk budget and wallet net directional exposure.

        Usage counts the owner's open positions (at the opening mark) and its
        pending entries, plus this candidate. Returns None (no policy), a
        rejection reason, or the usage snapshot recorded on the ledger row.
        """
        contract = self.p.rule_lifecycle
        if contract is None or "risk_budgets" not in contract:
            return None
        from research.execution.rule_lifecycle_inputs import SINGLE_OWNER
        owner = intent.get("rule_component", {}).get("component_id", SINGLE_OWNER)
        budget, limit = contract["risk_budgets"][owner], contract["exposure_limit"]
        if budget is None and limit is None:
            return None
        reserve = self.profile["cost_reserve_usdt"]
        gross = risk = 0.0
        net = sign * notional
        for data, position in self.broker.positions.items():
            if not position or data._name not in self.real:
                continue
            mark = float(data.mark_open[0])
            value = abs(position.size) * mark
            side = 1 if position.size > 0 else -1
            net += side * value
            if self.real[data._name].get("component_id", SINGLE_OWNER) == owner:
                protection = self.protections.get(data._name)
                # A leg whose protection was cancelled for its exit at this open carries no stop distance.
                stop = protection.created.price if protection is not None and protection.alive() else mark
                gross += value
                risk += abs(position.size) * max(0., side * (mark - stop)) + value * rate + reserve
        for order in self.broker.live_entries.values():
            if not order.alive() or order.info.get("kind") != "entry" or abs(order.executed.remsize) <= 1e-12:
                continue
            value = abs(order.executed.remsize) * order.created.price
            side = 1 if order.isbuy() else -1
            net += side * value
            if (order.info.get("rule_component") or {}).get("component_id", SINGLE_OWNER) == owner:
                fraction = (order.info.get("sizing") or {}).get("stop_fraction", self.profile["stop_fraction"])
                gross += value
                risk += value * (fraction + 2 * rate) + reserve
        gross += notional
        risk += notional * (stop_fraction + 2 * rate) + reserve
        snapshot = dict(limit_equity_usdt=equity, owner_gross_exposure_pct=100 * gross / equity,
                        owner_open_stop_risk_pct=100 * risk / equity, net_exposure_pct=100 * abs(net) / equity)
        if budget is not None and (snapshot["owner_gross_exposure_pct"] > budget["max_gross_exposure_pct"]
                                   or snapshot["owner_open_stop_risk_pct"] > budget["max_open_stop_risk_pct"]):
            return "component_risk_budget"
        if limit is not None and snapshot["net_exposure_pct"] > limit["max_net_exposure_pct"]:
            return "net_directional_exposure_limit"
        return snapshot

    def _reject(self, data, reason):
        symbol = data._name
        self.pending.pop(symbol, None)
        self.active.pop(symbol, None)
        self.log("entry_rejected", symbol, self.stamp(data), reason=reason)
        group = getattr(self, "_current_group", None)
        if group is not None:
            self._group_failed.add(group)
            for other, parent in self._group_orders.pop(group, []):
                # Not yet executed at this open: cancelling the parent cancels its bracket.
                self.broker.cancel_bracket(parent)
                self.protections.pop(other, None)
                self.take_profits.pop(other, None)
                self.pending.pop(other, None)
                self.active.pop(other, None)
                self.log("entry_rejected", other, self.stamp(data), reason="linked_leg_rejected")

    def _link_group(self, owner):
        contract = self.p.rule_lifecycle
        return None if contract is None or "link_groups" not in contract else contract["link_groups"].get(owner)

    def _intent_owner(self, intent):
        from research.execution.rule_lifecycle_inputs import SINGLE_OWNER
        return intent.get("rule_component", {}).get("component_id", SINGLE_OWNER)

    def next_open(self):
        # Linked legs enter all-or-none: a group is admitted at this open only
        # when every leg signalled, and a later leg's rejection cancels the
        # group's already-submitted legs before the broker executes them.
        self._group_failed, self._group_orders, self._current_group = set(), {}, None
        if self.p.rule_lifecycle is not None and "link_groups" in self.p.rule_lifecycle:
            members = {}
            for owner, group in self.p.rule_lifecycle["link_groups"].items():
                if group is not None:
                    members.setdefault(group, set()).add(owner)
            present = {}
            for intent in self.entry_queue.values():
                group = self._link_group(self._intent_owner(intent))
                if group is not None:
                    present.setdefault(group, set()).add(self._intent_owner(intent))
            self._group_failed = {group for group, owners in present.items() if owners != members[group]}
        for symbol in self.profile["symbol_priority"]:
            intent = self.entry_queue.pop(symbol, None)
            if intent is None:
                continue
            data = self.getdatabyname(symbol)
            now = self.stamp(data)
            self._current_group = None if self.p.rule_lifecycle is None or "link_groups" not in self.p.rule_lifecycle \
                else self._link_group(self._intent_owner(intent))
            if self._current_group in self._group_failed:
                self._reject(data, "linked_leg_missing")
                continue
            if self.p.rule_lifecycle is not None and self._loss_pause_blocks(now):
                self._reject(data, "loss_pause_at_entry")
                continue
            if self._halted(now) or getattr(self.broker, "halted", False):
                self._reject(data, "risk_halt")
                continue
            usage = self.broker.portfolio_usage(now, opening=True, reserve_entries=True)
            if symbol in usage["occupied_symbols"] or len(usage["occupied_symbols"]) >= position_limit(self.profile):
                self._reject(data, "common_wallet_position_limit")
                continue
            equity = self._equity(opening=True)
            margin = self.profile["margin_per_trade_usdt"]
            notional = margin * self.profile["leverage"]
            stop_fraction = self.profile["stop_fraction"]
            sizing = self._position_risk(data, intent, equity, notional, now)
            if sizing is False:
                self._reject(data, "volatility_unavailable")
                continue
            if sizing is not None:
                notional, stop_fraction = sizing["notional"], sizing["stop_fraction"]
                margin = notional / self.profile["leverage"]
                intent = dict(intent, sizing=sizing)
            shape = self._position_shape(intent)
            if shape["size_multiplier"] != 1.0:
                # A scale-out part holds its registered fraction of the signal's size.
                notional *= shape["size_multiplier"]
                margin = notional / self.profile["leverage"]
            rate = (self.profile["fee_bps_per_side"]+self.profile["slippage_bps_per_side"])/10000
            if (equity <= 0 or self.broker.getcash()-usage["pending_cash_usdt"]-usage["closing_cost_reserve_usdt"] < margin + notional*rate + self.profile["cost_reserve_usdt"]
                    or 100 * (usage["gross_notional_usdt"]+notional) / equity > self.profile["max_gross_exposure_pct"]
                    or 100 * (usage["reserved_margin_usdt"]+margin) / equity > self.profile["max_margin_pct"]):
                self._reject(data, "insufficient_wallet_margin_or_exposure")
                continue
            if 100*(usage["open_stop_risk_usdt"]+notional*(stop_fraction+2*rate)+self.profile["cost_reserve_usdt"])/equity > self.profile.get("max_open_stop_risk_pct", math.inf):
                self._reject(data, "aggregate_open_stop_risk_limit")
                continue
            sign = 1 if intent.get("rule_component", {}).get("side", self.p.side) == "LONG" else -1
            limits = self._wallet_limits(intent, sign, notional, stop_fraction, equity, rate)
            if isinstance(limits, str):
                self._reject(data, limits)
                continue
            if limits is not None:
                # The wallet check happens when the order is placed, not when a passive order fills.
                intent = dict(intent, limits=dict(limits, limit_snapshot_at=now.isoformat()))
            price = float(data.open[0])
            maker = shape.get("maker_entry")
            rule = self._dated_rule(symbol, now)
            if maker is not None:
                # Passive entry below (LONG) / above (SHORT) the open; stop and
                # target are measured from the limit, the order's own fill price.
                price = price * (1 - sign * maker["offset_bps"] / 10000)
                if rule is not None:
                    tick = Decimal(str(rule["price_tick"]))
                    price = float((Decimal(str(price)) / tick).to_integral_value(rounding=ROUND_FLOOR if sign == 1 else ROUND_CEILING) * tick)
            quantity = notional / price
            stop = price * (1 - sign * stop_fraction)
            if rule is None and self.profile["exchange_rules_mode"] == "dated_rules_required":
                self._reject(data, "historical_exchange_rules_missing")
                continue
            if rule is not None:
                step, tick = Decimal(str(rule["quantity_step"])), Decimal(str(rule["price_tick"]))
                quantity = float((Decimal(str(quantity)) / step).to_integral_value(rounding=ROUND_FLOOR) * step)
                stop = float((Decimal(str(stop)) / tick).to_integral_value(
                    rounding=ROUND_CEILING if sign == 1 else ROUND_FLOOR) * tick)
                if (quantity <= 0 or quantity < rule["minimum_quantity"] or quantity > rule["maximum_quantity"]
                        or quantity * price < rule["minimum_notional"] or sign * (price - stop) <= 0):
                    self._reject(data, "exchange_minimum_or_invalid_stop_tick")
                    continue
                if self.profile["stop_fill_model"] == "observed_depth_mark_events_v1":
                    from research.execution.event_contract import maintenance
                    utilization = 100*(usage["maintenance_usdt"]+maintenance(self.broker.facts["maintenance"], symbol, now, quantity*price))/equity
                else:
                    utilization = (100*(usage["maintenance_usdt"]+quantity*price*rule["maintenance_rate"])/equity
                        if "max_positions" in self.profile else 100*quantity*price*rule["maintenance_rate"]/margin)
                if utilization > self.profile["max_maintenance_utilization_pct"]:
                    self._reject(data, "maintenance_utilization")
                    continue
            action = super().buy if sign == 1 else super().sell
            if maker is None:
                # Explicit reference price: without it backtrader stamps the bar's CLOSE on a
                # cheat-on-open market order, and reservations/limits would value it at a future price.
                parent = action(data=data, size=quantity, exectype=bt.Order.Market, price=price, transmit=False, **intent)
            else:
                expiry = bt.date2num((now + pd.Timedelta(hours=maker["ttl_bars"]) - pd.Timedelta(seconds=1)).to_pydatetime())
                parent = action(data=data, size=quantity, exectype=bt.Order.Limit, price=price, valid=expiry, transmit=False,
                                maker=dict(maker_limit_price=price, maker_fee_bps_per_side=maker["maker_fee_bps_per_side"],
                                           maker_ttl_bars=maker["ttl_bars"], maker_submitted_at=now.isoformat()), **intent)
                self.maker_entries[symbol] = parent
            child_action = super().sell if sign == 1 else super().buy
            component = {"rule_component": intent["rule_component"]} if "rule_component" in intent else {}
            target = shape["take_profit"]
            child = child_action(data=data, size=quantity, price=stop, exectype=bt.Order.Stop,
                parent=parent, transmit=target is None, kind="exit", signal_time=intent["signal_time"],
                reason="PROTECTIVE_MARK_STOP", close_fill=True, bars_held=0, **component)
            if target is not None:
                # OCO sibling of the stop. The stop child is processed first, so a
                # bar that crosses both levels exits at the stop (conservative).
                level = price * (1 + sign * target["take_profit_r"] * stop_fraction)
                if rule is not None:
                    level = float((Decimal(str(level)) / tick).to_integral_value(
                        rounding=ROUND_CEILING if sign == 1 else ROUND_FLOOR) * tick)
                self.take_profits[symbol] = child_action(data=data, size=quantity, price=level, exectype=bt.Order.Limit,
                    parent=parent, transmit=True, kind="exit", signal_time=intent["signal_time"],
                    reason="TAKE_PROFIT", close_fill=True, bars_held=0, **component)
            self.protections[symbol] = child
            if self._current_group is not None:
                self._group_orders.setdefault(self._current_group, []).append((symbol, parent))
        self._current_group = None

    def prenext_open(self):
        self.next_open()

    def nextstart_open(self):
        self.next_open()

    def close(self, data=None, size=None, **kw):
        data = data if data is not None else self.datas[0]
        if self.p.signal_policies is not None and data._name in self.real:
            kw["rule_component"] = {key: self.real[data._name][key] for key in
                ("side", "component_id", "component_candidate_id", "component_candidate_version", "component_program_hash")}
        pending = self.exit_pending.get(data._name)
        if pending is not None and pending.alive():
            return pending
        protection = self.protections.pop(data._name, None)
        if protection is not None and protection.alive():
            self.cancel(protection)
        order = super().close(data=data, size=size, **kw)
        if order is not None:
            self.exit_pending[data._name] = order
        return order

    def notify_order(self, order):
        if order.status in (order.Canceled, order.Expired):
            if order.info.get("kind") == "entry":
                self.maker_entries.pop(order.data._name, None)
                if order.info.get("maker") and not order.executed.size:
                    # An unfilled passive order reserved wallet capacity while it rested.
                    component = order.info.get("rule_component") or {}
                    self.log("maker_entry_expired", order.data._name, self.stamp(order.data),
                             component_id=component.get("component_id"), side=component.get("side", self.p.side),
                             size=abs(float(order.created.size)), limit_price=float(order.created.price),
                             stop_fraction=(order.info.get("sizing") or {}).get("stop_fraction", self.profile["stop_fraction"]),
                             submitted_at=order.info.maker["maker_submitted_at"])
            if order.info.get("kind") == "entry":
                if not order.executed.size:
                    self.pending.pop(order.data._name, None)
                    self.active.pop(order.data._name, None)
                self.log("entry_remainder_canceled", order.data._name, self.stamp(order.data), filled_quantity=abs(float(order.executed.size)))
            pending = self.exit_pending.get(order.data._name)
            if pending is not None and pending.ref == order.ref:
                self.exit_pending.pop(order.data._name, None)
            return
        if order.status in (order.Submitted, order.Accepted):
            return
        if order.status == order.Partial and order.info.get("kind") != "entry":
            return
        if self.profile["stop_fill_model"] == "observed_depth_mark_events_v1" and order.info.get("kind") == "entry" and order.status in (order.Partial, order.Completed):
            symbol = order.data._name
            row = self.real.setdefault(symbol, dict(signal_time=order.info.signal_time,
                entry_time=order.info.event_fill_at, entry_ref=order.ref))
            protection = self.protections.get(symbol)
            row.update(entry_price=float(order.executed.price), size=abs(float(order.executed.size)), entry_cost_usdt=float(order.executed.comm),
                stop_price=float(protection.created.price) if protection else float(order.info.get("actual_stop_price", 0.0)))
            if order.info.get("rule_component"): row.update(order.info.rule_component)
            self.orders.append(dict(symbol=symbol, kind="entry", status=order.getstatusname(), time=order.info.event_fill_at,
                price=float(order.executed.price), size=float(order.executed.size), signal_time=order.info.signal_time))
            if order.info.get("rule_component"): self.orders[-1].update(order.info.rule_component)
            return
        if order.status != order.Completed:
            self.errors.append(f"{order.data._name}: {order.getstatusname()}")
            self.env.runstop()
            return
        if order.info.get("kind") == "entry":
            super().notify_order(order)
            if order.info.get("rule_component"): self.orders[-1].update(order.info.rule_component)
            row = self.real[order.data._name]
            row.update(entry_ref=order.ref, entry_cost_usdt=float(order.executed.comm),
                       stop_price=float(self.protections[order.data._name].created.price))
            target = self.take_profits.get(order.data._name)
            if target is not None:
                row["take_profit_price"] = float(target.created.price)
            if order.info.get("sizing"):
                row.update({("sized_notional_usdt" if key == "notional" else key): value
                            for key, value in order.info.sizing.items()})
            if order.info.get("limits"):
                row.update(order.info.limits)
            if order.info.get("maker"):
                # The broker charged taker fee + slippage; a passive fill pays the maker fee only.
                maker_cost = abs(float(order.executed.size)) * float(order.executed.price) * order.info.maker["maker_fee_bps_per_side"] / 10000
                self.broker.cash += float(order.executed.comm) - maker_cost
                row.update(entry_cost_usdt=maker_cost, maker_entry=True, **order.info.maker)
                self.maker_entries.pop(order.data._name, None)
                # A passive order may rest for several bars; the position (age, horizon,
                # signal decisions) starts at the bar that actually filled it.
                active = self.active.get(order.data._name)
                if active is not None:
                    active["entry_i"] = len(order.data) - 1
            return
        symbol = order.data._name
        row = self.real.pop(symbol)
        self._close_linked_siblings(symbol, row)
        self.exit_pending.pop(symbol, None)
        self.active.pop(symbol, None)
        self.pending.pop(symbol, None)
        self.protections.pop(symbol, None)
        self.take_profits.pop(symbol, None)
        opened = utc(order.info.event_fill_at) if order.info.get("event_fill_at") else utc(bt.num2date(order.executed.dt))
        outcome = opened + pd.Timedelta(hours=1 if order.info.close_fill else 0)
        side = row.get("side", self.p.side)
        sign = 1 if side == "LONG" else -1
        price = float(order.executed.price)
        notional = row["size"] * row["entry_price"]
        gross_cash = sign * row["size"] * (price - row["entry_price"])
        cost_cash = row["entry_cost_usdt"] + float(order.executed.comm)
        funding = self.broker.entry_funding.get(row["entry_ref"], 0.0)
        liquidation_cost = getattr(self.broker, "liquidation_cost", {}).get(row["entry_ref"], 0.0)
        cost_cash += liquidation_cost
        total_rate = self.profile["fee_bps_per_side"] + self.profile["slippage_bps_per_side"]
        fee_ratio = self.profile["fee_bps_per_side"] / total_rate if total_rate else 0.0
        row.update(symbol=symbol, side=side, quantity=row["size"], leverage=self.profile["leverage"],
            exit_time=outcome.isoformat(), outcome_available_at=outcome.isoformat(), exit_price=price,
            gross_return_bps=gross_cash / notional * 10000, cost_bps=cost_cash / notional * 10000,
            fee_bps=cost_cash * fee_ratio / notional * 10000,
            slippage_bps=cost_cash * (1 - fee_ratio) / notional * 10000,
            funding_status="ACTUAL_CASH_TIMED", funding_pnl_bps=funding / notional * 10000,
            funding_pnl_usdt=funding, net_pnl_usdt=gross_cash - cost_cash + funding,
            net_return_bps=(gross_cash - cost_cash + funding) / notional * 10000,
            exit_reason=order.info.reason, bars_held=int((outcome - utc(row["entry_time"])) / pd.Timedelta(hours=1)),
            stop_gap=bool(order.info.get("stop_gap", False)), stop_fill_model=order.info.get("stop_fill_model"),
            entry_fee_usd=row["entry_cost_usdt"] * fee_ratio, exit_fee_usd=float(order.executed.comm) * fee_ratio,
            close_cost_reserve_usd=self.profile["cost_reserve_usdt"])
        if row.get("maker_entry"):
            exit_cost = float(order.executed.comm)
            row.update(entry_fee_usd=row["entry_cost_usdt"], fee_bps=(row["entry_cost_usdt"] + exit_cost * fee_ratio) / notional * 10000,
                       slippage_bps=exit_cost * (1 - fee_ratio) / notional * 10000)
        if self.profile["stop_fill_model"] == "observed_depth_mark_events_v1":
            row["liquidation_fee_usdt"] = liquidation_cost
            row["fee_bps"] = ((cost_cash-liquidation_cost)*fee_ratio+liquidation_cost)/notional*10000
            row["slippage_bps"] = (cost_cash-liquidation_cost)*(1-fee_ratio)/notional*10000
            row["exit_fee_usd"] += liquidation_cost
            # Spread/depth are in actual price PnL; configured residual
            # slippage is additional cost, not a fictional stop-price fill.
            row["actual_exchange_fill"] = False
        if self.profile["stop_fill_model"] == SUBBAR_STOP_MODEL and order.info.reason == "PROTECTIVE_MARK_STOP":
            row.update(stop_trigger_interval_start=order.info.stop_trigger_interval_start,
                       stop_trigger_interval_end=order.info.stop_trigger_interval_end,
                       stop_price_basis=order.info.stop_price_basis, actual_exchange_fill=False)
        self.rows.append(row)
        self.orders.append(dict(symbol=symbol, kind="exit", status="Completed", time=outcome.isoformat(),
                                price=price, size=float(order.executed.size), signal_time=row["signal_time"]))
        if order.info.get("rule_component"): self.orders[-1].update(order.info.rule_component)
        if self.p.rule_lifecycle is not None:
            from research.execution.rule_lifecycle_inputs import canonical_bytes
            # Broker refs are global process counters, not restart-stable IDs.
            identifier = hashlib.sha256(canonical_bytes(dict(symbol=symbol,
                entry_time=row["entry_time"], side=side, component_id=row.get("component_id"),
                lifecycle=self.p.rule_lifecycle))).hexdigest()
            observed = max(self.stamp(data) for data in self.datas if len(data)) + _HOUR
            event = dict(trade_id=identifier, net_return_bps=row["net_return_bps"],
                         outcome_available_at=outcome.isoformat(), observed_at=observed.isoformat())
            if observed < outcome:
                raise RuntimeError("broker delivered a future closed outcome")
            self.closed_outcomes.append(event)
            row["lifecycle_trade_id"] = identifier
            if self.loss_state is not None:
                self.loss_state.record(**event)
        if self.p.loss_pause and row["net_return_bps"] < 0:
            self.losses.append(outcome)
            self.losses = deque(t for t in self.losses if t >= outcome - pd.Timedelta(hours=48))
            if len(self.losses) >= 2:
                self.pause_until = max(self.pause_until, outcome + pd.Timedelta(hours=48))

    def next(self):
        now = max(self.stamp(data) for data in self.datas if len(data)) + _HOUR
        equity = self._equity()
        self.peak = max(self.peak, equity)
        dd = 100 * (self.peak - equity) / self.peak
        limits = [("total", dd, self.profile["max_total_drawdown_pct"])]
        usage = self.broker.portfolio_usage(now)
        if "max_positions" in self.profile:
            for name, value, limit in (
                    ("gross_exposure", usage["gross_notional_usdt"], self.profile["max_gross_exposure_pct"]),
                    ("margin", usage["reserved_margin_usdt"], self.profile["max_margin_pct"]),
                    ("maintenance", usage["maintenance_usdt"], self.profile["max_maintenance_utilization_pct"]),
                    ("open_stop_risk", usage["open_stop_risk_usdt"], self.profile["max_open_stop_risk_pct"])):
                actual = 100*value/equity if equity > 0 else math.inf
                if actual > limit:
                    self.total_halt = True
                    if not any(row["period"] == name for row in self.breaches):
                        self.breaches.append(dict(period=name,time=now.isoformat(),measured_pct=actual if math.isfinite(actual) else None,limit_pct=limit))
        for period, limit in zip(self._periods(now - _NANOSECOND),
                                 (self.profile["max_daily_drawdown_pct"], self.profile["max_weekly_drawdown_pct"])):
            baseline = self.timeline[-1]["equity_usdt"] if self.timeline else self.profile["initial_equity_usdt"]
            self.period_peaks[period] = max(self.period_peaks.get(period, baseline), equity)
            peak = self.period_peaks[period]
            limits.append((period, 100 * (peak - equity) / peak if peak > 0 else 100, limit))
        for name, actual, limit in limits:
            if actual >= limit:
                if name == "total":
                    self.total_halt = True
                else:
                    self.period_halts.add(name)
                if not any(row["period"] == name for row in self.breaches):
                    self.breaches.append(dict(period=name, time=now.isoformat(), measured_pct=actual, limit_pct=limit))
        # Cash events are append-only: add only the new ones, in order (identical sum, not O(bars x events)).
        events = self.broker.cash_events
        for row in events[self._debit_seen:]:
            self._debit_total += min(0.0, row["amount_usdt"])
        self._debit_seen = len(events)
        debits = -self._debit_total
        self.funding_halt = debits > self.profile["initial_equity_usdt"] * self.profile["max_funding_debit_pct"] / 100
        # A breach on the last candle of a UTC day/week must still flatten;
        # the new period permits new entries only after the old risk exit.
        if self._halted(now) or self._halted(now - _NANOSECOND):
            self.entry_queue.clear()
            for symbol in list(self.real):
                data = self.getdatabyname(symbol)
                # Entry notifications establish real broker ownership BEFORE
                # the scheduler transfers pending -> active on this candle.
                # A risk exit must never depend on that later transfer.
                if self.getposition(data):
                    existing = self.exit_pending.get(symbol)
                    order = self.close(data=data, coc=False, kind="exit", close_fill=False,
                               reason="WALLET_RISK_HALT", bars_held=0)
                    if order is not None and (existing is None or not existing.alive()):
                        self.risk_exit_requests.append(dict(symbol=symbol, requested_at=now.isoformat(),
                            entry_time=self.real[symbol]["entry_time"]))
                    self.active.pop(symbol, None)
            self.pending.clear()
        occupied = set(self.real) | set(self.pending) | set(self.entry_queue)
        occupied |= self.broker.portfolio_usage(now, reserve_entries=True)["occupied_symbols"]
        chosen = set()
        changed = {}
        start = len(self.decisions)
        for symbol in self.profile["symbol_priority"]:
            data = self.getdatabyname(symbol)
            if not len(data) or not bool(data.setup[0]) or not bool(data.context_available[0]):
                continue
            before_start = self.profile["portfolio_start"] is not None and now < _utc_text(self.profile["portfolio_start"])
            reason = ("before_preregistered_portfolio_start" if before_start else
                      "risk_halt" if self._halted(now) else "common_wallet_position_limit" if symbol in occupied or len(occupied | chosen) >= position_limit(self.profile) else None)
            if reason:
                changed[symbol] = (float(data.setup[0]), reason)
                data.setup[0] = 0
            elif (bool(data.context_available[0]) and len(data) - 1 > self.cooldown.get(symbol, -1)
                  and not self._loss_pause_blocks(now)):
                chosen.add(symbol)
        super().next()
        for row in self.decisions[start:]:
            if row["symbol"] in changed:
                row.update(setup=True, decision="BLOCKED", reason=changed[row["symbol"]][1])
            if self.p.signal_policies is not None:
                policy = self.p.signal_policies[row["symbol"]].get(row["bar_open"])
                if policy is not None: row.update(policy)
            if self.p.rule_lifecycle is not None:
                # Without a loss state nothing can block; skip parsing the decision instant.
                row.update(loss_pause_blocked=False if self.loss_state is None else self._loss_pause_blocks(pd.Timestamp(row["decision_at"])),
                           loss_pause_until=None if self.loss_state is None else self.loss_state.pause_until)
        for symbol, (value, _) in changed.items():
            self.getdatabyname(symbol).setup[0] = value
        self.timeline.append(dict(time=now.isoformat(), equity_usdt=equity,
            cash_usdt=float(self.broker.getcash()), drawdown_pct=dd, positions=len(self.real),
            total_halt=self.total_halt, funding_halt=self.funding_halt,
            **{k:v for k,v in usage.items() if k not in {"occupied_symbols", "pending_cash_usdt"}}))


_CANONICAL_JSON = dict(sort_keys=True, separators=(",", ":"), allow_nan=False)
_FRAGMENT_SLOT = "\x00economic_input_fragment:"
_FRAGMENTS = {}
_FRAGMENT_BUDGET_BYTES = 768 * 1024 * 1024  # a 3-year 5m stop fragment is ~200 MB


@functools.lru_cache(maxsize=4096)
def _utc_text(value):
    """utc() of an immutable profile/rule timestamp string, parsed once per process."""
    return utc(value)


class _Fragment:
    """Lazily serialized ``json.dumps(build())`` with a content key (None: not content-addressable)."""
    __slots__ = ("key", "_build")

    def __init__(self, key, build):
        self.key, self._build = key, build

    def bytes(self):
        if self.key is None:
            return _encode_fragment(self._build())
        if self.key not in _FRAGMENTS:
            fragment = _encode_fragment(self._build())
            if sum(map(len, _FRAGMENTS.values())) + len(fragment) > _FRAGMENT_BUDGET_BYTES:
                _FRAGMENTS.clear()
            _FRAGMENTS[self.key] = fragment
        return _FRAGMENTS[self.key]


def _table_json_fragment(label, tables, columns, build):
    """``json.dumps(build())`` memoized on the exact content of ``tables``.

    The key covers every input the serialization reads (index dtype incl. tz
    and unit, index values, column names, dtypes and value bytes), so a hit is
    byte-identical to recomputing. Repeated controls/gates reuse the same
    multi-million-row mark/5m tables; only the small per-run parts differ.
    """
    digest = hashlib.sha256(label.encode())
    for name in sorted(tables):
        table = tables[name]
        selected = list(table.columns) if columns is None else columns
        if table.index.dtype == object or any(table[c].dtype == object for c in selected):
            return _Fragment(None, build)
        digest.update(repr((name, str(table.index.dtype), selected, [str(table[c].dtype) for c in selected])).encode())
        digest.update(np.asarray(table.index.asi8).tobytes())
        for column in selected:
            digest.update(np.ascontiguousarray(table[column].to_numpy()).tobytes())
    return _Fragment(digest.hexdigest(), build)


_INPUT_HASHES = {}


def _optional_execution_module(name):
    """An optional helper module, or None: isolated adapter workers stage only their own pinned sources."""
    import importlib
    try:
        return importlib.import_module("research.execution." + name)
    except ImportError:
        return None


@functools.lru_cache(maxsize=1)
def _serializer_identity():
    """The fragment JSON is produced by this file: any edit to it changes every cached hash key."""
    from pathlib import Path
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _encode_fragment(value):
    """Canonical JSON bytes; a builder may return its already-canonical text."""
    return value.encode("utf-8") if isinstance(value, str) else json.dumps(value, **_CANONICAL_JSON).encode("utf-8")


def _iso_texts(index):
    """``[t.isoformat() for t in index]``; UTC whole seconds vectorised."""
    index = pd.DatetimeIndex(index)
    if len(index) and index.tz is not None and str(index.tz) == "UTC":
        ns = index.as_unit("ns").asi8
        if (ns % 10**9 == 0).all():
            return [text + "+00:00" for text in np.datetime_as_string(ns.astype("datetime64[ns]"), unit="s").tolist()]
    return [stamp.isoformat() for stamp in index]


def _iso_json_list(index):
    """``json.dumps([t.isoformat() for t in index])`` (canonical separators); UTC whole seconds vectorised."""
    index = pd.DatetimeIndex(index)
    if len(index) and index.tz is not None and str(index.tz) == "UTC":
        ns = index.as_unit("ns").asi8
        if (ns % 10**9 == 0).all():
            text = np.datetime_as_string(ns.astype("datetime64[ns]"), unit="s").tolist()
            return '["' + '+00:00","'.join(text) + '+00:00"]'
    return json.dumps([stamp.isoformat() for stamp in index], **_CANONICAL_JSON)


def _ohlc_json(table, columns=None):
    """``json.dumps(dict(times=[...isoformat], values=table[columns].to_numpy().tolist()))`` as canonical text."""
    values = (table if columns is None else table[columns]).to_numpy().tolist()
    return '{"times":' + _iso_json_list(table.index) + ',"values":' + json.dumps(values, **_CANONICAL_JSON) + "}"


def _symbol_json(parts):
    """Canonical JSON object text from {key: canonical value text}, keys sorted like sort_keys."""
    return "{" + ",".join(json.dumps(key) + ":" + parts[key] for key in sorted(parts)) + "}"


def _hash_with_fragments(source, fragments):
    """SHA-256 of the canonical JSON of ``source`` with each slot replaced by its pre-serialized
    fragment, fed incrementally (the full text of the 5m tables is never concatenated)."""
    text = json.dumps(source, **_CANONICAL_JSON)
    positions = []
    for name, fragment in fragments.items():
        slot = json.dumps(_FRAGMENT_SLOT + name)
        if text.count(slot) != 1:
            raise RuntimeError("economic input hash fragment slot is not unique")
        positions.append((text.index(slot), len(slot), fragment))
    cache_key = None
    evidence_cache = _optional_execution_module("evidence_cache")
    if evidence_cache is not None and all(fragment.key is not None for fragment in fragments.values()):
        # Same digest without re-serializing the multi-million-row tables: keyed by the exact
        # text, every fragment's content key, this serializer's bytes and the library versions.
        cache_key = hashlib.sha256(json.dumps(dict(text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            fragments={name: fragment.key for name, fragment in fragments.items()}, serializer=_serializer_identity(),
            dependencies=evidence_cache.dependency_fingerprint()), **_CANONICAL_JSON).encode()).hexdigest()
        if cache_key in _INPUT_HASHES:
            return _INPUT_HASHES[cache_key]
        stored = evidence_cache.get("economic_input_hash", cache_key)
        if stored is not None:
            _INPUT_HASHES[cache_key] = stored
            return stored
    hasher, cursor = hashlib.sha256(), 0
    for start, length, fragment in sorted(positions, key=lambda item: item[0]):
        hasher.update(text[cursor:start].encode("utf-8"))
        hasher.update(fragment.bytes())
        cursor = start + length
    hasher.update(text[cursor:].encode("utf-8"))
    digest = hasher.hexdigest()
    if cache_key is not None:
        if len(_INPUT_HASHES) >= 256:
            _INPUT_HASHES.clear()
        _INPUT_HASHES[cache_key] = digest
        evidence_cache.put("economic_input_hash", cache_key, digest)
    return digest


_ENGINE_BACKEND = "backtrader"  # the lean twin (research/execution/lean_backtrader.py) runs this source with "lean"
LEAN_AUDIT_KIND = "lean_engine_audit"


def _same_output(left, right):
    """Exact structural equality of two engine outputs (types included; NaN equals NaN)."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_output(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_output(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and math.isnan(left):
        return math.isnan(right)
    return left == right


def run_economic_engine(frames, marks, funding_events, profile, **kwargs):
    """The funded engine. By default the same strategy/broker source runs on the lean
    Backtrader drop-in; ``TRADEBOTU_ENGINE=backtrader`` forces Backtrader itself and
    ``verify`` runs both. A rotating sample of lean runs (keyed by the economic input
    hash, see evidence_cache.audit_due) is re-run on Backtrader and must be identical."""
    import os
    mode = os.environ.get("TRADEBOTU_ENGINE", "lean")
    if mode not in {"lean", "backtrader", "verify"}:
        raise ValueError("TRADEBOTU_ENGINE must be lean, backtrader or verify")
    observed = isinstance(profile, dict) and profile.get("stop_fill_model") == "observed_depth_mark_events_v1"
    if _ENGINE_BACKEND != "backtrader" or mode == "backtrader" or observed:
        return _run_economic_engine(frames, marks, funding_events, profile, **kwargs)
    import copy
    import itertools
    from backtrader.order import OrderBase
    evidence_cache, lean_backtrader = (_optional_execution_module(name) for name in ("evidence_cache", "lean_backtrader"))
    if evidence_cache is None or lean_backtrader is None:
        return _run_economic_engine(frames, marks, funding_events, profile, **kwargs)  # sources not staged here
    first_ref = next(copy.copy(OrderBase.refbasis))  # peek: order refs are a process-global counter
    try:
        lean = lean_backtrader.twin()._run_economic_engine(frames, marks, funding_events, profile, **kwargs)
    except ValueError as exc:
        if not str(exc).startswith(lean_backtrader.UNSUPPORTED):
            raise
        OrderBase.refbasis = itertools.count(first_ref)
        return _run_economic_engine(frames, marks, funding_events, profile, **kwargs)  # outside the lean scope
    if mode == "verify" or evidence_cache.audit_due(LEAN_AUDIT_KIND, lean["economic_input_hash"]):
        after_lean = next(copy.copy(OrderBase.refbasis))
        OrderBase.refbasis = itertools.count(first_ref)  # the reference run draws the same refs
        reference = _run_economic_engine(frames, marks, funding_events, profile, **kwargs)
        if next(copy.copy(OrderBase.refbasis)) != after_lean or not _same_output(lean, reference):
            raise RuntimeError("lean engine output differs from Backtrader for economic input " + lean["economic_input_hash"])
    return lean


def _run_economic_engine(frames, marks, funding_events, profile, *, exchange_rules=None, funding_debit_multiplier=1., rule_lifecycle=None, portfolio_wallet_policy=None, **config):
    """Same shared strategy lifecycle/broker, extended before any orders execute."""
    profile = validate_profile(profile)
    single_compat = (portfolio_wallet_policy == "explicit_single_position_v1_compatibility"
        and profile["schema_version"] == PROFILE_SCHEMA and config.get("side") == "MIXED"
        and rule_lifecycle is not None)
    if portfolio_wallet_policy is not None and not single_compat:
        raise ValueError("explicit single-wallet compatibility requires v1 diagnostic mixed lifecycle execution")
    lifecycle_inputs = None
    if rule_lifecycle is not None:
        from research.execution.rule_lifecycle_inputs import validate_contract, validate_frame_inputs, SINGLE_OWNER
        rule_lifecycle = validate_contract(rule_lifecycle)
        if (config.get("horizon", 96) != rule_lifecycle["base_horizon"] or config.get("extensions") is not None
                or config.get("loss_pause", False) or config.get("legacy_reservations", False)):
            raise ValueError("v8 lifecycle cannot mix with legacy exit/pause/reservation policies")
        if profile["stop_fill_model"] not in {"mark_cross_adverse_trade_range_v1", SUBBAR_STOP_MODEL}:
            raise ValueError("CAPABILITY_REQUIRED: observed event v8 lifecycle integration is not complete")
        if any(policy is not None for policy in rule_lifecycle.get("position_risks", {}).values()) and profile["schema_version"] in RELEASE_PROFILE_SCHEMAS:
            raise ValueError("CAPABILITY_REQUIRED: volatility-scaled sizing is not a release/runtime profile capability")
        mixed = config.get("side") == "MIXED"
        if (SINGLE_OWNER in rule_lifecycle["checkpoints"]) == mixed or (not mixed and set(rule_lifecycle["checkpoints"]) != {SINGLE_OWNER}):
            raise ValueError("checkpoint owner roster differs from the execution direction contract")
        lifecycle_inputs = {symbol: validate_frame_inputs(frame, expected_contract=rule_lifecycle)
                            for symbol, frame in frames.items()}
    elif any("rule_lifecycle_inputs" in frame.attrs for frame in frames.values()):
        raise ValueError("checkpoint inputs require the separately registered lifecycle contract")
    event_facts = None
    stop_subbars = None
    if profile["stop_fill_model"] == SUBBAR_STOP_MODEL:
        from research.execution.subbar_stops import validate_subbars
        if not isinstance(exchange_rules, dict) or set(exchange_rules) != {"filters", "stop_subbars"}:
            raise ValueError("5m stop execution requires registered trade/mark subbar snapshots")
        stop_subbars = validate_subbars(exchange_rules["stop_subbars"], frames, marks)
        exchange_rules = exchange_rules["filters"]
    if profile["stop_fill_model"] == "observed_depth_mark_events_v1":
        from research.execution.event_contract import validate_capture, validate_tiers
        if not isinstance(exchange_rules, dict) or set(exchange_rules) != {"filters", "maintenance", "capture"}:
            raise ValueError("observed execution requires registered book capture, filters and dated maintenance tiers")
        event_facts = dict(exchange_rules)
        event_facts["capture"] = validate_capture(event_facts["capture"], frames, next(iter(frames.values())).index[0],
            next(iter(frames.values())).index[-1]+pd.Timedelta(hours=1), profile["event_execution"])
        validate_tiers(event_facts["maintenance"], frames)
        exchange_rules = event_facts["filters"]
    validate_exchange_rules(exchange_rules, frames)
    _validate_engine_config(config)
    if isinstance(funding_debit_multiplier, bool) or not isinstance(funding_debit_multiplier, (float, int)) or not math.isfinite(funding_debit_multiplier) or not 1 <= funding_debit_multiplier <= 10:
        raise ValueError("bounded funding debit stress required")
    policies = None
    if config.get("side") == "MIXED":
        if not single_compat and profile["schema_version"] not in {PORTFOLIO_PROFILE_SCHEMA, RELEASE_PROFILE_SCHEMA}:
            raise ValueError("mixed portfolio requires an explicit v2 shared-wallet profile")
        policies = {}
        for symbol, frame in frames.items():
            selected = frame.attrs.get("signal_policies")
            program_hash = frame.attrs.get("portfolio_program_hash")
            if not isinstance(selected, dict) or not isinstance(program_hash,str) or len(program_hash) != 64 or any(c not in "0123456789abcdef" for c in program_hash):
                raise ValueError("mixed signals require their registered program and component ownership")
            bar_keys = set(_iso_texts(frame.index))
            for key, policy in selected.items():
                if (key not in bar_keys or not isinstance(policy, dict)
                        or set(policy) != {"side", "component_id", "component_candidate_id", "component_candidate_version", "component_program_hash"}
                        or policy["side"] not in {"LONG", "SHORT"}
                        or any(not isinstance(v, str) or not v for v in policy.values())
                        or len(policy["component_program_hash"]) != 64 or any(c not in "0123456789abcdef" for c in policy["component_program_hash"])):
                    raise ValueError("invalid mixed signal component metadata")
            if any(t.isoformat() not in selected for t in frame.index[frame.setup.astype(bool)]):
                raise ValueError("mixed signal has no component owner")
            policies[symbol] = selected
            if rule_lifecycle is not None and any(row["component_id"] not in rule_lifecycle["checkpoints"] for row in selected.values()):
                raise ValueError("selected component is not a registered checkpoint owner")
    elif any("signal_policies" in frame.attrs for frame in frames.values()):
        raise ValueError("component ownership requires explicit mixed execution")
    if not frames or set(frames) != set(marks) or set(frames) != set(profile["symbol_priority"]):
        raise ValueError("economic inputs must cover the exact symbol universe")
    indexes = [frame.index for frame in frames.values()]
    if any(not index.equals(indexes[0]) for index in indexes[1:]):
        raise ValueError("economic execution requires one synchronized symbol clock")
    buckets = {}
    seen = set()
    for event in funding_events:
        if not isinstance(event, dict) or set(event) != {"symbol", "timestamp", "funding_rate", "mark_price"}:
            raise ValueError("actual funding event requires exact source fields")
        symbol, stamp = event["symbol"], pd.Timestamp(event["timestamp"])
        if symbol not in frames or pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
            raise ValueError("funding event requires registered symbol and UTC timestamp")
        key = (symbol, stamp)
        if key in seen:
            raise ValueError("duplicate funding event")
        seen.add(key)
        if any(isinstance(event[k], bool) or not isinstance(event[k], (int, float))
               or not math.isfinite(event[k]) for k in ("funding_rate", "mark_price")) or event["mark_price"] <= 0:
            raise ValueError("funding requires finite rate and positive actual mark price")
        if not indexes[0][0] <= stamp < indexes[0][-1] + pd.Timedelta(hours=1):
            raise ValueError("funding event outside execution scope")
        buckets.setdefault((symbol, stamp.floor("h")), []).append({**event, "timestamp": stamp})
    for events in buckets.values():
        events.sort(key=lambda row: row["timestamp"])
    # The large immutable OHLC groups enter the hash as their canonical JSON
    # text, memoized on exact table content (identical bytes, no re-encoding).
    fragments = dict(marks=_table_json_fragment("marks", {symbol: marks[symbol] for symbol in marks}, ["open", "high", "low", "close"],
        lambda: _symbol_json({symbol: _ohlc_json(marks[symbol], ["open", "high", "low", "close"]) for symbol in marks})))
    base_input_hash = hash_engine_inputs(frames)  # frames are not mutated below; reused in the output
    financial_source = dict(profile=profile, exchange_rules=event_facts or exchange_rules,
        base_input_hash=base_input_hash, marks=_FRAGMENT_SLOT + "marks",
        funding=[{**event, "timestamp": event["timestamp"].isoformat()} for key in sorted(buckets)
                 for event in buckets[key]])
    if policies is not None:
        financial_source["rule_components"] = {s: dict(program_hash=f.attrs["portfolio_program_hash"], policies=policies[s]) for s,f in frames.items()}
    if single_compat:
        financial_source["portfolio_wallet_policy"] = portfolio_wallet_policy
    if stop_subbars is not None:
        fragments["stop_subbars"] = _table_json_fragment("stop_subbars",
            {f"{symbol}\x00{kind}": table for symbol, pair in stop_subbars.items() for kind, table in pair.items()}, None,
            lambda: _symbol_json({symbol: _symbol_json({kind: _ohlc_json(table) for kind, table in pair.items()})
                for symbol, pair in stop_subbars.items()}))
        financial_source["stop_subbars"] = _FRAGMENT_SLOT + "stop_subbars"
    if funding_debit_multiplier != 1: financial_source["funding_debit_multiplier"] = funding_debit_multiplier
    if event_facts is not None:
        from research.execution.event_contract import stamp
        for symbol, rows in event_facts["capture"]["streams"].items():
            mark = marks[symbol]
            for row in rows:
                opened = stamp(row["mark_at"]).floor("h")
                if opened < mark.index[0]: continue  # Fresh pre-scope seed only.
                if opened not in mark.index or not float(mark.loc[opened,"low"])-1e-9 <= row["mark_price"] <= float(mark.loc[opened,"high"])+1e-9:
                    raise ValueError("observed mark contradicts its source-hour mark snapshot")
    economic_input_hash = _hash_with_fragments(financial_source, fragments)
    cerebro = bt.Cerebro(stdstats=False, cheat_on_open=True)
    if event_facts is not None:
        from research.execution.event_broker import ObservedEventBroker
        broker = ObservedEventBroker(profile, buckets, event_facts)
    else:
        broker = EconomicBroker(profile, buckets)
    broker.cerebro = cerebro
    broker.funding_debit_multiplier = funding_debit_multiplier
    broker.exchange_rules = exchange_rules
    cerebro.setbroker(broker)
    if stop_subbars is not None:
        broker.stop_subbars = stop_subbars
    broker.setcash(profile["initial_equity_usdt"])
    broker.set_coo(True)
    # Timed close exits explicitly opt in via order.info.coc. Entry and risk
    # exits explicitly opt out; enabling the broker flag must not delay them.
    broker.set_coc(True)
    # Futures SHORTs reserve margin; sale proceeds are not wallet cash.
    broker.set_shortcash(False)
    broker.setcommission(commission=(profile["fee_bps_per_side"] + profile["slippage_bps_per_side"]) / 10000,
                         percabs=True, stocklike=True, leverage=profile["leverage"])
    for symbol, source in sorted(frames.items()):
        frame = _validated_engine_frame(symbol, source)
        mark = marks[symbol]
        if not mark.index.equals(source.index) or set(mark.columns) != {"open", "high", "low", "close"}:
            raise ValueError("mark snapshot must cover every exact execution candle")
        if not all(pd.api.types.is_numeric_dtype(mark[column]) and not pd.api.types.is_bool_dtype(mark[column]) for column in mark.columns):
            raise ValueError("mark prices must be numeric")
        values = mark.to_numpy(dtype=float)
        if (not (np.isfinite(values).all() and (values > 0).all())
                or (mark.high < mark[["open", "close"]].max(axis=1)).any()
                or (mark.low > mark[["open", "close"]].min(axis=1)).any()):
            raise ValueError("invalid mark OHLC envelope")
        for column in ("open", "high", "low", "close"):
            frame["mark_" + column] = mark[column].to_numpy()
        cerebro.adddata(EconomicFeed(dataname=frame), name=symbol)
    cerebro.addstrategy(EconomicStrategy, **config, economic_profile=profile, exchange_rules=exchange_rules, signal_policies=policies,
                        rule_lifecycle=rule_lifecycle, lifecycle_inputs=lifecycle_inputs)
    result = cerebro.run(runonce=False, preload=False)[0]
    if result.errors:
        raise RuntimeError(str(result.errors))
    expected = {(symbol, text) for symbol, frame in frames.items() for text in _iso_texts(frame.index)}
    actual = {(row["symbol"], row["bar_open"]) for row in result.decisions}
    if expected != actual or len(result.decisions) != len(expected):
        raise RuntimeError("economic decision trace incomplete or duplicated")
    cash = broker.getcash()
    reconstructed = profile["initial_equity_usdt"] + math.fsum(row["net_pnl_usdt"] for row in result.rows)
    flat = not result.unfinished["open"]
    if flat and not math.isclose(cash, reconstructed, rel_tol=0, abs_tol=1e-7):
        raise RuntimeError("cash ledger does not reconcile with broker wallet")
    violations = []
    max_horizon = max([config.get("horizon", 96)] + [rule["horizon"] for rule in (config.get("extensions") or {}).values() if rule])
    if rule_lifecycle is not None:
        max_horizon = max([max_horizon] + [rule["horizon_bars"] for rule in rule_lifecycle["checkpoints"].values() if rule]
                          + [rule["max_horizon_bars"] for rule in rule_lifecycle.get("continuations", {}).values() if rule])
    for row in result.rows:
        if row["bars_held"] > max_horizon:
            violations.append(dict(symbol=row["symbol"], entry_time=row["entry_time"], reason="maximum_horizon_exceeded", bars_held=row["bars_held"]))
    for request in result.risk_exit_requests:
        closed = next((row for row in result.rows if row["symbol"] == request["symbol"] and row["entry_time"] == request["entry_time"]), None)
        deadline = utc(request["requested_at"]) + (pd.Timedelta(milliseconds=profile["event_execution"]["exit_ttl_ms"]) if event_facts is not None else pd.Timedelta(0))
        if closed is not None and utc(closed["exit_time"]) > deadline:
            violations.append(dict(**request, reason="risk_exit_missed_next_open", exit_time=closed["exit_time"]))
    if violations:
        raise RuntimeError("economic lifecycle violates exit ownership/deadline: " + str(violations))
    output = dict(trades=result.rows, events=result.audit, orders=result.orders, decisions=result.decisions,
        engine_input_hash=base_input_hash, economic_input_hash=economic_input_hash, unfinished=result.unfinished,
        funding_cash_events=broker.cash_events, wallet_timeline=result.timeline, risk_breaches=result.breaches,
        risk_exit_requests=result.risk_exit_requests, lifecycle_violations=violations,
        final_cash_usdt=cash, final_equity_usdt=result._equity(), broker_cash_match=flat,
        exchange_rules_status="NOT_VALIDATED" if profile["exchange_rules_mode"] == "continuous_quantity_diagnostic_only" else "DATED_RULES_REQUIRED",
        stop_fill_model=profile["stop_fill_model"])
    if rule_lifecycle is not None:
        output.update(rule_lifecycle=rule_lifecycle, checkpoint_decisions=result.lifecycle_decisions,
                      closed_outcomes=result.closed_outcomes,
                      loss_pause_state=None if result.loss_state is None else result.loss_state.snapshot(),
                      lifecycle_open_positions={symbol:dict(row) for symbol,row in result.real.items()})
        if "signal_exits" in rule_lifecycle:
            output.update(signal_exit_decisions=result.signal_exit_decisions,
                          continuation_decisions=result.continuation_decisions)
    if event_facts is not None:
        output["execution_realism"] = broker.realism()
        for event in output["execution_realism"]["liquidations"]: event.pop("entry_ref", None)
        output["wallet_timeline"] = broker.event_timeline or result.timeline
        output["risk_breaches"] += [dict(time=r["time"], period=p) for r in broker.event_timeline for p in r["breaches"]]
        output["final_equity_usdt"] = broker._equity()
        output["unfinished"]["broker_orders"] = [dict(symbol=o.data._name, kind=o.info.get("kind"), remaining=abs(o.executed.remsize))
            for o in broker.pending if o.alive() and (o.parent is None or bool(broker.positions[o.data]))]
    return output
