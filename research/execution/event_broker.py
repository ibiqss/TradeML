"""Observed-event mode of the existing funded Backtrader broker.

Signals remain hourly. Only broker execution advances through observed books;
depth is consumed once per snapshot, and partial entries are protected at once.
These are conditional paper fills, never claims of actual exchange execution.
"""
from collections import deque
import math
import backtrader as bt
import pandas as pd

from research.execution.economic_backtrader import EconomicBroker
from research.execution.event_contract import stamp, maintenance, coverage
from analysis.strategy_factory.backtrader_reference_strategy import utc


class ObservedEventBroker(EconomicBroker):
    def __init__(self, profile, funding, facts):
        super().__init__(profile, funding)
        self.facts = facts
        self.policy = profile["event_execution"]
        self.intents = {}
        self.fill_events = []
        self.execution_issues = []
        self.event_timeline = []
        self.liquidations = []
        self.liquidation_cost = {}
        self.last_quote = {}
        self._fill_quantity = 0.0
        self.set_filler(lambda order, price, ago: self._fill_quantity)
        self._peak = profile["initial_equity_usdt"]
        self._period_peaks = {}
        self.halted = False
        self.funding_debits = 0.0
        self.liquidating = False
        self.quote_buckets = {}
        for symbol, rows in facts["capture"]["streams"].items():
            for row in rows:
                self.quote_buckets.setdefault((symbol, stamp(row["available_at"]).floor("h")), []).append(row)

    def _try_exec(self, order):
        if order.alive() and order.ref not in self.intents:
            now = utc(bt.num2date(order.data.datetime[0]))
            # cheat-on-open entries are submitted at this opening; other
            # orders were decided at the preceding hourly close.
            self.intents[order.ref] = dict(submitted=now, ready=now + pd.Timedelta(milliseconds=self.policy["latency_ms"]), triggered=False)

    def _bracketize(self, order, cancel=False):
        if order.parent is None and order.info.get("kind") == "entry":
            # A partially filled entry may be canceled without removing its
            # protection. Protection size is owned by the actual position.
            children = list(self._pchildren.get(order.ref, ()))[1:]
            for child in children:
                if self.positions[order.data]: child.activate()
                elif cancel and child.alive(): self.cancel(child)
            return
        super()._bracketize(order, cancel=cancel)

    def _fund_event(self, data, event):
        key = (data._name, event["timestamp"])
        if key in self.processed_funding: return
        self.processed_funding.add(key)
        position = self.positions[data]
        if not position: return
        ref = self.entry_refs[data]
        amount = -position.size * event["mark_price"] * event["funding_rate"]
        if amount < 0: amount *= self.funding_debit_multiplier
        self.cash += amount
        self.funding_debits -= min(amount,0.0)
        self.entry_funding[ref] = self.entry_funding.get(ref, 0.0) + amount
        self.cash_events.append(dict(symbol=data._name, time=event["timestamp"].isoformat(), quantity=float(position.size),
            rate=event["funding_rate"], mark_price=event["mark_price"], amount_usdt=amount, entry_ref=ref,
            availability_basis="source_event_time_not_receipt_proof"))

    def _expire_entries(self, now):
        for order in list(self.pending):
            if order is None or not order.alive() or order.info.get("kind") != "entry": continue
            intent = self.intents.get(order.ref)
            if intent is not None and now >= intent["submitted"]+pd.Timedelta(milliseconds=self.policy["entry_ttl_ms"]):
                order.addinfo(cancel_at=(intent["submitted"]+pd.Timedelta(milliseconds=self.policy["entry_ttl_ms"])).isoformat())
                self.cancel(order)

    def _equity(self):
        value = self.cash
        for data, p in self.positions.items():
            if p:
                row = self.last_quote.get(data._name)
                mark = row["mark_price"] if row else p.price
                value += abs(p.size)*p.price/self.profile["leverage"] + p.size*(mark-p.price)
        return value

    def _record_wallet(self, now):
        equity = self._equity()
        self._peak = max(self._peak, equity)
        dd = 100*(self._peak-equity)/self._peak
        reasons = []
        usage = self.portfolio_usage(now)
        gross, margin, mm = (usage[k] for k in ("gross_notional_usdt", "reserved_margin_usdt", "maintenance_usdt"))
        measures = dict(gross_exposure_pct=100*gross/equity if equity > 0 else None,
            margin_pct=100*margin/equity if equity > 0 else None,maintenance_utilization_pct=100*mm/equity if equity > 0 else None)
        for field,limit in (("gross_exposure_pct","max_gross_exposure_pct"),("margin_pct","max_margin_pct"),("maintenance_utilization_pct","max_maintenance_utilization_pct")):
            if measures[field] is None or measures[field] > self.profile[limit]: reasons.append(field)
        if "max_open_stop_risk_pct" in self.profile:
            measures["open_stop_risk_pct"] = 100*usage["open_stop_risk_usdt"]/equity if equity > 0 else None
            if measures["open_stop_risk_pct"] is None or measures["open_stop_risk_pct"] > self.profile["max_open_stop_risk_pct"]:
                reasons.append("open_stop_risk")
            if len(usage["occupied_symbols"]) > self.profile["max_positions"]: reasons.append("position_limit")
        if dd >= self.profile["max_total_drawdown_pct"]: reasons.append("total")
        for period, limit in ((now.strftime("day:%Y-%m-%d"), "max_daily_drawdown_pct"), (now.strftime("week:%G-%V"), "max_weekly_drawdown_pct")):
            peak = max(self._period_peaks.get(period, self.event_timeline[-1]["equity_usdt"] if self.event_timeline else self.profile["initial_equity_usdt"]), equity)
            self._period_peaks[period] = peak
            if peak > 0 and 100*(peak-equity)/peak >= self.profile[limit]: reasons.append(period)
        debits = self.funding_debits
        if debits > self.profile["initial_equity_usdt"]*self.profile["max_funding_debit_pct"]/100: reasons.append("funding")
        # Conservative event mode: an intrabar risk breach requires explicit
        # restart/new authorization; never reset it at a day/week boundary.
        if reasons: self.halted = True
        self.event_timeline.append(dict(time=now.isoformat(), equity_usdt=equity, cash_usdt=self.cash,
            drawdown_pct=dd, positions=sum(bool(p) for p in self.positions.values()), risk_halt=self.halted, breaches=reasons,
            gross_notional_usdt=gross,reserved_margin_usdt=margin,maintenance_usdt=mm,
            open_stop_risk_usdt=usage["open_stop_risk_usdt"],**measures))

    def _fill(self, order, row, books, *, now):
        data = order.data
        remaining = abs(order.executed.remsize)
        if order.info.get("kind") == "exit": remaining = min(remaining, abs(self.positions[data].size))
        side = "asks" if order.isbuy() else "bids"
        cash_budget = math.inf
        if order.info.get("kind") == "entry":
            p = self.positions[data]
            equity = self._equity()
            usage = self.portfolio_usage(now, reserve_entries=True, exclude_entry=order)
            rate = (self.profile["fee_bps_per_side"]+self.profile["slippage_bps_per_side"])/10000
            reserve = 0. if p else self.profile["cost_reserve_usdt"]
            cash_budget = max(0.0, min(self.profile["margin_per_trade_usdt"]*self.profile["leverage"],
                abs(p.size)*p.price+equity*self.profile["max_gross_exposure_pct"]/100-usage["gross_notional_usdt"],
                abs(p.size)*p.price+(equity*self.profile["max_margin_pct"]/100-usage["reserved_margin_usdt"])*self.profile["leverage"],
                abs(p.size)*p.price+max(0.,self.cash-usage["pending_cash_usdt"]-usage["closing_cost_reserve_usdt"]-reserve)/(1/self.profile["leverage"]+rate))
                -abs(p.size)*p.price)
            if "max_open_stop_risk_pct" in self.profile:
                cash_budget = min(cash_budget,max(0.,equity*self.profile["max_open_stop_risk_pct"]/100-usage["open_stop_risk_usdt"]-reserve)/(self.profile["stop_fraction"]+2*rate))
        quantity = cash = 0.0
        for level in books[side]:
            taken = min(remaining-quantity, level[1],max(0.0,cash_budget-cash)/level[0])
            if taken <= 0: break
            quantity += taken
            cash += taken*level[0]
        if quantity <= 1e-12: return
        # MARKET_LOT_SIZE is honored on every partial fill, never rounded up.
        filters = [r for r in self.facts["filters"][data._name] if stamp(r["valid_from"]) <= now < stamp(r["valid_until"])]
        if len(filters) != 1: raise ValueError("NON_COMPARABLE: dated quantity filters missing at fill")
        from decimal import Decimal, ROUND_FLOOR
        step = Decimal(str(filters[0]["quantity_step"]))
        quantity = float((Decimal(str(quantity))/step).to_integral_value(rounding=ROUND_FLOOR)*step)
        if quantity <= 1e-12: return
        # Consume only once, AFTER all sizing checks, preserving any depth
        # already consumed by an earlier safety exit in this snapshot.
        used = cash = 0.0
        for level in books[side]:
            taken = min(quantity-used, level[1])
            level[1] -= taken
            used += taken
            cash += taken*level[0]
            if used >= quantity-1e-12: break
        price = cash/quantity
        old_dt = data.datetime[0]
        before = abs(order.executed.size)
        order.addinfo(event_fill_at=now.isoformat(), close_fill=False, stop_fill_model=self.profile["stop_fill_model"])
        self._fill_quantity = quantity
        data.datetime[0] = bt.date2num(now.to_pydatetime())
        try: self._execute(order, ago=0, price=price)
        finally: data.datetime[0] = old_dt
        actual = abs(order.executed.size)-before
        if actual <= 0:
            raise RuntimeError("event fill rejected by funded broker; no fictional ledger allowed")
        if order.info.get("kind") == "entry":
            self.entry_refs[data] = order.ref
            for child in list(self._pchildren.get(order.ref, ())):
                if child is order: continue
                child.activate()
                child.executed.remsize = -self.positions[data].size
                sign = 1 if self.positions[data].size > 0 else -1
                from decimal import ROUND_CEILING
                tick = Decimal(str(filters[0]["price_tick"]))
                stop = Decimal(str(self.positions[data].price*(1-sign*self.profile["stop_fraction"])))
                child.created.price = float((stop/tick).to_integral_value(rounding=ROUND_CEILING if sign == 1 else ROUND_FLOOR)*tick)
                order.addinfo(actual_stop_price=child.created.price)
        if order.info.get("reason") == "LIQUIDATION":
            fee = actual*price*self.policy["liquidation_fee_bps"]/10000
            self.cash -= fee
            ref = self.entry_refs[data]
            self.liquidation_cost[ref] = self.liquidation_cost.get(ref, 0.0)+fee
        self.fill_events.append(dict(symbol=data._name, kind=order.info.get("kind"), reason=order.info.get("reason"),
            signal_time=order.info.get("signal_time"), time=now.isoformat(), sequence=row["sequence"],
            quantity=actual, price=price, remaining=abs(order.executed.remsize), actual_exchange_fill=False))
        if order.info.get("rule_component"): self.fill_events[-1].update(order.info.rule_component)

    def _exits(self, data, row, now):
        position = self.positions[data]
        orders = [o for o in self.pending if o is not None and o.data is data and o.alive()]
        entries = [o for o in orders if o.info.get("kind") == "entry"]
        exits = [o for o in orders if o.info.get("kind") == "exit"]
        if not position: return
        notional = abs(position.size)*row["mark_price"]
        usage = self.portfolio_usage(now)
        mm = usage["maintenance_usdt"]
        # Cross-margin wallet: cash + reserved margin + MTM, not the old
        # diagnostic isolated-rate approximation. Sum EVERY open position;
        # a liquidation event is latched until the shared wallet is flat.
        liquidation = self.liquidating or self._equity() <= mm + usage["gross_notional_usdt"]*self.policy["liquidation_fee_bps"]/10000
        if liquidation:
            self.liquidating = True
            self.halted = True
        protective = next((o for o in exits if o.exectype == bt.Order.Stop), None)
        cross = protective is not None and (row["mark_price"] <= protective.created.price if position.size > 0 else row["mark_price"] >= protective.created.price)
        reason = "LIQUIDATION" if liquidation else "WALLET_RISK_HALT" if self.halted else "PROTECTIVE_MARK_STOP" if cross else None
        if reason:
            for order in entries: self.cancel(order)
            if protective is None:
                protective = next(iter(exits), None)
            if protective is None:
                owner = entries[0].owner if entries else next(o.owner for o in self.orders if o.data is data)
                cls = bt.SellOrder if position.size > 0 else bt.BuyOrder
                protective = cls(owner=owner, data=data, size=abs(position.size), exectype=bt.Order.Market)
                protective.addinfo(kind="exit", signal_time=next(o.info.get("signal_time") for o in self.orders if o.ref == self.entry_refs[data]), close_fill=False, bars_held=0)
                original = next(o for o in self.orders if o.ref == self.entry_refs[data])
                if original.info.get("rule_component"): protective.addinfo(rule_component=original.info.rule_component)
                self.submit(protective, check=False)
            protective.activate()
            protective.addinfo(reason=reason)
            if protective.ref not in self.intents or not self.intents[protective.ref]["triggered"]:
                self.intents[protective.ref] = dict(submitted=now, ready=now+pd.Timedelta(milliseconds=self.policy["latency_ms"]), triggered=True)
            if liquidation and not any(e.get("entry_ref") == self.entry_refs[data] for e in self.liquidations):
                self.liquidations.append(dict(symbol=data._name, time=now.isoformat(), maintenance_usdt=mm, equity_usdt=self._equity(), entry_ref=self.entry_refs[data]))
            for other in exits:
                if other is not protective: self.cancel(other)
            protective.executed.remsize = -position.size

    def next(self):
        # Accept/validate orders via the existing broker, but _try_exec never
        # executes using hourly OHLC in this mode.
        bt.brokers.BackBroker.next(self)
        timeline = []
        for data in self.cerebro.datas:
            if not len(data): continue
            opened = utc(bt.num2date(data.datetime[0]))
            for event in self.funding.get((data._name, opened), ()):
                timeline.append((event["timestamp"], 0, data._name, data, event))
            for row in self.quote_buckets.get((data._name, opened), ()):
                when = stamp(row["available_at"])
                if opened <= when < opened+pd.Timedelta(hours=1): timeline.append((when, 1, data._name, data, row))
        priority = {symbol:i for i,symbol in enumerate(self.profile["symbol_priority"])}
        for now, kind, _, data, row in sorted(timeline, key=lambda x:(x[0],x[1],priority[x[2]])):
            self._expire_entries(now)
            if kind == 0:
                self._fund_event(data, row)
                self._record_wallet(now)
                for held in self.cerebro.datas:
                    quote = self.last_quote.get(held._name)
                    if self.positions[held] and quote is not None: self._exits(held, quote, now)
                continue
            if (now-stamp(row["exchange_at"]) > pd.Timedelta(milliseconds=self.policy["max_quote_age_ms"])
                    or now-stamp(row["mark_at"]) > pd.Timedelta(milliseconds=self.policy["max_mark_age_ms"])):
                self.execution_issues.append(dict(symbol=data._name, time=now.isoformat(), reason="stale_quote_or_mark"))
                continue
            self.last_quote[data._name] = row
            self._record_wallet(now)
            self._exits(data, row, now)
            books = {side:[list(v) for v in row[side]] for side in ("bids", "asks")}
            orders = [o for o in self.pending if o is not None and o.data is data and o.alive()]
            for order in sorted(orders, key=lambda o:(o.info.get("kind") == "entry", o.ref)):
                intent = self.intents.get(order.ref)
                if intent is None:
                    if order.exectype == bt.Order.Stop: continue
                    self._try_exec(order)
                    intent = self.intents[order.ref]
                if order.exectype == bt.Order.Stop and not intent["triggered"]: continue
                ttl = self.policy["entry_ttl_ms" if order.info.get("kind") == "entry" else "exit_ttl_ms"]
                if now > intent["submitted"]+pd.Timedelta(milliseconds=ttl):
                    if order.info.get("kind") == "entry": self.cancel(order)
                    else:
                        # Safety exits are never silently canceled. Retain
                        # residual protection; deadline failure blocks gates.
                        issue = dict(symbol=data._name, time=now.isoformat(), reason="exit_execution_deadline_missed")
                        if issue not in self.execution_issues: self.execution_issues.append(issue)
                if not order.alive() or now < intent["ready"]: continue
                if order.info.get("kind") == "entry" and self.halted:
                    self.cancel(order)
                    continue
                if order.info.get("kind") == "entry" and any(
                        p and (symbol._name not in self.last_quote or now-stamp(self.last_quote[symbol._name]["mark_at"]) > pd.Timedelta(milliseconds=self.policy["max_mark_age_ms"]))
                        for symbol,p in self.positions.items()):
                    continue  # Never size a new leg against an unknown/stale wallet mark.
                self._fill(order, row, books, now=now)
                # Protection checks use ACTUAL partial quantity immediately,
                # before a following mark/funding event, even before the
                # hourly strategy receives its queued broker notification.
                self._record_wallet(now)
                self._exits(data, row, now)
            self._get_value()
        self._expire_entries(max(utc(bt.num2date(d.datetime[0])) for d in self.cerebro.datas if len(d))+pd.Timedelta(hours=1))
        self.pending = deque(o for o in self.pending if o is not None and o.alive())

    def realism(self):
        return dict(model="CONDITIONAL_OBSERVED_BOOK_REPLAY", actual_exchange_fills_verified=False,
            coverage=coverage(self.facts["capture"], self.policy), issues=self.execution_issues,
            fill_events=self.fill_events, liquidations=self.liquidations,
            missing_execution_capabilities=[])
