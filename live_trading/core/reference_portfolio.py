"""Deterministic shared wallet for the three-reference paper deployment.

No exchange transport and no alpha logic. Callers supply contemporaneous mark
prices, verified exchange rules and adverse fills; this module sizes and books
them once. Funding and fills must be persisted with this state atomically by
the runtime owner. A stop is not a guaranteed loss bound.
"""
from copy import deepcopy
from decimal import Decimal, ROUND_FLOOR
import math


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("invalid " + name)
    return float(value)


def quantity_floor(value, step):
    positive(step, "quantity step")
    return float((Decimal(str(value)) / Decimal(str(step))).to_integral_value(rounding=ROUND_FLOOR) * Decimal(str(step)))


class ReferencePortfolio:
    def __init__(self, *, equity=100., global_cap=.20, state=None):
        positive(equity, "equity")
        if global_cap not in (.05, .10, .15, .20):
            raise ValueError("unsupported global risk cap")
        self.global_cap = global_cap
        self.state = deepcopy(state) if state is not None else dict(
            schema_version="three_reference_wallet_v1", global_cap=global_cap, wallet=float(equity), initial_equity=float(equity),
            peak=float(equity), max_dd=0., positions={}, processed={}, halted=False, violations=[])
        if self.state.get("schema_version") != "three_reference_wallet_v1":
            raise ValueError("wallet schema mismatch")
        if self.state.get("global_cap") != global_cap:
            raise ValueError("restored risk cap mismatch")
        for name in ("wallet", "initial_equity", "peak"):
            positive(self.state[name], name)

    @staticmethod
    def key(candidate, version, symbol):
        if not all(isinstance(x,str) and x and "::" not in x for x in (candidate,version,symbol)):
            raise ValueError("exact candidate/version/symbol required")
        return "::".join((candidate,version,symbol))

    @staticmethod
    def maintenance(notional, brackets):
        if not brackets:
            raise ValueError("NON_COMPARABLE: maintenance brackets missing")
        previous = 0.
        for bracket in brackets:
            floor, cap = bracket["floor"], bracket["cap"]
            rate, deduction = bracket["rate"], bracket["deduction"]
            if floor != previous or not 0 <= floor < cap or not 0 < rate < 1 or not 0 <= deduction:
                raise ValueError("invalid maintenance brackets")
            previous = cap
            if floor <= notional < cap:
                return max(0., notional * rate - deduction)
        raise ValueError("NON_COMPARABLE: notional outside maintenance evidence")

    def valuation(self, marks):
        unrealized = margin = maintenance = risk = 0.
        coins, sides, notionals, brackets = {}, {}, {}, {}
        for position in self.state["positions"].values():
            price = positive(marks.get(position["symbol"]), "current mark")
            quantity, direction = position["quantity"], position["direction"]
            unrealized += direction * quantity * (price - position["entry_price"])
            margin += quantity * position["entry_price"] / position["leverage"]
            symbol = position["symbol"]
            if symbol in brackets and brackets[symbol] != position["brackets"]:
                raise ValueError("inconsistent symbol maintenance snapshot")
            brackets[symbol] = position["brackets"]
            notionals[symbol] = notionals.get(symbol,0.) + quantity*price
            # Risk from current MTM equity to the protective stop; reserves are
            # charged once in PnL, here they only reduce admission capacity.
            loss = max(0., direction * (price-position["stop_price"])) * quantity + quantity * price * position["close_buffer"]
            risk += loss
            coins[position["symbol"]] = coins.get(position["symbol"], 0.) + loss
            sides[position["side"]] = sides.get(position["side"], 0.) + loss
        maintenance = sum(self.maintenance(amount,brackets[symbol]) for symbol,amount in notionals.items())
        return dict(equity=self.state["wallet"]+unrealized, margin=margin, maintenance=maintenance,
                    risk=risk, coins=coins, sides=sides)

    def violations(self, valuation):
        equity = valuation["equity"]
        reasons = []
        if equity <= 0 or (self.state["positions"] and equity <= valuation["maintenance"]):
            reasons.append("MAINTENANCE_OR_INSOLVENCY")
        if valuation["margin"] > equity * .85 + 1e-9:
            reasons.append("MARGIN_CAP")
        if (valuation["risk"] > equity*self.global_cap+1e-9
                or any(v > equity*.10+1e-9 for v in valuation["coins"].values())
                or any(v > equity*.15+1e-9 for v in valuation["sides"].values())):
            reasons.append("OPEN_RISK_CAP")
        return reasons

    def mark(self, marks, timestamp):
        value = self.valuation(marks)
        self.state["peak"] = max(self.state["peak"], value["equity"])
        dd = 1 - value["equity"] / self.state["peak"]
        self.state["max_dd"] = max(self.state["max_dd"], dd)
        reasons = self.violations(value)
        if dd > .20 + 1e-12:
            reasons.append("DRAWDOWN_CAP")
        if reasons:
            self.state["halted"] = True
            self.state["violations"].append(dict(timestamp=timestamp,reasons=reasons))
        return dict(**value, drawdown=dd, halted=self.state["halted"])

    def enter(self, event_id, request, marks):
        if event_id in self.state["processed"]:
            return deepcopy(self.state["processed"][event_id])
        def reject(reason):
            result = dict(status="BLOCKED", reason=reason, event_id=event_id)
            self.state["processed"][event_id] = result
            return result
        if self.state["halted"]:
            return reject("SAFETY_HALT")
        candidate, version, symbol = (request[k] for k in ("candidate_id","candidate_version","symbol"))
        key = self.key(candidate,version,symbol)
        if key in self.state["positions"]:
            return reject("DUPLICATE_CANDIDATE_VERSION_SYMBOL")
        side = request["side"]
        if side not in ("LONG", "SHORT"):
            raise ValueError("invalid side")
        direction = 1 if side=="LONG" else -1
        price, stop = positive(request["entry_price"], "entry price"), positive(request["stop_price"], "stop price")
        distance = direction * (price-stop) / price
        leverage, risk_fraction = request["leverage"], request["risk_fraction"]
        if type(leverage) is not int or not 1 <= leverage <= 10 or risk_fraction not in (.005,.01,.02,.03,.04,.05):
            raise ValueError("unsupported leverage/risk")
        buffer, fee_rate = request["cost_buffer"], request["entry_fee_rate"]
        if not all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0 for x in (buffer,fee_rate)) or distance<=0:
            raise ValueError("adverse stop/nonnegative costs required")
        rules = request["exchange_rules"]
        if rules.get("status") != "VERIFIED":
            return reject("NON_COMPARABLE_EXCHANGE_RULES")
        before = self.valuation(marks)
        equity = before["equity"]
        if self.violations(before) or equity<=0:
            return reject("CURRENT_CAP_BREACH")
        unit_risk = price*(distance+buffer)
        capacity = min(equity*risk_fraction,
                       max(0.,equity*self.global_cap-before["risk"]),
                       max(0.,equity*.10-before["coins"].get(symbol,0.)),
                       max(0.,equity*.15-before["sides"].get(side,0.)))
        # Include fee-driven equity reduction in both margin and risk caps.
        risk_qty = capacity/(unit_risk+price*fee_rate*max(self.global_cap,.15))
        margin_qty = max(0.,equity*.85-before["margin"])/(price/leverage+price*fee_rate*.85)
        max_quantity = positive(rules.get("max_quantity", 1e30), "max quantity")
        quantity = quantity_floor(min(risk_qty,margin_qty,max_quantity), rules["quantity_step"])
        if quantity < rules.get("min_quantity", rules["quantity_step"]) or quantity*price < positive(rules["min_notional"],"min notional"):
            return reject("PRECISION_OR_MIN_NOTIONAL")
        # Conservative isolated-position sanity bound; portfolio cross-margin
        # maintenance is additionally checked with current marks below.
        maintenance = self.maintenance(price*quantity,rules["brackets"])
        aggregate = price*quantity + sum(p["quantity"]*marks[symbol] for p in self.state["positions"].values() if p["symbol"]==symbol)
        bracket = next((b for b in rules["brackets"] if b["floor"]<=aggregate<b["cap"]), None)
        if bracket is None or leverage > bracket.get("max_leverage", 10):
            return reject("EXCHANGE_LEVERAGE_BRACKET")
        if distance+buffer+maintenance/(price*quantity) >= 1/leverage:
            return reject("STOP_BEYOND_MARGIN_PROTECTION")
        position = dict(candidate_id=candidate,candidate_version=version,symbol=symbol,side=side,direction=direction,
                        quantity=quantity,entry_price=price,stop_price=stop,leverage=leverage,
                        close_buffer=buffer,brackets=deepcopy(rules["brackets"]),entry_fee=quantity*price*fee_rate)
        self.state["positions"][key] = position
        self.state["wallet"] -= position["entry_fee"]
        if self.violations(self.valuation(marks)):
            self.state["positions"].pop(key)
            self.state["wallet"] += position["entry_fee"]
            return reject("POST_FILL_CAP")
        result = dict(status="OPEN",event_id=event_id,key=key,**position)
        self.state["processed"][event_id] = result
        return deepcopy(result)

    def close(self, event_id, key, price, fee_rate):
        if event_id in self.state["processed"]:
            return deepcopy(self.state["processed"][event_id])
        positive(price,"exit price")
        if not isinstance(fee_rate,(int,float)) or not math.isfinite(fee_rate) or fee_rate<0:
            raise ValueError("invalid exit fee")
        position = self.state["positions"][key]
        gross = position["direction"]*position["quantity"]*(price-position["entry_price"])
        fee = position["quantity"]*price*fee_rate
        self.state["positions"].pop(key)
        self.state["wallet"] += gross-fee
        result = dict(status="CLOSED",event_id=event_id,key=key,gross_pnl=gross,exit_fee=fee,
                      funding_pnl=position.get("funding_pnl",0.),
                      net_pnl=gross-fee-position["entry_fee"]+position.get("funding_pnl",0.))
        self.state["processed"][event_id] = result
        return deepcopy(result)

    def fund(self, event_id, key, rate, mark):
        if event_id in self.state["processed"]:
            return deepcopy(self.state["processed"][event_id])
        positive(mark,"funding mark")
        if not isinstance(rate,(int,float)) or not math.isfinite(rate):
            raise ValueError("invalid funding rate")
        position = self.state["positions"][key]
        cash = -position["direction"]*position["quantity"]*mark*rate
        self.state["wallet"] += cash
        position["funding_pnl"] = position.get("funding_pnl",0.) + cash
        result = dict(status="FUNDING",event_id=event_id,key=key,cash_delta=cash)
        self.state["processed"][event_id] = result
        return deepcopy(result)

    def batch(self, *, timestamp, marks, funding=(), exits=(), entries=()):
        """Caller persists one resulting state and events in one SQLite commit."""
        before = deepcopy(self.state)
        try:
            events = [self.fund(**item) for item in sorted(funding,key=lambda x:x["event_id"])]
            # Scheduled exits at this open occur before any new admission.
            events += [self.close(**item) for item in sorted(exits,key=lambda x:x["event_id"])]
            self.mark(marks,timestamp)
            events += [self.enter(item["event_id"],item["request"],marks) for item in sorted(entries,
                key=lambda x:(x["request"]["candidate_id"],x["request"]["candidate_version"],x["request"]["symbol"],x["event_id"]))]
            valuation = self.mark(marks,timestamp)
            return dict(events=events,valuation=valuation)
        except BaseException:
            self.state = before
            raise
