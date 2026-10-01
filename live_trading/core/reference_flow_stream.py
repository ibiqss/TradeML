"""Bounded aggregate-trade coverage state; no tick archive or order client.

The first observed hour is deliberately incomplete. Later hours are attested
only after a contiguous aggregate ID crosses their end. On a sequence gap the
caller must fetch the missing IDs, in order, before delivering the newer event.
Persist this state together with emitted bars before acknowledging progress.
"""
from copy import deepcopy
from datetime import datetime, timezone
from collections.abc import Mapping
import hashlib
import json
import math


class AggregateGap(RuntimeError):
    def __init__(self, first, last):
        self.first, self.last = first, last
        super().__init__(f"AGGREGATE_GAP:{first}:{last}")


def iso(milliseconds):
    return datetime.fromtimestamp(milliseconds / 1000, timezone.utc).isoformat()


class ReferenceFlowStream:
    def __init__(self, state=None):
        self.state = deepcopy(state) if state else dict(last_id=None, last_time=None,
            bar_open=None, complete_start=None, totals=None, recent_events=[])
        # Keep a bounded semantic digest window so reconnect overlap cannot
        # silently hide a changed payload for an already committed ID.
        self.state.setdefault("recent_events", [])

    @staticmethod
    def _event_digest(ident, when, price, quantity, is_sell):
        body=json.dumps(dict(id=ident,time=when,price=price,quantity=quantity,
                             is_sell=is_sell),sort_keys=True,separators=(",",":"))
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def accept(self, event):
        if not isinstance(event,Mapping):
            raise ValueError("INVALID_AGGREGATE_TRADE")
        ident, when = event.get("a"), event.get("T")
        try:
            price, quantity = float(event["p"]), float(event["q"])
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError("INVALID_AGGREGATE_TRADE")
        if (type(ident) is not int or ident < 0 or type(when) is not int or when < 0
                or type(event.get("m")) is not bool or not math.isfinite(price)
                or not math.isfinite(quantity) or price <= 0 or quantity <= 0):
            raise ValueError("INVALID_AGGREGATE_TRADE")
        quote = price * quantity
        if not math.isfinite(quote) or quote <= 0:
            raise ValueError("INVALID_AGGREGATE_TRADE")
        digest=self._event_digest(ident,when,price,quantity,event["m"])
        old = self.state
        if old["last_id"] is not None:
            if ident <= old["last_id"]:
                for known in old.get("recent_events", []):
                    if len(known)>=2 and known[0]==ident and known[1]!=digest:
                        raise RuntimeError("AGGREGATE_DUPLICATE_CONFLICT")
                return []  # REST/WebSocket reconnect overlap, already committed.
            if ident != old["last_id"] + 1:
                raise AggregateGap(old["last_id"] + 1, ident - 1)
            if when < old["last_time"]:
                raise ValueError("AGGREGATE_TIME_REGRESSION")
        state = deepcopy(old)
        bucket = when // 3600000 * 3600000
        completed = []
        if state["bar_open"] is None:
            state["bar_open"] = bucket
            state["complete_start"] = bucket + 3600000
            state["totals"] = self.empty()
        while state["bar_open"] < bucket:
            completed.append(dict(bar_open=iso(state["bar_open"]),
                bar_close=iso(state["bar_open"] + 3600000),
                coverage_verified=state["bar_open"] >= state["complete_start"],
                first_id=state["totals"]["first_id"], last_id=state["last_id"],
                coverage_end_event=iso(when), **{k:v for k,v in state["totals"].items() if k != "first_id"}))
            state["bar_open"] += 3600000
            state["totals"] = self.empty()
        row = state["totals"]
        if row["first_id"] is None:
            row["first_id"] = ident
        row["agg_trade_count"] += 1
        row["agg_trade_quote_volume"] += quote
        row["agg_delta_quote_volume"] += -quote if event["m"] else quote
        row["agg_max_trade_quote"] = max(row["agg_max_trade_quote"], quote)
        side = "sell" if event["m"] else "buy"
        for cutoff, label in ((10000, "10k"), (50000, "50k")):
            if quote >= cutoff:
                row[f"agg_large_{side}_quote_{label}"] += quote
        if not all(math.isfinite(float(row[name])) for name in row if name != "first_id"):
            raise RuntimeError("AGGREGATE_OVERFLOW")
        state["last_id"], state["last_time"] = ident, when
        recent=[known for known in state.get("recent_events", [])
                if len(known)>=1 and known[0]!=ident]
        recent.append([ident,digest])
        state["recent_events"]=recent[-128:]
        self.state = state
        return completed

    @staticmethod
    def empty():
        return dict(first_id=None, agg_trade_count=0, agg_trade_quote_volume=0.,
            agg_delta_quote_volume=0., agg_max_trade_quote=0.,
            agg_large_buy_quote_10k=0., agg_large_sell_quote_10k=0.,
            agg_large_buy_quote_50k=0., agg_large_sell_quote_50k=0.)
