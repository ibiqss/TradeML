"""Realized-outcome-only rolling pause, persisted in broker state."""
from datetime import timedelta
from .frozen_model import utc

VERSION = "two_realized_losses_48h_pause48h_v1"


def key(position):
    if position.get("candidate_id") != "LONG_FROZEN_CORE_69K" or not position.get("candidate_version"):
        raise ValueError("rolling pause requires exact versioned LONG identity")
    return position["candidate_id"] + ":" + position["candidate_version"]


def record(state, trade):
    if trade.get("reference_pause") != VERSION:
        return
    scope = key(trade)
    if float(trade["net_return_bps"]) >= 0:
        return
    now = utc(trade.get("costs_available_at") or trade["exit_time"])
    previous = state.setdefault("reference_pauses", {}).get(scope, {})
    event = trade["symbol"] + ":" + trade["signal_time"] + ":" + trade["exit_time"]
    losses = [x for x in previous.get("losses", []) if utc(x["available_at"]) >= now-timedelta(hours=48)]
    if any(x["id"] == event for x in losses):
        return
    losses.append(dict(id=event, available_at=now.isoformat()))
    until = previous.get("until")
    if len(losses) >= 2:
        proposed = now + timedelta(hours=48)
        until = max(proposed, utc(until)).isoformat() if until else proposed.isoformat()
    state["reference_pauses"][scope] = dict(losses=losses, until=until)


def paused(state, identity, decision_at):
    if identity.get("reference_pause") != VERSION:
        return False
    until = state.get("reference_pauses", {}).get(key(identity), {}).get("until")
    return until is not None and utc(decision_at) < utc(until)
