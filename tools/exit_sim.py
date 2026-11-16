"""Stop, take-profit and trailing exits on hourly bars for tools/research_eval.py.

Distances are multiples of the daily sigma known at entry. Stops are checked before take-profits inside a bar (the conservative order; hourly bars cannot show which came first).
A stop fills at the stop price, or at the bar open if the bar gapped through it; a take-profit fills at its limit, or the open if better. The trailing stop moves only after a bar has closed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STOP_SLIP = 0.0005  # extra cost of a triggered market stop, per unit of notional


@dataclass(frozen=True)
class Exits:
    stop_sigma: float | None = None
    take_sigma: float | None = None
    trail_sigma: float | None = None


def exit_path(o, h, l, c, c0, side, stop=None, take=None, trail=None, activate=None, floor=False):
    """Bars after entry: arrays o, h, l, c; c0 entry price; distances as return fractions. Returns (bar index, exit price, reason).
    activate (2026-11-16, profit lock): the trailing stop is armed only once a closed bar is at least `activate` in our favour from c0;
    floor: an armed trailing stop never sits below the entry (a winner is not let turn into a loser). Exit reason LOCK for an armed trail."""
    stop_px = c0 * (1 - side * stop) if stop is not None else None
    take_px = c0 * (1 + side * take) if take is not None else None
    best, armed = c0, activate is None
    for k in range(len(c)):
        if stop_px is not None and (l[k] <= stop_px if side > 0 else h[k] >= stop_px):
            px = min(o[k], stop_px) if side > 0 else max(o[k], stop_px)
            return k, px, "LOCK" if activate is not None and armed else "STOP"
        if take_px is not None and (h[k] >= take_px if side > 0 else l[k] <= take_px):
            return k, max(o[k], take_px) if side > 0 else min(o[k], take_px), "TAKE"
        if trail is not None:
            best = max(best, c[k]) if side > 0 else min(best, c[k])
            armed = armed or side * (best / c0 - 1) >= activate
            if armed:
                lvl = best * (1 - side * trail)
                if floor:
                    lvl = max(lvl, c0) if side > 0 else min(lvl, c0)
                stop_px = lvl if stop_px is None else (max(stop_px, lvl) if side > 0 else min(stop_px, lvl))
    return len(c) - 1, c[-1], "TIME"


def bar_returns(c, c0, side, k, px):
    """Per-bar return of a unit position up to and including the exit bar k."""
    prev = np.r_[c0, c[:k]]
    out = side * (c[:k] / prev[:k] - 1)
    return np.r_[out, side * (px / prev[k] - 1)]


def distances(x, sig):
    """Exits multiples to return fractions for a trade with daily sigma sig."""
    f = lambda m: None if m is None else float(m) * sig  # noqa: E731
    return f(x.stop_sigma), f(x.take_sigma), f(x.trail_sigma)


def exit_cost(reason, maker, fallback):
    """Cost per unit of notional of closing the position."""
    return {"STOP": fallback + STOP_SLIP, "LOCK": fallback + STOP_SLIP, "TAKE": maker, "TIME": fallback}[reason]
