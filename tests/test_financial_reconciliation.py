import copy

import pandas as pd

from research.validation.financial_reconciliation import reconcile
from tests.test_economic_backtrader import inputs,profile,execute


def test_independent_cash_recalculation_matches_actual_funding_and_rejects_forgery():
    frames,marks = inputs()
    event = dict(symbol="SOL",timestamp=frames["SOL"].index[2],funding_rate=.001,mark_price=100.)
    result = execute(frames,marks,[event])
    checked = reconcile(result["trades"],[event],profile(),{})
    assert checked["status"] == "PASS"
    assert checked["matched_funding_settlements"] == 1
    forged = copy.deepcopy(result["trades"])
    forged[0]["net_pnl_usdt"] += .01
    assert reconcile(forged,[event],profile(),{})["status"] == "FAIL"


def test_funding_credit_never_becomes_stressed_debit():
    frames,marks = inputs()
    t = frames["SOL"].index
    base = [dict(symbol="SOL",timestamp=t[2],funding_rate=.001,mark_price=100.),
        dict(symbol="SOL",timestamp=t[3],funding_rate=-.001,mark_price=100.)]
    stressed = copy.deepcopy(base)
    stressed[0]["funding_rate"] *= 2
    engine = execute(frames,marks,stressed)
    assert reconcile(engine["trades"],base,profile(),dict(funding_debit_multiplier=2.))["status"] == "PASS"


def test_non_gap_stop_excludes_next_open_funding_but_keeps_fractional_event():
    frames,marks = inputs()
    t = frames["SOL"].index
    frames["SOL"].loc[t[1],"low"] = 94.
    marks["SOL"].loc[t[1],"low"] = 97.
    events = [dict(symbol="SOL",timestamp=t[1]+pd.Timedelta(milliseconds=2),funding_rate=.001,mark_price=99.),
        dict(symbol="SOL",timestamp=t[2],funding_rate=.001,mark_price=100.)]
    engine = execute(frames,marks,events)
    value = reconcile(engine["trades"],events,profile(),{})
    assert value["status"] == "PASS"
    assert value["matched_funding_settlements"] == 1
