"""Independent cash equations on actual raw funding and sized trade rows.

This does not produce trades, replay returns or award strategy acceptance.
It checks the declared settlement-order model, not unknown intrabar reality.
"""
import math
from bisect import bisect_left, bisect_right

import pandas as pd


def reconcile(rows, events, profile, case):
    fee = case.get("fee",profile["fee_bps_per_side"])
    slip = case.get("slippage",profile["slippage_bps_per_side"])
    multiplier = case.get("funding_debit_multiplier",1.)
    by_symbol = {}
    for event in events:
        by_symbol.setdefault(event["symbol"],[]).append((pd.Timestamp(event["timestamp"]),event))
    by_symbol = {s:(tuple(row[0] for row in sorted(items,key=lambda row:row[0])),
        tuple(row[1] for row in sorted(items,key=lambda row:row[0]))) for s,items in by_symbol.items()}
    errors, settlements, total_funding = [], 0, 0.
    for row in rows:
        entry,exit = pd.Timestamp(row["entry_time"]),pd.Timestamp(row["exit_time"])
        quantity = row["quantity"]
        direction = 1 if row["side"] == "LONG" else -1
        amounts = []
        stamps,events_for_symbol = by_symbol.get(row["symbol"],((),()))
        # Funding on the entry instant precedes entry. Open exits follow
        # their settlement; non-gap modeled stops precede the NEXT open.
        nongap_stop = row["exit_reason"] == "PROTECTIVE_MARK_STOP" and not row["stop_gap"]
        left = bisect_right(stamps,entry)
        right = bisect_left(stamps,exit) if nongap_stop else bisect_right(stamps,exit)
        for event in events_for_symbol[left:right]:
            rate = event["funding_rate"]
            if direction*rate > 0:
                rate *= multiplier
            amounts.append(-direction*quantity*event["mark_price"]*rate)
        funding = math.fsum(amounts)
        cost = quantity*(row["entry_price"]+row["exit_price"])*(fee+slip)/10000
        gross = direction*quantity*(row["exit_price"]-row["entry_price"])
        calculated = dict(funding_pnl_usdt=funding, net_pnl_usdt=gross-cost+funding,
            net_return_bps=(gross-cost+funding)/(quantity*row["entry_price"])*10000)
        if any(not math.isfinite(row[k]) or not math.isclose(row[k],v,rel_tol=1e-10,abs_tol=1e-8) for k,v in calculated.items()):
            errors.append(dict(symbol=row["symbol"],entry_time=row["entry_time"],expected=calculated,
                actual={k:row[k] for k in calculated}))
        settlements += len(amounts)
        total_funding += funding
    return dict(status="PASS" if not errors else "FAIL", trades_checked=len(rows),
        matched_funding_settlements=settlements,recalculated_funding_usdt=total_funding,
        errors=errors, basis="declared_cash_settlement_order_not_intrabar_exchange_proof")
