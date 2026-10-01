"""Cash accounting for observed quote fills, separate from wallet/risk sizing."""
import math
import hashlib
import json
from .reference_quotes import stamp


def taker_fee(snapshot,symbol,at):
    """An expired/missing account snapshot falls back visibly to 5 bps/side."""
    if snapshot:
        body={k:v for k,v in snapshot.items() if k!="snapshot_sha256"}
        digest=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        if snapshot.get("schema_version")!="three_reference_exchange_snapshot_v1" or digest!=snapshot.get("snapshot_sha256"):
            raise ValueError("fee snapshot integrity/schema mismatch")
        measured=stamp(snapshot["queried_at"])
        age=(stamp(at)-measured).total_seconds()
        key=symbol.replace("/","").replace(":USDT","").removesuffix("USDT")
        fee=(snapshot.get("fees") or {}).get(key,{})
        value=fee.get("taker_bps") if fee.get("source")=="ACCOUNT_API" else None
        if 0<=age<=86400 and value is not None:
            value=float(value)
            if not math.isfinite(value) or value<0:
                raise ValueError("invalid account commission")
            return value,"ACCOUNT_SNAPSHOT"
    return 5.,"FALLBACK_CONSERVATIVE"


def observed_costs(*,symbol,side,entry,exit,fee_snapshot=None,entry_fee_snapshot=None,funding=(),funding_coverage=None):
    if side not in {"LONG","SHORT"}:
        raise ValueError("invalid side")
    for fill in (entry,exit):
        if fill.get("status")!="FILLED" or fill.get("fill_type") not in {"OBSERVED_QUOTE_PAPER","RECOVERED_ESTIMATED_FILL"}:
            raise ValueError("observed quote fills required")
    quantity=float(entry["quantity"])
    if not math.isclose(quantity,float(exit["quantity"]),rel_tol=1e-10,abs_tol=1e-12):
        raise ValueError("exit quantity does not reconcile")
    start,end=stamp(entry["fill_time"]),stamp(exit["fill_time"])
    if end<start: raise ValueError("exit before entry")
    a,b=float(entry["vwap"]),float(exit["vwap"])
    if any(not math.isfinite(v) or v<=0 for v in (quantity,a,b)):
        raise ValueError("invalid fill values")
    entry_fee,entry_fee_status=taker_fee(entry_fee_snapshot or fee_snapshot,symbol,start)
    exit_fee,exit_fee_status=taker_fee(fee_snapshot,symbol,end)
    fees=quantity*(a*entry_fee+b*exit_fee)/10000.
    sign=1 if side=="LONG" else -1
    gross=quantity*(b-a)*sign
    funding_pnl=0.
    observed=set()
    for settlement in funding:
        event=stamp(settlement["event_time"])
        # At identical timestamps settlement precedes exits, then entries.
        if not start<event<=end: continue
        if event in observed: raise ValueError("duplicate funding settlement")
        observed.add(event)
        rate,mark=float(settlement["rate"]),float(settlement["mark_price"])
        if not math.isfinite(rate) or not math.isfinite(mark) or mark<=0:
            raise ValueError("invalid funding settlement")
        funding_pnl-=sign*quantity*mark*rate
    complete=bool(funding_coverage and funding_coverage.get("verified") is True
        and stamp(funding_coverage["start"])<=start and stamp(funding_coverage["end"])>=end)
    known=gross-fees+funding_pnl
    return dict(gross_pnl_usdt=gross,taker_fee_usdt=fees,maker_fee_usdt=0.,
        entry_fee_bps=entry_fee,exit_fee_bps=exit_fee,entry_fee_status=entry_fee_status,
        exit_fee_status=exit_fee_status,funding_pnl_usdt=funding_pnl,
        funding_settlement_count=len(observed),cost_status="COMPLETE" if complete else "COST_INCOMPLETE",
        net_pnl_usdt=known if complete else None,known_components_pnl_usdt=known,
        net_return_bps=known/(quantity*a)*10000 if complete else None,
        fill_quality="ESTIMATED" if any(f.get('fill_type')=='RECOVERED_ESTIMATED_FILL' for f in (entry,exit)) else "OBSERVED_QUOTE_PAPER",
        spread_additional_charge_usdt=0.,spread_included_in_fill=all(f.get('fill_type')=='OBSERVED_QUOTE_PAPER' for f in (entry,exit)),
        additional_slippage_usdt=0.,market_impact_proven=False,wallet_return=None)
