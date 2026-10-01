"""Shared closed-outcome loss window. Never guesses candle label semantics.

This is a loss-window policy component, not an execution or portfolio engine.
Caller supplies already executable events with explicit information times.
"""
import heapq
import math
from collections import deque
from datetime import datetime, timedelta


def stamp(value):
    t=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    if t.tzinfo is None: raise ValueError('Explicit timezone required')
    return t


def closed_loss_window(rows, *, loss_count=2, window_hours=48, pause_hours=48, extra_cost_bps=0.):
    if type(loss_count) is not int or loss_count<1: raise ValueError('Positive integer loss count')
    if any(not math.isfinite(v) or v<=0 for v in (window_hours,pause_hours)):
        raise ValueError('Positive finite window/pause')
    if not math.isfinite(extra_cost_bps) or extra_cost_bps<0: raise ValueError('Nonnegative cost')
    prepared=[]; ids=set()
    for row in rows:
        # Missing explicit fields are failures, never inferred from exit_time.
        s,e,o=(stamp(row[k]) for k in ('signal_available_at','entry_time','outcome_available_at'))
        key=(str(row['symbol']),s)
        if key in ids: raise ValueError('Duplicate signal identity')
        ids.add(key)
        if not s<=e<o: raise ValueError('Impossible information chronology')
        value=float(row['net_return_bps'])-extra_cost_bps
        if not math.isfinite(value): raise ValueError('Non-finite outcome')
        prepared.append((s,str(row['symbol']),o,value,row))
    prepared.sort(key=lambda r:(r[0],r[1]))
    pending=[]; losses=deque(); until=None; accepted=[]; rejected=[]; pauses=[]
    def release(now):
        nonlocal until
        while pending and pending[0][0]<=now:
            t,_,value=heapq.heappop(pending)
            if value>=0: continue
            while losses and losses[0][0]<t-timedelta(hours=window_hours): losses.popleft()
            losses.append((t,value))
            if len(losses)>=loss_count:
                end=t+timedelta(hours=pause_hours)
                until=max(until,end) if until else end
                pauses.append(dict(outcome_available_at=t.isoformat(),pause_until=until.isoformat()))
    for n,(s,symbol,o,value,row) in enumerate(prepared):
        release(s)  # simultaneous outcomes precede new decisions
        if until is not None and s<until:
            rejected.append(dict(symbol=symbol,signal_available_at=s.isoformat(),reason='CLOSED_LOSS_PAUSE'))
        else:
            accepted.append(row)
            heapq.heappush(pending,(o,n,value))
    if pending: release(max(r[0] for r in pending))
    return accepted,dict(input_count=len(prepared),accepted_count=len(accepted),rejected=rejected,
                         pauses=pauses,policy='global_closed_loss_window',
                         extra_cost_bps=extra_cost_bps,scope='preselected executable event stream only')
