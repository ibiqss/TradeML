"""Fail-closed entry health; never pretends missing market data closed a trade."""
from datetime import datetime,timezone,timedelta
import math
import shutil

LIVE_OI_MAX_EVENT_AGE_SECONDS = 15 * 60
LIVE_OI_MAX_RECEIPT_AGE_SECONDS = 90


def _parse_timestamp(value):
    """Parse an evidence timestamp without accepting naive local time."""
    if not isinstance(value,str):
        raise ValueError('timestamp must be text')
    stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
    if stamp.tzinfo is None:
        raise ValueError('UTC timestamp required')
    return stamp


def _oi_boundary_diagnostics(store, boundary, clock):
    """Return receipt-bounded OI status for an evaluation boundary.

    OI is published independently per symbol.  A healthy REST request is not
    proof that the exact boundary row exists, so an evaluation may proceed
    only after all three symbols report the same requested boundary.
    """
    expected=_parse_timestamp(boundary)
    result={}
    blockers=[]
    for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
        # USDⓈ-M does not expose a documented public OI market stream.  The
        # collector therefore records the current OI snapshot through the
        # REST endpoint every few seconds.  Prefer a receipt-bounded snapshot
        # observed at or before the requested close; this is causal and does
        # not require Binance's delayed historical 5m row to be published
        # exactly on the boundary.  Keep the historical poll as a fallback
        # for older stores/tests which have no live snapshot lane.
        live_rows=[]
        reader=getattr(store,'read',None)
        if callable(reader):
            try:
                live_rows=reader('oi_live',symbol,
                                 since=(expected-timedelta(hours=1)).isoformat())
            except (OSError,RuntimeError,ValueError,TypeError,KeyError):
                live_rows=[]
        live_candidates=[]
        for row in live_rows or []:
            try:
                observed=_parse_timestamp(row['event_time'])
                available=_parse_timestamp(row['first_received_at'])
                if observed<=expected and available<=clock:
                    live_candidates.append((observed,available,row))
            except (TypeError,ValueError,KeyError):
                continue
        stale_live=None
        if live_candidates:
            observed,available,row=max(live_candidates,key=lambda item:item[0])
            event_age=(expected-observed).total_seconds()
            receipt_age=(clock-available).total_seconds()
            live_ok=(0 <= event_age <= LIVE_OI_MAX_EVENT_AGE_SECONDS and
                     0 <= receipt_age <= LIVE_OI_MAX_RECEIPT_AGE_SECONDS)
            result[symbol]=dict(status='OK' if live_ok else 'STALE',source='oi_live_asof',
                                age_seconds=receipt_age,event_age_seconds=event_age,
                                observed_event_time=observed.isoformat(),available_at=available.isoformat(),
                                expected_boundary=expected.isoformat(),boundary_present=live_ok,
                                boundary_mode='CAUSAL_ASOF')
            if live_ok:
                continue
            # A stale current snapshot is diagnostic evidence, not proof
            # that a receipt-bounded historical boundary is unusable.  Fall
            # through to the exact oi_poll response before blocking the hour.
            stale_live=result[symbol]
        item=store.status('oi_poll:'+symbol)
        if not item:
            if stale_live is not None:
                # Preserve the stale causal live observation when the
                # delayed historical poll has not arrived.  Replacing it
                # with MISSING hides the reason the boundary is blocked.
                result[symbol]=stale_live
                blockers.append('OI_BOUNDARY_STALE:'+symbol)
            else:
                result[symbol]={'status':'MISSING'}
                blockers.append('OI_BOUNDARY_MISSING:'+symbol)
            continue
        try:
            stamp=_parse_timestamp(item['updated_at'])
            payload=item['payload']
            if not isinstance(payload,dict): raise ValueError('payload')
            poll_boundary=_parse_timestamp(payload.get('expected_boundary'))
            latest=_parse_timestamp(payload.get('latest_event_time'))
            poll_status=payload.get('status')
            boundary_present=bool(payload.get('boundary_present'))
            available=payload.get('available_event_times')
            if isinstance(available,list):
                available_boundaries={_parse_timestamp(value) for value in available}
                boundary_present=expected in available_boundaries
            else:
                available_boundaries=set()
            age=(clock-stamp).total_seconds()
            result[symbol]=dict(status=poll_status,age_seconds=age,
                                expected_boundary=poll_boundary.isoformat(),
                                latest_event_time=latest.isoformat(),
                                boundary_present=boundary_present,
                                available_event_times=sorted(value.isoformat() for value in available_boundaries))
            # A poll made after publication can have a later request-floor
            # (e.g. 09:05) while still containing the requested 09:00 row.
            # New collectors attest this explicitly via available_event_times;
            # legacy evidence retains the strict single-boundary check.
            boundary_attested = boundary_present and (
                bool(available_boundaries) or poll_boundary==expected)
            if (poll_status!='OK' or age<0 or age>90 or
                    not boundary_attested or latest<expected):
                blockers.append('OI_BOUNDARY_STALE:'+symbol if stale_live else 'OI_BOUNDARY_MISSING:'+symbol)
            elif stale_live:
                # Keep both observations visible without letting the stale
                # live lane veto a valid historical as-of proof.
                result[symbol]['stale_live_snapshot']=stale_live
        except (TypeError,ValueError,KeyError):
            result[symbol]={'status':'INVALID'}
            blockers.append('OI_BOUNDARY_INVALID:'+symbol)
    return result,blockers


def evaluate(store,directory,*,now=None,disk_free=None,required_oi_boundary=None):
    clock=now or datetime.now(timezone.utc)
    if clock.tzinfo is None: raise ValueError('health UTC clock required')
    blockers=[]
    diagnostics={}
    for key,limit in [('collector',10),('rest',90),('clock',90),('socket:market',10),('socket:public',10)]:
        label=key.upper().replace(':','_')
        item=store.status(key)
        if not item:
            blockers.append(label+'_MISSING')
            continue
        try:
            stamp=datetime.fromisoformat(item['updated_at'].replace('Z','+00:00'))
            if stamp.tzinfo is None or not isinstance(item['payload'],dict): raise ValueError('invalid health record')
            age=(clock-stamp).total_seconds()
        except (ValueError,TypeError,AttributeError,KeyError):
            blockers.append(label+'_INVALID')
            diagnostics[key]=dict(status='INVALID_HEALTH_RECORD')
            continue
        diagnostics[key]=dict(age_seconds=age,payload=item['payload'])
        if age<0 or (limit is not None and age>limit): blockers.append(label+'_STALE')
        expected={'collector':'COLLECTING','rest':'OK','socket:market':'CONNECTED','socket:public':'CONNECTED'}.get(key)
        if expected and item['payload'].get('status')!=expected: blockers.append(label+'_NOT_READY')
        if key.startswith('socket:') and item['payload'].get('status')=='CONNECTED':
            heartbeat=item['payload'].get('last_message_at')
            try:
                heartbeat_stamp=_parse_timestamp(heartbeat)
                heartbeat_age=(clock-heartbeat_stamp).total_seconds()
                diagnostics[key]['heartbeat_age_seconds']=heartbeat_age
                if heartbeat_age<0 or heartbeat_age>10:
                    blockers.append(label+'_STALE')
            except (TypeError,ValueError):
                diagnostics[key]['heartbeat_age_seconds']=None
                blockers.append(label+'_HEARTBEAT_MISSING')
        if key=='clock':
            try: offset=float(item['payload'].get('offset_ms'))
            except (ValueError,TypeError): offset=float('inf')
            if not math.isfinite(offset) or abs(offset)>2000: blockers.append('CLOCK_SKEW')
    for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
        gap=store.status('gap:'+symbol)
        if not gap:
            # A missing gap record is not proof that the stream is clean. Keep
            # this visible for operators while retaining compatibility with
            # the collector's bootstrap phase (the first aggregate event has
            # not necessarily arrived yet).
            diagnostics['gap:'+symbol]=dict(status='NO_EVIDENCE')
        elif not isinstance(gap.get('payload'),dict) or gap['payload'].get('status')!='REPAIRED':
            diagnostics['gap:'+symbol]=dict(status='BLOCKED',payload=gap.get('payload'))
            blockers.append('FLOW_GAP:'+symbol)
        else:
            diagnostics['gap:'+symbol]=dict(status='REPAIRED',payload=gap.get('payload'))
    if required_oi_boundary is not None:
        oi,oi_blockers=_oi_boundary_diagnostics(store,required_oi_boundary,clock)
        diagnostics['oi_boundary']=dict(required_boundary=required_oi_boundary,by_symbol=oi)
        blockers.extend(oi_blockers)
    free=shutil.disk_usage(directory).free if disk_free is None else disk_free
    if not math.isfinite(free) or free<2*1024**3: blockers.append('DISK_CRITICAL')
    return dict(allow_new_entries=not blockers,blockers=sorted(set(blockers)),source_health=diagnostics,
                disk_free_gib=free/1024**3,disk_warning=free<5*1024**3,
                # This is deliberately a neutral default.  The worker fills
                # the real value from durable lifecycle state below; a health
                # evaluator cannot infer exchange positions from market data.
                existing_positions_must_be_reconciled=False,
                positions_reconciliation_pending=False)
