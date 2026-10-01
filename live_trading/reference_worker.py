"""Exact-three, fixed-notional observation worker; no exchange order client.

Activation is checked before constructing the broker and rechecked in-loop.
Missing recovery input remains visibly blocked, never a fabricated live fill.
"""
import argparse
import asyncio
from collections import deque
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from live_trading.core.durable_storage import atomic_json_write
from live_trading.core.runtime_store import RuntimeStore
from live_trading.core.reference_market_store import ReferenceMarketStore
from live_trading.core.reference_notifications import NotificationOutbox,HealthAlerts
from live_trading.core.reference_runtime_health import evaluate
from live_trading.core.shadow_activation import check
from live_trading.core.reference_live_sources import SOURCE_COMPLETION_WINDOW_SECONDS
from live_trading.core.reference_diagnostics import append as append_diagnostic
from live_trading.core.reference_wake import (
    ReferenceWakeListener,
    WakePathError,
    WakeTelemetry,
    resolve_wake_socket_path,
)


def utcnow(): return datetime.now(timezone.utc)


def load_seed(path,expected_hash):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_hash:
        raise ValueError('feature seed hash mismatch')
    seed=json.loads(raw)
    proof=seed.get('bootstrap_evidence',{})
    if proof.get('allow_historical_live_entries') is not False or proof.get('source_context_policy')!='frozen_archive_end_v2':
        raise ValueError('verified retrospective seed contract required')
    return seed


def event_message(event):
    payload=json.loads(event['payload_json'])
    kind=event['event_type']
    if kind not in {'research_paper_entry','research_paper_exit'}: return None
    # Lifecycle events are persisted as a durable envelope:
    # {pending: ..., open: ..., event: <execution event>}.  Older/direct
    # callers (and archived rows) may still contain the execution payload at
    # the top level.  Read both shapes without mutating or rewriting the
    # canonical runtime event.  This is notification-only compatibility.
    if isinstance(payload,dict) and isinstance(payload.get('event'),dict):
        payload=payload['event']
    category='ENTRY' if kind.endswith('entry') else 'EXIT'
    # No arbitrary error/metadata/token text can enter a message.
    candidate=str(payload.get('candidate_id','UNKNOWN'))
    symbol=str(payload.get('symbol','UNKNOWN'))
    if candidate not in {'LONG_FROZEN_CORE_69K','SHORT_CAUSAL_RANKER_SIDEWAYS_H96','SHORT_CAUSAL_RANKER_TRANSITION_H96'}:
        return None
    if symbol.replace('/','').replace(':USDT','') not in {'BTCUSDT','ETHUSDT','SOLUSDT'}:
        raise ValueError('notification symbol mismatch')
    price=payload.get('entry_price' if category=='ENTRY' else 'exit_price')
    try:
        price_value=float(price)
    except (TypeError,ValueError,OverflowError):
        raise ValueError('notification price invalid') from None
    if not math.isfinite(price_value) or price_value<=0:
        raise ValueError('notification price invalid')
    text=f'TradeBOTU PAPER {category}\n{candidate}\n{symbol} {payload.get("side")} @ {price_value:.4f}\n100 USDT referans; gerçek emir değil.'
    if category=='EXIT':
        net=payload.get('pnl_usdt')
        if net is None:
            text+='\nNet: maliyet eksik'
        else:
            try:
                net_value=float(net)
            except (TypeError,ValueError,OverflowError):
                raise ValueError('notification pnl invalid') from None
            if not math.isfinite(net_value):
                raise ValueError('notification pnl invalid')
            text+=f'\nNet: {net_value:+.4f} USDT'
    return category,text


class ReferenceWorker:
    def __init__(self,*,directory,activation,manifest,seed,seed_hash,fee_snapshot=None,wake_socket=None,wake_path=None):
        if wake_socket is None:
            wake_socket=wake_path
        self.root=Path(directory)
        self.activation,self.manifest=Path(activation),Path(manifest)
        deployment=check(self.activation,self.manifest)
        # The deployment manifest is not sufficient to identify the release
        # that launched this process.  Bind the runtime to the enclosing
        # release manifest as well, so acceptance can reject a stale service
        # answering with a plausible deployment payload.
        release_root=self.manifest.parent.parent
        release_manifest_path=release_root/'release_manifest.json'
        if not release_manifest_path.is_file():
            raise ValueError('release manifest missing for deployment')
        try:
            release_manifest=json.loads(release_manifest_path.read_text(encoding='utf-8'))
        except (OSError,TypeError,ValueError,json.JSONDecodeError) as error:
            raise ValueError('release manifest unreadable for deployment') from error
        declared_manifest=release_manifest.get('deployment_manifest')
        declared_path=(release_root/str(declared_manifest)).resolve() if declared_manifest else None
        if (release_manifest.get('schema_version') != 'three_reference_release_v1' or
                release_manifest.get('release_id') != deployment.get('deployment_id') or
                declared_path != self.manifest.resolve() or
                release_manifest.get('live_execution_enabled') is not False):
            raise ValueError('release/deployment identity mismatch')
        self.release_manifest_sha256=hashlib.sha256(release_manifest_path.read_bytes()).hexdigest()
        self.seed=load_seed(seed,seed_hash)
        self.owner=RuntimeStore(self.root/'worker')
        self.owner.acquire_owner()
        try:
            from live_trading.core.config import BotConfig
            from live_trading.core.risk_engine import RiskEngine
            from live_trading.core.research_paper import ResearchPaperBroker
            from live_trading.strategies.three_reference import ThreeReferenceShadowStrategy
            from live_trading.core.reference_observation_cycle import ReferenceObservationCycle
            config=BotConfig()
            config.research_paper_enabled=True
            config.reference_bundle_paths=[str((self.manifest.parent/c['bundle_path']).resolve()) for c in deployment['candidates']]
            config.research_paper_risk_sizing_enabled=False
            self.broker=ResearchPaperBroker(self.root/'worker',RiskEngine(config,state_file=self.root/'worker'/'risk.json'),quote_observation=True,runtime_store=self.owner)
            self.market=ReferenceMarketStore(self.root/'market.sqlite3')
            self.strategy=ThreeReferenceShadowStrategy(config)
            self.strategy.preload(decision_at=utcnow().isoformat())
            self.cycle=ReferenceObservationCycle(self.market,self.broker,self.strategy,self.seed)
            for candidate,(_,bundle) in self.strategy.bundles.items():
                if self.seed['schema_hashes'].get(candidate)!=bundle['strategy_parameters']['feature_schema_hash']:
                    raise ValueError('seed/bundle feature identity mismatch')
            self.fee=json.loads(Path(fee_snapshot).read_text()) if fee_snapshot else None
            if self.fee:
                from live_trading.core.reference_observation_costs import taker_fee
                taker_fee(self.fee,'BTCUSDT',utcnow().isoformat())
            self.outbox=NotificationOutbox(self.root/'notifications.sqlite3')
            self.health_alerts=HealthAlerts(self.outbox)
            self.source_completion=[]
            self.last_evaluation_checkpoint=None
            self.last_evaluation=dict(status='NO_DECISION_EVIDENCE')
            self.latencies=deque(maxlen=256)
            self.deployment=deployment
            self.outbox.enqueue('test:'+deployment['deployment_id'],'TEST','TradeBOTU Telegram bağlantı testi. Paper gözlem; Binance gerçek emir izni kapalı.')
            self.notification_cursor=0
            self.was_blocked=None
            self.last_integrity_check=time.monotonic()
            self.last_retention=0.
            self.recovery_active=False
            self.diagnostic_path=self.root/'reference_worker_diagnostics.jsonl'
            self.last_diagnostic_signature=None
            self.last_source_failure=None
            self.last_resolved_failure=None
            self.last_recovery=None
            self._background_failure_last={}
            self.started_at=utcnow().isoformat()
            self.wake_telemetry=WakeTelemetry()
            self.wake_socket_error=None
            try:
                self.wake_socket_path=resolve_wake_socket_path(self.root,wake_socket)
            except WakePathError:
                # A malformed/unsafe hint path never removes the one-second
                # fallback or changes any source/lifecycle admission gate.
                self.wake_socket_path=None
                self.wake_socket_error='WAKE_SOCKET_PATH_UNSAFE'
                self.wake_telemetry.record_dropped()
            self.wake_path=self.wake_socket_path
            self.wake_listener=None
            self._wake_listener_task=None
            self._wake_event=None
            self._pending_wakes=deque(maxlen=128)
            # All broker/cycle mutations must be serialized with recovery.
            # Recovery performs bounded REST I/O and therefore yields to the
            # event loop; without one admission lock a normal tick could
            # fill/close the same lifecycle while recovery is still building
            # its proposal.
            self.lifecycle_lock=asyncio.Lock()
            # The runtime manifest is deployment.json inside the release. Its
            # grandparent is the shared ``releases`` directory, not the
            # release identity; use the signed deployment id explicitly.
            self.release_id=deployment.get('deployment_id') or self.manifest.parent.name
            self.deployment_manifest_sha256=hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        except BaseException:
            self.owner.release_owner()
            raise

    def ingest_notifications(self):
        # Ascending durable event scan: never only the most recent N events.
        # Cursor can restart from zero safely because outbox IDs deduplicate.
        with self.broker.runtime_store._connect() as db:
            rows=db.execute('SELECT * FROM runtime_events WHERE runtime_id=? AND monotonic_sequence>? ORDER BY monotonic_sequence LIMIT 100',
                (self.broker.runtime_store.runtime_id,self.notification_cursor)).fetchall()
        for row in rows:
            try:
                message=event_message(dict(row))
            except (TypeError,ValueError,OverflowError) as error:
                self._diagnostic('NOTIFICATION_SUPPRESSED_INVALID_EVENT',dict(
                    event_id=row['event_id'],event_type=row['event_type'],error_type=type(error).__name__))
                message=None
            if message: self.outbox.enqueue(row['event_id'],*message)
            self.notification_cursor=row['monotonic_sequence']

    def _diagnostic(self,event,payload):
        """Persist and print compact, secret-free runtime diagnostics."""
        safe=dict(payload or {})
        append_diagnostic(self.diagnostic_path,event,safe)
        try:
            print(json.dumps(dict(event=event,**safe),ensure_ascii=False,
                              sort_keys=True,separators=(',',':')),flush=True)
        except (TypeError,ValueError):
            print(json.dumps({'event':event},separators=(',',':')),flush=True)

    @staticmethod
    def _safe_exception_location(error):
        """Return traceback location without copying exception text/payloads."""
        # ``walk_tb`` yields (frame, lineno); keep only the deepest frame so
        # diagnostics stay compact and cannot expose remote response bodies.
        deepest=None
        try:
            for current, lineno in traceback.walk_tb(getattr(error,'__traceback__',None)):
                deepest=(current,lineno)
        except Exception:
            deepest=None
        if deepest is None:
            return None
        current,lineno=deepest
        return dict(file=Path(current.f_code.co_filename).name,
                    line=int(lineno),function=str(current.f_code.co_name))

    def _record_runtime_failure(self,scope,error):
        """Persist a bounded, secret-free failure while keeping the worker up."""
        error_type=type(error).__name__.upper()
        reason=f'{scope.upper()}_ERROR_{error_type}'
        stamp=utcnow().isoformat()
        location=self._safe_exception_location(error)
        payload=dict(status='BLOCKED',reason=reason,scope=scope,
                     checkpoint=self.cycle.features.state.get('checkpoint'),
                     error_type=error_type,location=location,updated_at=stamp)
        try:
            self.broker.runtime_store.set_health('BLOCKED',reason,payload)
            atomic_json_write(self.root/'reference_worker_status.json',dict(
                observation_status='BLOCKED',updated_at=stamp,
                checkpoint=self.cycle.features.state.get('checkpoint'),
                waiting_reason=[reason],live_execution_enabled=False,
                fatal_location=location))
        except Exception:
            print('WORKER_FAILURE_PERSISTENCE_UNAVAILABLE',flush=True)
        now=time.monotonic()
        key=(scope,reason,location.get('file') if location else None,
             location.get('line') if location else None)
        if now-self._background_failure_last.get(key,0)>=60:
            self._background_failure_last[key]=now
            self._diagnostic('WORKER_RUNTIME_FAILURE',payload)

    async def _background_runner(self,name,factory):
        """Supervise ancillary loops so one malformed record cannot restart the worker."""
        while True:
            try:
                await factory()
                # The production loops are intentionally long-lived.  A
                # normal return is treated like a failure and restarted with
                # a bounded delay rather than silently losing reconciliation.
                self._record_runtime_failure(name,RuntimeError('BACKGROUND_TASK_STOPPED'))
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._record_runtime_failure(name,error)
            await asyncio.sleep(5)

    def _on_wake_hint(self,hint):
        """Record a transport hint and wake the normal tick admission path.

        This callback intentionally performs no market read, feature advance,
        broker mutation, or exchange call.  The synchronous tick below keeps
        ownership of all lifecycle and safety decisions.
        """
        received_at=utcnow().isoformat()
        self._pending_wakes.append((hint,received_at))
        if self._wake_event is not None:
            self._wake_event.set()

    def start_wake_listener(self):
        """Bind the optional local listener; false means fallback-only mode."""
        if self.wake_socket_path is None:
            return None
        listener=ReferenceWakeListener(self.wake_socket_path,on_hint=self._on_wake_hint,
            telemetry=self.wake_telemetry)
        if not listener.start():
            if self.wake_socket_error is None:
                self.wake_socket_error='WAKE_LISTENER_BIND_FAILED'
            return None
        self.wake_listener=listener
        return listener

    async def _run_wake_listener(self,listener):
        try:
            await listener.run()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Listener failure is equivalent to a lost hint channel.  The
            # one-second fallback remains active and authoritative.
            self.wake_socket_error='WAKE_LISTENER_RUNTIME_ERROR'
            self.wake_telemetry.record_dropped()

    def _wake_transport_status(self):
        """Return transport state without making the hint path authoritative."""
        if self.wake_socket_path is None:
            status='DISABLED'
        elif self.wake_socket_error is not None:
            # A dead listener task must not masquerade as a healthy transport
            # merely because its socket object has not been closed yet.
            status='FALLBACK_ONLY'
        elif self.wake_listener is not None and self.wake_listener.socket is not None:
            status='LISTENING'
        else:
            status='FALLBACK_ONLY'
        return {
            'enabled': self.wake_socket_path is not None,
            'status': status,
            'error': self.wake_socket_error,
            'telemetry': self.wake_telemetry.snapshot(),
        }

    async def stop_wake_listener(self):
        listener=self.wake_listener
        self.wake_listener=None
        if listener is not None:
            await listener.stop()

    async def _wait_for_tick(self):
        """Wait for a hint or the unchanged one-second fallback deadline."""
        if self._wake_event is None:
            await asyncio.sleep(1)
            return False
        try:
            await asyncio.wait_for(self._wake_event.wait(),timeout=1)
        except asyncio.TimeoutError:
            return False
        # Clear before entering synchronous tick().  A hint arriving during
        # tick remains set for the next iteration; no wake is consumed by a
        # listener-side broker/cycle call.
        self._wake_event.clear()
        return True

    def _mark_wakes_processed(self):
        if not self._pending_wakes:
            return
        processed_at=utcnow().isoformat()
        while self._pending_wakes:
            hint,received_at=self._pending_wakes.popleft()
            self.wake_telemetry.record_processed(hint,at=processed_at,received_at=received_at)

    def tick(self):
        import pandas as pd
        import numpy as np
        clock=utcnow()
        self.owner.heartbeat_owner()
        # Full bundle hashes include model files; verify periodically rather
        # than re-reading all six models on every one-second quote poll.
        if time.monotonic()-self.last_integrity_check>=30:
            check(self.activation,self.manifest)
            self.last_integrity_check=time.monotonic()
        # The exact OI boundary is required only when the next hourly
        # evaluation is due.  Polling a future 5m boundary between closes is
        # informational and must not block the current observation cycle.
        close=pd.Timestamp(self.cycle.features.state['checkpoint'])+pd.Timedelta(hours=1)
        # Live OI is captured by the collector's current-snapshot lane and
        # joined as-of the closed bar. The delayed historical OI boundary is
        # not a live readiness gate.
        required_oi_boundary=(close.isoformat()
            if pd.Timestamp(clock)>=close
            and pd.Timestamp(clock)<=close+pd.Timedelta(seconds=SOURCE_COMPLETION_WINDOW_SECONDS)
            else None)
        health=evaluate(self.market,self.root,now=clock,
                        required_oi_boundary=required_oi_boundary)
        clock_payload=(health.get('source_health') or {}).get('clock',{}).get('payload',{})
        try:
            clock_offset_seconds=float(clock_payload.get('offset_ms',0.0))/1000.0
            if not math.isfinite(clock_offset_seconds):
                clock_offset_seconds=0.0
        except (TypeError,ValueError):
            clock_offset_seconds=0.0
        # A normal paper lifecycle is an observation, not a recovery fault.
        # Reconciliation is reserved for an explicit persisted conflict or a
        # recovery/pause state.  Keep counts separate so the dashboard can
        # show open/pending work without raising a false alarm.
        lifecycles=self.broker.state.get('lifecycles',{})
        open_count=sum(bool(item.get('open')) for item in lifecycles.values() if isinstance(item,dict))
        pending_count=sum(bool(item.get('pending')) for item in lifecycles.values() if isinstance(item,dict))
        persisted_status=self.broker.state.get('reconciliation_status')
        open_status=self.broker.state.get('open_status')
        state_reconciliation=bool(persisted_status=='RECONCILIATION_REQUIRED' or
                                  open_status in {'INVALID_STATE','STATE_CONFLICT'})
        pause_reconciliation=bool(open_status=='OPEN_AT_PAUSE')
        recovery_state=self.market.status('recovery')
        unresolved=bool(recovery_state and recovery_state['payload'].get('status') in {'RECOVERY_ACTIVE','BLOCKED'})
        reconciliation_pending=bool(state_reconciliation or pause_reconciliation or unresolved)
        health['open_lifecycle_count']=open_count
        health['pending_lifecycle_count']=pending_count
        health['state_reconciliation_required']=state_reconciliation
        health['pause_reconciliation_required']=pause_reconciliation
        health['recovery_reconciliation_required']=unresolved
        health['positions_reconciliation_pending']=reconciliation_pending
        health['existing_positions_must_be_reconciled']=reconciliation_pending
        health['reconciliation_reason']=(persisted_status or open_status or
                                         ('RECOVERY_RECONCILIATION_PENDING' if unresolved else None))
        # A persisted state conflict is an admission blocker, not merely a
        # dashboard annotation.  Existing exits and mark valuation may still
        # be processed below, but no new quote fill may be admitted until the
        # state is reconciled.
        if reconciliation_pending:
            health['allow_new_entries']=False
            health['blockers'].append('RECONCILIATION_REQUIRED')
        from live_trading.core.reference_resources import measure
        resources=measure()
        if resources['available_memory_mib'] is not None and resources['available_memory_mib']<100:
            health['allow_new_entries']=False
            health['blockers'].append('HOST_AVAILABLE_MEMORY_BELOW_100_MIB')
        status='WAITING_NEXT_CLOSE'
        reasons=list(health['blockers'])
        if pd.Timestamp(clock)>=close:
            if pd.Timestamp(clock)>close+pd.Timedelta(seconds=SOURCE_COMPLETION_WINDOW_SECONDS):
                status='WAITING_RECOVERY'
                reasons.append('MISSING_CLOSED_HOURS_REQUIRE_RECOVERY')
            elif health['allow_new_entries'] and not self.recovery_active and not unresolved:
                point=time.monotonic()
                try:
                    self.cycle.advance(now=clock.isoformat())
                    self.source_completion=[]
                    if self.last_source_failure is not None:
                        self.last_resolved_failure=self.last_source_failure
                        self.last_source_failure=None
                    self.latencies.append(time.monotonic()-point)
                    status='OBSERVING'
                except RuntimeError as error:
                    if self.cycle.failed: raise
                    diagnostics=getattr(error,'diagnostics',None)
                    if diagnostics is None:
                        # A source wait and a feature/state continuation
                        # failure are both RuntimeError subclasses. Keep the
                        # distinction durable; otherwise a feature bug is
                        # mislabeled as missing market data and only becomes
                        # visible after the recovery deadline.
                        message=str(error).split(':',1)[0].strip().upper()
                        diagnostics=[dict(code=message or 'CYCLE_ADVANCE_RUNTIME_ERROR',
                                          stage='cycle_advance',
                                          checked_at=clock.isoformat())]
                    self.source_completion=diagnostics
                    self.last_source_failure=dict(
                        at=clock.isoformat(),
                        error_type=type(error).__name__,
                        stage='cycle_advance',
                        diagnostics=self.source_completion,
                        checkpoint=self.cycle.features.state['checkpoint'])
                    self._diagnostic('SOURCE_COMPLETION_PENDING',self.last_source_failure)
                    status='WAITING_DATA'
                    reasons.append('SOURCE_COMPLETION_PENDING')
            else: status='WAITING_DATA'
        if self.recovery_active or unresolved:
            status='WAITING_RECOVERY'
            reasons.append('RECOVERY_RECONCILIATION_PENDING')
        funding={}
        for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
            rows=self.market.read('funding',symbol,since='1970-01-01T00:00:00+00:00')
            values=[]
            for row in rows:
                try:
                    if pd.Timestamp(row['first_received_at'])>pd.Timestamp(clock):
                        continue
                    rate=float(row['payload']['funding_rate']); mark=float(row['payload']['mark_price'])
                    if not np.isfinite(rate) or not np.isfinite(mark) or mark<=0:
                        continue
                    values.append(dict(event_time=row['event_time'],rate=rate,mark_price=mark))
                except (KeyError,TypeError,ValueError):
                    continue
            funding[symbol]=values
        quotes={s:(self.market.status('quote:'+s) or {}).get('payload') for s in ('BTCUSDT','ETHUSDT','SOLUSDT')}
        quotes={s:q for s,q in quotes.items() if q}
        # Marks are valuation-only evidence.  Keep them separate from
        # executable bid/ask quotes so a mark tick can refresh dashboard PnL
        # without ever being interpreted as a fill.
        marks={s:(self.market.status('mark:'+s) or {}).get('payload') for s in ('BTCUSDT','ETHUSDT','SOLUSDT')}
        marks={s:m for s,m in marks.items() if m}
        for lifecycle in self.broker.state.get('lifecycles',{}).values():
            subject=lifecycle.get('open') or lifecycle.get('pending')
            if not subject: continue
            symbol=self.broker._symbol_key(subject['symbol'])
            quote=quotes.get(symbol)
            buy=(subject['side']=='LONG')==bool(lifecycle.get('pending'))
            levels=quote.get('asks' if buy else 'bids',[]) if quote else []
            need=(float(subject['observed_entry_fill']['quantity']) if lifecycle.get('open') else
                  100/float(levels[0][0]) if levels else float('inf'))
            if not levels or float(levels[0][1])<need:
                request=self.market.status('depth_request:'+symbol)
                request_age=(pd.Timestamp(clock)-pd.Timestamp(request['updated_at'])).total_seconds() if request else None
                # The collector consumes a request for up to five seconds.
                # Do not rewrite it every worker tick: that created a REST
                # depth request storm whenever top-of-book quantity stayed
                # insufficient.
                if request is None or request_age is None or request_age>5:
                    self.market.health('depth_request:'+symbol,clock.isoformat(),dict(
                        status='REQUESTED',reason='TOP_QUANTITY_INSUFFICIENT',requested_at=clock.isoformat()))
                depth=self.market.status('depth:'+symbol)
                if depth and 0<=(pd.Timestamp(clock)-pd.Timestamp(depth['updated_at'])).total_seconds()<=2:
                    quotes[symbol]=depth['payload']
        # Coverage must come from a separate bounded REST reconciliation proof.
        # Without it the broker reports COST_INCOMPLETE, never zero funding.
        coverage={s:r['payload'] for s in ('BTCUSDT','ETHUSDT','SOLUSDT')
                  if (r:=self.market.status('funding_coverage:'+s))}
        # Recovery blocks new admissions, but it must not freeze valuation or
        # already-scheduled exits when fresh quote/mark evidence is available.
        self.broker.process_observed_quotes(quotes,now=clock.isoformat(),fee_snapshot=self.fee,
            funding=funding,funding_coverage=coverage,
            allow_entries=health['allow_new_entries'] and status not in {'WAITING_DATA','WAITING_RECOVERY'},
            marks=marks,clock_offset_seconds=clock_offset_seconds)
        if any(t.get('cost_status')=='COST_INCOMPLETE' for t in self.broker.state['trades']):
            self.broker.reconcile_observed_costs(now=clock.isoformat(),funding=funding,funding_coverage=coverage)
        self.ingest_notifications()
        blocked=bool(reasons)
        self.health_alerts.update(reasons,clock=clock.timestamp())
        self.was_blocked=blocked
        deployment_id=self.deployment['deployment_id']
        if not blocked and status in {'OBSERVING','WAITING_NEXT_CLOSE'}:
            self.outbox.enqueue('startup:'+deployment_id,'STARTUP','TradeBOTU: üç strateji ham shadow gözleminde. İşlem başına 100 USDT referans; gerçek emir ve risk-sized hat kapalı.')
        daily_id='daily:'+deployment_id+':'+clock.date().isoformat()
        if clock.hour>=18 and not self.outbox.contains(daily_id):
            trades=self.broker.state['trades']
            open_count=sum(bool(v.get('open')) for v in self.broker.state.get('lifecycles',{}).values())
            self.outbox.enqueue(daily_id,'DAILY',f'TradeBOTU günlük shadow özeti\nDurum: {status}\nAçık: {open_count}, toplam kapanmış: {len(trades)}\nCheckpoint: {self.cycle.features.state["checkpoint"]}\nEkonomik onay yok; gerçek emir yok.')
        if time.monotonic()-self.last_retention>3600:
            from live_trading.core.reference_retention import prune_market
            floors=[pd.Timestamp(self.cycle.features.state['checkpoint'])-pd.Timedelta(hours=512)]
            for lifecycle in self.broker.state.get('lifecycles',{}).values():
                for item in (lifecycle.get('pending'),lifecycle.get('open')):
                    if item: floors.append(pd.Timestamp(item['signal_time']))
            for trade in self.broker.state['trades']:
                if trade.get('cost_status')=='COST_INCOMPLETE': floors.append(pd.Timestamp(trade['entry_time']))
            prune_market(self.market,recovery_floor=min(floors).isoformat(),now=clock)
            self.last_retention=time.monotonic()
        checkpoint=self.cycle.features.state['checkpoint']
        if checkpoint!=self.last_evaluation_checkpoint:
            with self.broker.runtime_store._connect() as db:
                rows=db.execute("SELECT payload_json FROM runtime_events WHERE event_type='reference_setup_decision' ORDER BY monotonic_sequence DESC LIMIT 9").fetchall()
            target=pd.Timestamp(checkpoint)-pd.Timedelta(hours=1)
            decisions=[]
            for raw, in rows:
                try:
                    value=json.loads(raw)
                    if pd.Timestamp(value.get('signal_time'))==target:
                        decisions.append(value)
                except (TypeError,ValueError,KeyError,json.JSONDecodeError):
                    continue
            recovered=sum(d.get('recovery_mode')=='RECOVERED_HYPOTHETICAL' for d in decisions)
            self.last_evaluation=dict(status='RECOVERED_ONLY' if recovered else 'REALTIME' if len(decisions)==9 else 'NO_COMPLETE_DECISION_EVIDENCE',
                decisions=len(decisions),recovered_decisions=recovered,
                signal_time=decisions[0].get('signal_time') if decisions else None)
            self.last_evaluation_checkpoint=checkpoint
        recovery_status=('RECOVERY_ACTIVE' if (self.recovery_active or unresolved) else
                         self.last_recovery.get('status') if self.last_recovery else None)
        result=dict(observation_status=status,updated_at=clock.isoformat(),checkpoint=checkpoint,
            source_completion=self.source_completion,last_evaluation=self.last_evaluation,
            last_source_failure=self.last_source_failure,last_resolved_failure=getattr(self,'last_resolved_failure',None),last_recovery=self.last_recovery,
            recovery_status=recovery_status,
            open_lifecycle_count=open_count,pending_lifecycle_count=pending_count,
            recovery_reconciliation_required=unresolved,
            state_reconciliation_required=state_reconciliation,
            pause_reconciliation_required=pause_reconciliation,
            reconciliation_status='RECONCILIATION_REQUIRED' if reconciliation_pending else 'CLEAR',
            bootstrap_boundary=self.seed['checkpoint'],waiting_reason=reasons,source_health=health,
            candidate_versions={c:b['candidate_version'] for c,(_,b) in self.strategy.bundles.items()},
            bundle_hashes={c:b['bundle_hash'] for c,(_,b) in self.strategy.bundles.items()},
            release_id=self.release_id,deployment_id=deployment_id,
            manifest_sha256=self.deployment_manifest_sha256,
            release_manifest_sha256=self.release_manifest_sha256,last_restart_at=self.started_at,
            inference_p95_seconds=float(np.quantile(self.latencies,.95)) if self.latencies else None,
            disk_free_gib=health['disk_free_gib'],live_execution_enabled=False,
            wake_transport=self._wake_transport_status(),**resources)
        self.broker.runtime_store.set_health(status,','.join(reasons),result)
        atomic_json_write(self.root/'reference_worker_status.json',result)
        signature=json.dumps(dict(status=status,checkpoint=checkpoint,
            blockers=sorted(set(reasons)),source_completion=self.source_completion,
            last_source_failure=self.last_source_failure,last_recovery=self.last_recovery),
            sort_keys=True,default=str,separators=(',',':'))
        if signature!=self.last_diagnostic_signature:
            self.last_diagnostic_signature=signature
            self._diagnostic('WORKER_STATE',dict(status=status,checkpoint=checkpoint,
                blockers=sorted(set(reasons)),source_completion=self.source_completion,
                last_source_failure=self.last_source_failure,last_recovery=self.last_recovery))
        return result

    async def funding_reconciliation(self):
        from live_trading.core.reference_collector import PublicREST
        from live_trading.core.reference_funding_reconcile import reconcile
        rest=PublicREST()
        while True:
            subjects=list(self.broker.state.get('trades',[]))
            subjects += [item['open'] for item in self.broker.state.get('lifecycles',{}).values() if item.get('open')]
            for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
                starts=[p['entry_time'] for p in subjects if self.broker._symbol_key(p['symbol'])==symbol and p.get('cost_status')!='COMPLETE']
                if starts:
                    try:
                        await reconcile(rest,self.market,symbol,start=min(starts),now=utcnow().isoformat())
                    except (RuntimeError,ValueError):
                        self.market.health('funding_reconcile_error:'+symbol,utcnow().isoformat(),dict(status='COST_INCOMPLETE'))
            await asyncio.sleep(60)

    async def owner_heartbeat_loop(self):
        """Keep the owner lease alive while a recovery lock holds REST I/O."""
        while True:
            await asyncio.sleep(10)
            await asyncio.to_thread(self.owner.heartbeat_owner)

    async def recovery(self):
        import pandas as pd
        from live_trading.core.reference_collector import PublicREST
        from live_trading.core.reference_recovery_sources import recover_hour
        rest=PublicREST()
        from live_trading.core.reference_recovered_fill import estimate
        async def fill_existing_through(boundary):
            proposed=[]
            for key,lifecycle in self.broker.state.get('lifecycles',{}).items():
                for action,subject in (('EXIT',lifecycle.get('open')),('ENTRY',lifecycle.get('pending'))):
                    if not subject or (action=='EXIT' and not subject.get('deferred_exit_reason')): continue
                    planned=subject.get('planned_exit_time' if action=='EXIT' else 'entry_due_at')
                    if not planned or pd.Timestamp(planned)>boundary: continue
                    fill=await estimate(rest,subject,action=action,recovered_at=utcnow().isoformat())
                    if fill['status']!='FILLED':
                        raise RuntimeError('HISTORICAL_FILL_UNRESOLVED')
                    proposed.append((pd.Timestamp(fill['fill_time']),0 if action=='EXIT' else 1,key,action,fill))
            for when,_,key,action,fill in sorted(proposed):
                self.broker.process_observed_quotes({},now=when.isoformat(),fee_snapshot=self.fee,
                    recovered_fills={(key,action):fill})
        while True:
            opened=pd.Timestamp(self.cycle.features.state['checkpoint'])
            incomplete=(self.market.status('recovery') or {}).get('payload',{}).get('status') in {'RECOVERY_ACTIVE','BLOCKED'}
            needs_hour=pd.Timestamp.now(tz='UTC')>opened+pd.Timedelta(hours=1,seconds=SOURCE_COMPLETION_WINDOW_SECONDS)
            if needs_hour or incomplete:
                self.recovery_active=True
                self.market.health('recovery',utcnow().isoformat(),dict(status='RECOVERY_ACTIVE',checkpoint=opened.isoformat()))
                try:
                    # Hold the same lock as the one-second tick for the whole
                    # recovery episode.  This intentionally serializes the
                    # bounded REST awaits with broker/cycle commits so a
                    # recovery proposal cannot be applied to a newer state.
                    async with self.lifecycle_lock:
                        rows=await recover_hour(rest,self.market,bar_open=opened) if needs_hour else None
                        if pd.Timestamp(self.cycle.features.state['checkpoint'])!=opened:
                            raise RuntimeError('RECOVERY_CHECKPOINT_CHANGED')
                        await fill_existing_through(opened)
                        if rows is not None:
                            self.cycle.recover_existing_hour(rows,recovered_at=utcnow().isoformat())
                            await fill_existing_through(opened+pd.Timedelta(hours=1))
                        self.market.health('recovery',utcnow().isoformat(),dict(status='HOUR_RECOVERED',checkpoint=self.cycle.features.state['checkpoint']))
                        # A recovered hour is now durably committed.  Do not keep
                        # the prior completion-window diagnostic in the dashboard
                        # or Telegram health state; it would make a healthy
                        # collector look permanently blocked.
                        self.source_completion=[]
                        if self.last_source_failure is not None:
                            self.last_resolved_failure=self.last_source_failure
                            self.last_source_failure=None
                        self.last_recovery=dict(status='HOUR_RECOVERED',
                            checkpoint=self.cycle.features.state['checkpoint'],
                            recovered_at=utcnow().isoformat())
                        self._diagnostic('RECOVERY_COMPLETE',self.last_recovery)
                        await asyncio.sleep(.1)
                    continue
                except (RuntimeError,ValueError):
                    if self.cycle.failed: raise
                    self.market.health('recovery',utcnow().isoformat(),dict(status='BLOCKED',checkpoint=opened.isoformat()))
                    self.last_recovery=dict(status='BLOCKED',checkpoint=opened.isoformat(),
                        failed_at=utcnow().isoformat())
                    self._diagnostic('RECOVERY_BLOCKED',self.last_recovery)
                finally:
                    self.recovery_active=False
            await asyncio.sleep(30)

    async def run(self):
        tasks=[]
        wake_listener=None
        try:
            self._wake_event=asyncio.Event()
            wake_listener=self.start_wake_listener()
            if wake_listener is not None:
                self._wake_listener_task=asyncio.create_task(self._run_wake_listener(wake_listener))
                tasks.append(self._wake_listener_task)
            tasks.append(asyncio.create_task(self._background_runner(
                'funding_reconciliation',self.funding_reconciliation)))
            tasks.append(asyncio.create_task(self._background_runner(
                'recovery',self.recovery)))
            tasks.append(asyncio.create_task(self._background_runner(
                'owner_heartbeat',self.owner_heartbeat_loop)))
            first_tick=True
            while True:
                for task in tasks:
                    if task.done(): task.result()
                if not first_tick:
                    await self._wait_for_tick()
                first_tick=False
                try:
                    async with self.lifecycle_lock:
                        self.tick()
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    # A single malformed source row must not turn into a
                    # systemd crash/restart loop.  Keep the heartbeat fresh,
                    # block new admissions, and leave a precise safe trace.
                    self._record_runtime_failure('tick',error)
                    await asyncio.sleep(5)
                self._mark_wakes_processed()
        except Exception as error:
            # Do not echo raw exception text: it may contain remote payloads.
            reason='WORKER_FATAL_'+type(error).__name__.upper()
            location=self._safe_exception_location(error)
            stamp=utcnow().isoformat()
            try:
                self.broker.runtime_store.set_health('BLOCKED',reason,dict(checkpoint=self.cycle.features.state['checkpoint'],fatal_location=location))
                atomic_json_write(self.root/'reference_worker_status.json',dict(observation_status='BLOCKED',updated_at=stamp,
                    checkpoint=self.cycle.features.state['checkpoint'],waiting_reason=reason,live_execution_enabled=False,
                    fatal_location=location))
                self.outbox.enqueue('fatal:'+stamp,'CRITICAL','TradeBOTU shadow durdu: '+reason+'. Mevcut işlem state’i korunuyor; gerçek emir yok.')
                self._diagnostic('WORKER_FATAL',dict(status='BLOCKED',reason=reason,
                    checkpoint=self.cycle.features.state['checkpoint'],fatal_location=location))
            except Exception:
                print('WORKER_FATAL_PERSISTENCE_UNAVAILABLE',flush=True)
            print(reason,flush=True)
            raise RuntimeError(reason) from None
        finally:
            await self.stop_wake_listener()
            for task in tasks: task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            self.owner.release_owner()


def main():
    parser=argparse.ArgumentParser()
    for key in ('state-dir','activation','manifest','seed','seed-hash'): parser.add_argument('--'+key,required=True)
    parser.add_argument('--fee-snapshot')
    parser.add_argument('--wake-socket','--wake-path',dest='wake_socket')
    args=parser.parse_args()
    worker=ReferenceWorker(directory=args.state_dir,activation=args.activation,manifest=args.manifest,
        seed=args.seed,seed_hash=args.seed_hash,fee_snapshot=args.fee_snapshot,wake_socket=args.wake_socket)
    asyncio.run(worker.run())


if __name__=='__main__': main()
