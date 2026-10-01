"""Closed-hour wiring for the existing frozen adapters and paper broker.

No order client, research engine or activation authority lives here. Caller
must own the runtime lease and have verified deployment activation. Recovery
of older hours is a separate path; this one never opens retrospective signals.
"""
import hashlib
import json
from .reference_feature_state import ReferenceFeatureState
from .reference_live_sources import synchronous_hour
from .signal_engine import SignalEngine
import pandas as pd


def _canonical_symbol(value):
    symbol=str(value).strip().upper().replace('/', '').replace(':USDT', '')
    return symbol if symbol.endswith('USDT') else symbol+'USDT'


def _canonical_signal_time(value):
    stamp=pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError('semantic decision timestamp requires timezone')
    return stamp.tz_convert('UTC').isoformat()


def strategy_identity_for_bundle(bundle, fallback=None):
    """Return only stable, content identity fields from a frozen strategy bundle."""
    source=bundle if isinstance(bundle,dict) else {}
    fallback=fallback if isinstance(fallback,dict) else {}
    identity={}
    for name in ('candidate_id','candidate_version','component','bundle_id','bundle_hash'):
        value=source.get(name)
        if value is None:
            value=fallback.get(name)
        if value is not None:
            identity[name]=str(value)
    if not all(identity.get(name) for name in ('candidate_id','candidate_version','component')):
        raise ValueError('semantic decision strategy identity incomplete')
    return identity


def semantic_decision_id(strategy_identity, symbol, signal_candle_time):
    identity=strategy_identity_for_bundle(strategy_identity)
    semantic={
        'schema_version':'reference_semantic_decision_v1',
        'strategy_identity':identity,
        'symbol':_canonical_symbol(symbol),
        'signal_candle_time':_canonical_signal_time(signal_candle_time),
    }
    raw=json.dumps(semantic,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def paper_intent_id_for_decision(decision_id):
    value=str(decision_id or '')
    if len(value)!=64 or any(char not in '0123456789abcdef' for char in value):
        raise ValueError('semantic decision id required for paper intent')
    return 'paper-intent-v1:'+hashlib.sha256(('paper-intent-v1:'+value).encode('ascii')).hexdigest()


class ReferenceObservationCycle:
    def __init__(self,market,broker,strategy,seed):
        if not broker.quote_observation:
            raise ValueError('observed quote broker required')
        expected={'LONG_FROZEN_CORE_69K','SHORT_CAUSAL_RANKER_SIDEWAYS_H96',
                  'SHORT_CAUSAL_RANKER_TRANSITION_H96'}
        if set(strategy.bundles)!=expected:
            raise ValueError('exact three frozen adapters required')
        bundles=list(broker.bundles_by_component.values())
        if len(bundles)!=3 or {b['candidate_id'] for b in bundles}!=expected:
            raise ValueError('exact three broker bundles required')
        for bundle in bundles:
            other=strategy.bundles[bundle['candidate_id']][1]
            if any(bundle.get(k)!=other.get(k) for k in ('candidate_version','bundle_id','component')):
                raise ValueError('broker/adapter bundle identity mismatch')
        self.market,self.broker,self.strategy=market,broker,strategy
        self.features=ReferenceFeatureState(broker.state.get('reference_feature_state') or seed).warm_cache()
        self.failed=False

    def advance(self,*,now):
        if self.failed:
            raise RuntimeError('RECONCILIATION_REQUIRED: previous cycle failed')
        opened=pd.Timestamp(self.features.state['checkpoint'])
        # Coverage delays may be retried inside the completion window. No
        # feature or lifecycle changes happen until all three sources exist.
        rows=synchronous_hour(self.market,bar_open=opened,now=now)
        return self._commit(rows,opened,now)

    def _commit(self,rows,opened,now,*,recovered_at=None):
        staged=self.features.fork()
        closed=opened+pd.Timedelta(hours=1)
        frames=staged.append(rows,decision_at=closed,ready_at=now)
        items=[]
        try:
            for symbol in ('BTC','ETH','SOL'):
                decisions=self.strategy.analyze_candidates_for_symbol(frames[symbol],symbol)
                bundles_by_component={str(bundle.get('component')):(candidate,bundle)
                    for candidate,(_,bundle) in self.strategy.bundles.items()}
                for component,decision in decisions.items():
                    metadata=dict(decision.metadata or {})
                    candidate,bundle=bundles_by_component[str(component)]
                    identity=strategy_identity_for_bundle(bundle,metadata)
                    if (metadata.get('candidate_id') not in (None,identity['candidate_id'])
                            or metadata.get('candidate_version') not in (None,identity['candidate_version'])):
                        raise ValueError('adapter decision strategy identity mismatch')
                    metadata.update(candidate_id=identity['candidate_id'],
                        candidate_version=identity['candidate_version'],component=identity['component'],
                        strategy_identity=identity,
                        decision_id=semantic_decision_id(identity,symbol,opened))
                    if bundle.get('run_id') is not None:
                        metadata['run_id']=bundle['run_id']
                    if decision.signal in {'LONG','SHORT'} and recovered_at is None:
                        metadata['paper_intent_id']=paper_intent_id_for_decision(metadata['decision_id'])
                    else:
                        metadata.pop('paper_intent_id',None)
                    decision.metadata=metadata
                if recovered_at is not None:
                    for decision in decisions.values():
                        decision.metadata=dict(decision.metadata or {},recovery_mode='RECOVERED_HYPOTHETICAL',
                            hypothetical_signal=decision.signal,recovered_at=str(recovered_at))
                        decision.signal=None
                        decision.reason='RECOVERED_HYPOTHETICAL_NO_NEW_ENTRY'
                items.append(dict(symbol=symbol+'/USDT',candle_time=opened,analysis_df=frames[symbol],
                    shadow_decision=[SignalEngine._serialize_decision(decisions[key]) for key in sorted(decisions)]))
            events=self.broker.process_batch(items,feature_checkpoint=staged.state)
        except BaseException:
            # A JSON export may fail AFTER SQLite committed. Never retry with
            # stale in-memory state; restart reads the durable checkpoint.
            self.failed=True
            raise
        self.features=staged
        return events

    def recover_existing_hour(self,rows,*,recovered_at):
        if self.failed: raise RuntimeError('RECONCILIATION_REQUIRED')
        if any('recovery_mode' not in f or not f.recovery_mode.eq('RETROSPECTIVE_RECOVERY_NOT_LIVE_RECEIPT').all() for f in rows.values()):
            raise ValueError('explicit retrospective source evidence required')
        opened=pd.Timestamp(self.features.state['checkpoint'])
        return self._commit(rows,opened,opened+pd.Timedelta(hours=1),recovered_at=recovered_at)

    def recover_flat_hour(self,rows,*,recovered_at):
        """Restore feature continuity without opening missed historical setups.

        Non-flat recovery needs historical fill reconciliation first. Refuse
        to advance over a pending/open lifecycle rather than losing its exit.
        """
        if self.failed: raise RuntimeError('RECONCILIATION_REQUIRED')
        if any(item.get('pending') or item.get('open') for item in self.broker.state.get('lifecycles',{}).values()):
            raise RuntimeError('OPEN_LIFECYCLE_RECOVERY_REQUIRED')
        opened=pd.Timestamp(self.features.state['checkpoint'])
        closed=opened+pd.Timedelta(hours=1)
        staged=self.features.fork()
        frames=staged.append(rows,decision_at=closed)
        import hashlib,json
        events=[]
        previous=self.broker.state.get('reference_feature_state')
        self.broker._processing_transaction=True
        try:
            with self.broker.runtime_store.transaction():
                for symbol in ('BTC','ETH','SOL'):
                    decisions=self.strategy.analyze_candidates_for_symbol(frames[symbol],symbol)
                    for component,decision in sorted(decisions.items()):
                        payload=dict(symbol=symbol,component=component,decision=SignalEngine._serialize_decision(decision),
                            signal_time=opened.isoformat(),mode='RECOVERED_HYPOTHETICAL',live_entry_created=False,
                            feature_hash=hashlib.sha256(frames[symbol].to_json(orient='split',date_format='iso').encode()).hexdigest())
                        key=hashlib.sha256(json.dumps([self.broker.runtime_store.runtime_id,component,symbol,opened.isoformat(),'recovery']).encode()).hexdigest()
                        self.broker.runtime_store.append_event('reference_recovered_decision',payload,event_id=key,
                            symbol=symbol,sleeve=component,event_time=closed.isoformat())
                        events.append(payload)
                self.broker.state['reference_feature_state']=staged.state
                self.broker._save()
        except BaseException:
            self.broker.state['reference_feature_state']=previous
            self.failed=True
            raise
        finally:
            self.broker._processing_transaction=False
        from .durable_storage import atomic_json_write
        try:
            atomic_json_write(self.broker.path,self.broker.state)
        except BaseException:
            self.failed=True
            raise
        self.features=staged
        return events
