"""Exact raw observation wiring; not a new signal, stop or risk mechanism."""
from copy import deepcopy
from .entry_schedule import VERSION as ENTRY_VERSION
from .reference_exit import VERSION as EXIT_VERSION
from .reference_pause import VERSION as PAUSE_VERSION

LONG='LONG_FROZEN_CORE_69K'
SHORTS={'SHORT_CAUSAL_RANKER_SIDEWAYS_H96','SHORT_CAUSAL_RANKER_TRANSITION_H96'}


def validate_raw_bundle(bundle, *, recipe=None):
    candidate=bundle['candidate_id']
    if candidate not in {LONG,*SHORTS}: raise ValueError('unsupported raw reference identity')
    params=bundle['strategy_parameters'];policy=params.get('exit_policy',{});profile=bundle['execution_profile']
    long=candidate==LONG
    if (params.get('observation_mode')!='RAW_FIXED_NOTIONAL' or params.get('reference_notional_usdt')!=100
        or params.get('entry_schedule_version')!=ENTRY_VERSION
        or bundle.get('side')!=('LONG' if long else 'SHORT')
        or profile.get('entry_latency_bars')!=(4 if long else 0)
        or profile.get('horizon_bars')!=(48 if long else 96)
        or profile.get('timeframe')!='1h' or profile.get('leverage')!=1):
        raise ValueError('raw reference clock/side/notional contract mismatch')
    if (policy.get('stop_policy')!='none' or policy.get('target_policy')!='none'
        or policy.get('protective_stop_enabled') is not False
        or set(policy.get('inactive_legacy_fields',[]))!={'stop_atr_mult','target_rr'}
        or policy.get('target_rr')!=0
        or any(policy.get(k) for k in ('catastrophic_stop_pct','break_even_rr','trailing_atr_mult','trailing_activation_rr','stop_price','target_price'))
        or params.get('risk_policy',{}).get('risk_sizing') is not False):
        raise ValueError('raw reference contains active stop/target/risk overlay')
    reference=policy.get('reference_exit',{})
    if reference.get('version')!=EXIT_VERSION or reference.get('extension'):
        raise ValueError('raw reference checkpoint exit contract missing')
    if long:
        extensions=reference.get('extensions')
        if not isinstance(extensions,dict) or set(extensions)!={'BTC','SOL'} or params.get('reference_pause')!=PAUSE_VERSION:
            raise ValueError('LONG extension/pause contract missing')
        if recipe is not None:
            expected={s:recipe['extensions'][s] for s in ('BTC','SOL')}
            if recipe['extensions'].get('ETH') is not None or extensions!=expected:
                raise ValueError('LONG frozen recipe extension mismatch')
    elif reference.get('extensions') or params.get('reference_pause') is not None:
        raise ValueError('SHORT cannot acquire LONG extension/pause')


def effective_exit_policy(params):
    """Generic schema placeholders remain signed, but are never active stops."""
    policy=deepcopy(params['exit_policy'])
    for field in ('stop_atr_mult','target_rr'):
        policy[field]=None
    return policy
