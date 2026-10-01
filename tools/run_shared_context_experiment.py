"""Two predeclared trials; frozen core versus one upstream common context veto.

Conditional historical diagnostic, not an authoritative availability/alpha PASS.
No tuning, model fitting, bundle generation or CSV output.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_registered_acceptance import now, write, ref
from tools.rerun_five_registered import CONFIG, normalized
from analysis.strategy_factory.research_governance import register, registration, digest, CHECKS, validate_report

CID = 'LONG_FROZEN_CORE_69K'
PARENT = ROOT/'analysis/reports/five_registered/five_audit_20260906_v1'
PARAMS = dict(policy='own_and_basket_negative_6h', lookback=6, context_lag_hours=1,
              threshold=0., aggregation='equal_weight_mean_BTC_ETH_SOL',
              trials=['baseline','common_context'], tuning=False,
              replay='upstream mask then frozen extension then frozen global loss pause',
              publication_assumption='last closed candle usable after one additional hour; NOT PROVEN',
              selection='retain baseline; overlay diagnostic only')


def prepare(experiment):
    old=json.loads((PARENT/'batch.json').read_text())['registrations'][CID]
    plan=deepcopy(json.loads((ROOT/old).read_text())['plan'])
    plan.update(experiment_id=experiment, change_scope=['entry','validation'],
                question='Does a common 6h counterflow veto improve the frozen core without per-coin or per-regime tuning?',
                hypothesis='Negative own and equal-weight market returns indicate a temporary loss of support for long continuation.',
                falsification='Nonpositive evaluation or recent120 incremental net rejects this fixed overlay; missing availability prevents acceptance regardless of profit.',
                baseline=ref(PARENT/'long_frozen_core_69k/trades.json'))
    plan['inputs']=[ref(ROOT/r['path'],role=r['role']) for r in plan['inputs'] if r['role']!='code']
    codes=sorted(set((ROOT/'analysis').rglob('*.py')) | set((ROOT/'tools').glob('*.py')) | set((ROOT/'data').glob('*.py')))
    plan['inputs'] += [ref(p,role='code') for p in codes]
    plan['selection'].update(max_trials=2,parameter_hash=digest(PARAMS),objective='No optimization; fixed economic zero-crossing hypothesis; retain baseline')
    plan['context_experiment']=PARAMS
    plan['limitations']=['Historically selected core; previously inspected holdout',
                        'Source publication times unavailable; conditional diagnostic only',
                        'Legacy two-stage scheduling preserved, not certified streaming execution',
                        'No funding or wallet risk modeling']
    reg=register(plan,ROOT)
    out=ROOT/'analysis/reports/shared_context'/experiment
    out.mkdir(parents=True,exist_ok=False)
    write(out/'registration_pointer.json',ref(reg))
    print(str(out),flush=True)


def context_masks(prices):
    """Only returns available under the declared one-hour publication assumption.

    A gap anywhere in the six-return-bar interval invalidates that observation.
    No peer forward fill or available_at claim is inferred from archive mtime.
    """
    import pandas as pd
    import numpy as np
    returns={}
    for s,frame in prices.items():
        idx=frame.index
        if not isinstance(idx,pd.DatetimeIndex) or idx.tz is None or idx.has_duplicates or not idx.is_monotonic_increasing:
            raise ValueError('Invalid price timestamp index')
        close=frame.close.astype(float)
        valid=close.gt(0)&np.isfinite(close)
        contiguous=idx.to_series().diff().eq(pd.Timedelta(hours=1))
        good=(valid.rolling(7,min_periods=7).sum()==7)&(contiguous.rolling(6,min_periods=6).sum()==6)
        returns[s]=(close/close.shift(6)-1).where(good).shift(1).where(contiguous)
    if set(returns)!={'BTC','ETH','SOL'}:
        raise ValueError('Exact three-coin universe required')
    r=pd.concat(returns,axis=1)
    complete=r.notna().all(axis=1)
    basket=r.mean(axis=1).where(complete)
    return {s:pd.DataFrame(dict(own_return6=r[s],basket_return6=basket,known=complete,
                               allow=complete & ~(r[s].lt(0)&basket.lt(0)))) for s in returns}


def contribution(base, changed):
    b={r['trade_id']:r['net_return_bps'] for r in base}
    c={r['trade_id']:r['net_return_bps'] for r in changed}
    removed=b.keys()-c.keys(); added=c.keys()-b.keys(); common=b.keys()&c.keys()
    return dict(removed_count=len(removed),added_count=len(added),common_count=len(common),
                removed_loser_benefit=-sum(min(b[k],0) for k in removed),
                removed_winner_cost=-sum(max(b[k],0) for k in removed),
                added_net=sum(c[k] for k in added),common_trade_delta=sum(c[k]-b[k] for k in common),
                net_delta=sum(c.values())-sum(b.values()))


def run(experiment):
    import numpy as np
    import pandas as pd
    from analysis.strategy_factory.ledger_reconciliation import summarize
    from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (
        _load_frames,_choice_masks,_arrays,_apply,_resolve_archived_source,SOURCE_REPORT,COMBO_DEFAULT)
    from analysis.strategy_factory.long_50k_combo_extension_probe import _policy
    from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix
    from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX,WindowSpec,apply_window
    out=ROOT/'analysis/reports/shared_context'/experiment
    regpath=ROOT/json.loads((out/'registration_pointer.json').read_text())['path']
    reg=registration(ROOT,regpath); p=reg['plan']
    if p['selection']['parameter_hash']!=digest(PARAMS): raise ValueError('Parameter drift')
    started=now(); write(out/'attempt_started.json',dict(started_at=started))
    try:
        start,split,end=map(pd.Timestamp,(p['scope']['start'],p['split']['train_end'],p['scope']['end']))
        # Source schema is audited, not magically upgraded to publication evidence.
        source_audit=[]
        for r in p['inputs']:
            if r['role'] in ('data','context') and r['path'].endswith('.parquet'):
                f=pd.read_parquet(ROOT/r['path'])
                source_audit.append(dict(path=r['path'],sha256=r['sha256'],rows=len(f),columns=list(f.columns),
                                         publication_proven=False,reason='No verified observation-to-publication lineage adapter'))
        write(out/'source_audit.json',dict(status='NON_COMPARABLE',sources=source_audit,
              decision='No availability PASS; continue only predeclared conditional diagnostic'))
        print('SOURCE AUDIT DONE; loading frozen features',flush=True)
        frames=_load_frames(('BTC','ETH','SOL'),ROOT/'data/historical',ROOT/'data/microstructure',ROOT/'data/futures_context',allow_derived_oi=True)
        prices={}
        for s in frames:
            raw=pd.read_parquet(ROOT/f'data/historical/{s}USDT_1h.parquet')
            raw.index=pd.to_datetime(raw.timestamp,utc=True)
            prices[s]=raw[['close']]
        contexts=context_masks(prices)
        # Read-only prefix check on this new feature, not the entire legacy signal.
        prefixes=context_masks({s:f.loc[f.index<=split] for s,f in prices.items()})
        for s in contexts:
            pd.testing.assert_frame_equal(contexts[s].loc[contexts[s].index<=split],prefixes[s])
        write(out/'prefix.json',dict(status='PASS_LOCAL_FEATURE_ONLY',cutoff=split.isoformat(),whole_signal_causality='NOT_VALIDATED'))
        src=json.loads(_resolve_archived_source(SOURCE_REPORT).read_text(encoding='utf-8'))
        combo=json.loads(_resolve_archived_source(COMBO_DEFAULT).read_text(encoding='utf-8'))
        masks=_choice_masks(frames,src)
        arrays=_arrays(frames)
        for gate in combo['results'][0].get('gates',[]): _apply(masks,arrays,gate)
        original={s:np.array(masks[s],dtype=bool).copy() for s in masks}
        gate_diag={}
        for s,f in frames.items():
            ctx=contexts[s].reindex(f.index)
            scope=(f.index>=start)&(f.index<end)
            active=original[s]&scope
            gate_diag[s]=dict(setups=int(active.sum()),unknown=int((active&~ctx.known.fillna(False).to_numpy()).sum()),
                             veto=int((active&ctx.known.fillna(False).to_numpy()&~ctx.allow.fillna(False).to_numpy()).sum()))
        write(out/'setup_context_audit.json',gate_diag)
        spec=WindowSpec('global_loss2_window48h_pause48h','global',2,48,48)
        results={}; ledgers={}; report_trials=[]
        for trial in PARAMS['trials']:
            print('START '+trial,flush=True)
            folder=out/trial; folder.mkdir(exist_ok=False)
            trial_masks={s:m.copy() for s,m in original.items()}
            if trial=='common_context':
                for s,f in frames.items():
                    trial_masks[s] &= contexts[s].allow.reindex(f.index).fillna(False).to_numpy(dtype=bool)
            raw,stress_raw=_policy(frames,trial_masks,_extension_mix(EXTENSION_MIX))
            accepted,diag=apply_window(raw,spec)
            stressed,stress_diag=apply_window(stress_raw,spec)
            allrows=normalized(accepted,CID,CONFIG[CID],frames)
            allstress=normalized(stressed,CID,CONFIG[CID],frames)
            def window(rows,a,b):
                return [r for r in rows if a<=pd.Timestamp(r['signal_available_at'])<b and pd.Timestamp(r['outcome_available_at'])<=b]
            full=window(allrows,start,end); evaluation=window(allrows,split,end)
            train=window(allrows,start,split)
            metrics=dict(train_diagnostic=summarize(train),evaluation=summarize(evaluation),
                         holdout=summarize(evaluation),recent_120d=summarize(window(allrows,end-pd.Timedelta(days=120),end)))
            # Purged boundary rows aren't slipped into training metrics.
            ledger=train+evaluation
            write(folder/'trades.json',dict(trades=ledger))
            write(folder/'full_diagnostic.json',dict(trades=full,warning='Full historical selection-exposed sample, not OOS'))
            write(folder/'stress.json',dict(trades=allstress,scheduler=stress_diag,extra_roundtrip_bps=30))
            m=metrics['evaluation']
            result=dict(metrics=metrics,full_diagnostic=summarize(full),
                        pf=m['gross_winner_bps']/abs(m['gross_loser_bps']) if m['gross_loser_bps'] else None,
                        stress_eval=summarize(window(allstress,split,end)),scheduler=diag,
                        symbols={s:summarize([r for r in evaluation if r['symbol']==s]) for s in frames},
                        regimes={g:summarize([r for r in evaluation if r['regime']==g]) for g in p['scope']['regimes']})
            write(folder/'trial.json',result)
            results[trial]=result; ledgers[trial]=dict(full=full,evaluation=evaluation)
            report_trials.append(dict(trial_id=trial,status='RESEARCH_MORE',artifact=ref(folder/'trial.json')))
            print('DONE '+trial+' eval '+str(m['net_bps']),flush=True)
        # New signals/removed events are exposed separately from fixed-fill attribution.
        comparison={w:contribution(ledgers['baseline'][w],ledgers['common_context'][w]) for w in ('full','evaluation')}
        old=json.loads((ROOT/p['baseline']['path']).read_text())['trades']
        comparison['baseline_parity']=dict(old_count=len(old),new_count=len(ledgers['baseline']['evaluation']),
            exact_ledger_equal=old==ledgers['baseline']['evaluation'])
        eval_delta=comparison['evaluation']['net_delta']
        recent_delta=results['common_context']['metrics']['recent_120d']['net_bps']-results['baseline']['metrics']['recent_120d']['net_bps']
        decision='REJECT_FIXED_HYPOTHESIS' if eval_delta<=0 or recent_delta<=0 else 'RESEARCH_MORE'
        comparison.update(decision=decision,recent120_delta=recent_delta,source_availability='NON_COMPARABLE',
                          caveat='Upstream replay retains legacy pre-scheduling and pause order; not certified fully streaming lifecycle')
        write(out/'comparison.json',comparison)
        write(out/'environment.json',dict(python=sys.version,parameters=PARAMS,live='BLOCKED'))
        lines=['# Ortak baglam: 69k LONG karsilastirmasi','',
            f'Karar: **{decision}**. Source availability NON_COMPARABLE; tarihsel kosullu tani, shadow onayi degil.',
            f'730 gun kapsam: {start} - {end}. Evaluation: {split} - {end}. Holdout onceden goruldu.',
            'BTC/ETH/SOL; SIDEWAYS_LOWVOL, TRANSITION ve korunmus legacy SIDEWAYS_SHOCK. Training headline disinda.',
            '1x sabit notional bps; bilesik wallet getirisi degil. Base 10 fee + 10 slip bps roundtrip; funding yok.',
            '','| Varyant | Full tani net | Eval islem | Eval net | PF | Realized DD | Recent120 | +30bps stress eval |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,r in results.items():
            m=r['metrics']['evaluation']
            lines.append(f"| {name} | {r['full_diagnostic']['net_bps']:.2f} | {m['trade_count']} | {m['net_bps']:.2f} | {r['pf']} | {m['max_dd_bps']:.2f} | {r['metrics']['recent_120d']['net_bps']:.2f} | {r['stress_eval']['net_bps']:.2f} |")
        lines+=['', '## Katki ayrimi', '', '```json',json.dumps(comparison,indent=2),'```','',
                '## Coin / rejim evaluation kirilimi','']
        for name,r in results.items():
            for group in ('symbols','regimes'):
                lines.append(f"{name} {group}: "+'; '.join(f"{k}: n={v['trade_count']}, net={v['net_bps']:.2f}, winner={v['gross_winner_bps']:.2f}, loser={v['gross_loser_bps']:.2f}" for k,v in r[group].items()))
        lines+=['','## Kanit siniri','',
            'Yeni context prefix testi lokal olarak gecti; butun legacy sinyalin causality testi degildir. Model refit yok: temporal dilimlere WF PASS yazilmadi. MC, independent signal, funding, portfolio risk ve gercek publication kaniti eksik.',
            'Eski sinyal, gecikme, H48/H96 ve pause parametreleri degismedi; filtre scheduling oncesi uygulandi. Baseline korunur, aday/catalog/bundle guncellenmez.',
            '[Kaynak denetimi](source_audit.json), [setup veto sayilari](setup_context_audit.json), [karsilastirma](comparison.json), [baseline ledger](baseline/trades.json), [overlay ledger](common_context/trades.json).']
        (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
        checks={k:dict(status='NOT_VALIDATED',reason='Not established by this fixed conditional context diagnostic') for k in CHECKS}
        checks['data_coverage']=dict(status='NON_COMPARABLE',reason='Historical publication times not proven; event timestamp is insufficient')
        write(out/'arithmetic.json',dict(check_id='ledger_arithmetic',method=CHECKS['ledger_arithmetic'],status='PASS',candidate_id=CID,candidate_version=p['candidate_version'],registration_hash=reg['registration_hash']))
        checks['ledger_arithmetic']=dict(status='PASS',evidence=ref(out/'arithmetic.json'))
        report=dict(schema_version='research_report_v1',experiment_id=experiment,candidate_id=CID,candidate_version=p['candidate_version'],registration=ref(regpath),started_at=started,finished_at=now(),training_pnl_included_in_headline=False,
                    ledger_dimensions=dict(scenario_id='base',engine='canonical'),selected_trial_id='baseline',trials=report_trials,
                    artifacts=dict(ledger=ref(out/'baseline/trades.json'),baseline_comparison=ref(out/'comparison.json'),environment=ref(out/'environment.json'),human_report=ref(out/'report.md')),
                    metrics=results['baseline']['metrics'],checks=checks,conclusion=decision+'; baseline retained; availability unproven; no shadow or live approval')
        write(out/'research_report.json',report)
        audit=validate_report(report,ROOT); write(out/'gate_audit.json',audit)
        # Reconcile the overlay too, without falsely claiming it was selected.
        overlay_report=deepcopy(report)
        overlay_report['selected_trial_id']='common_context'; overlay_report['artifacts']['ledger']=ref(out/'common_context/trades.json')
        overlay_report['metrics']=results['common_context']['metrics']
        write(out/'overlay_reconciliation.json',validate_report(overlay_report,ROOT))
        print(json.dumps(comparison,indent=2),flush=True)
    except Exception:
        write(out/'error.json',dict(status='ERROR',traceback=traceback.format_exc(),no_promotion=True))
        raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['register','run']); ap.add_argument('experiment')
    a=ap.parse_args(); (prepare if a.action=='register' else run)(a.experiment)
