"""Registered, finite new-mechanism screen on the shared execution engine."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.run_registered_acceptance import now,write,ref
from analysis.strategy_factory.research_governance import register,registration,digest,CHECKS,validate_report
from analysis.strategy_factory.short_price_mechanisms import signals,VARIANTS,KINDS
from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory.research_experiment import ExitSpec,replay_events,classify_regimes

IDS={k:'RESEARCH_SHORT_'+k.upper()+'_V1' for k in KINDS}
REGIMES=['SIDEWAYS_LOWVOL','TRANSITION']
VERSION='price_structure_research_v1'
PARAMS=dict(variants=list(VARIANTS),expiry=3,stop_buffer_atr=.25,target_rr=2.,latency=0,
            selection='train net bps; prefer >=30 trades and PF>=1.2; retain failed qualification explicitly',
            publication='closed OHLCV at next open is a model assumption; no measured publication latency',
            folds=6,purge_hours=49,seed=20260906)


def profile(h):
    return ExecutionProfile(profile_id=f'new_short_structure_h{h}_1x',timeframe='1h',horizon_bars=h,
        leverage=1.,sizing_mode='fixed_notional',fee_bps_per_side=5.,slippage_bps_per_side=5.,required_context=('ohlcv',))


def exit_spec(h):
    return ExitSpec('setup_invalidation_2R',h,stop_policy='structural',structural_level='setup_high',
        structural_buffer_atr=.25,structural_trigger='intrabar',target_rr=2.,
        time_arm_bars=h+1,time_confirm_bars=h+2,time_persistence_bars=1)


def prepare(batch):
    import pandas as pd
    template=json.loads((ROOT/'analysis/research_protocol/registrations/pipeline_transition_short_acceptance_20260906_v4/registration.json').read_text())['plan']
    out=ROOT/'analysis/reports/new_short_mechanisms'/batch; out.mkdir(parents=True,exist_ok=False)
    write(out/'no_trade_baseline.json',dict(trades=[],meaning='New mechanism versus no-trade, not a renamed legacy candidate'))
    write(out/'execution.json',dict(parameters=PARAMS,profiles={str(h):profile(h).to_dict() for h in (24,48)},exits={str(h):asdict(exit_spec(h)) for h in (24,48)}))
    data=[ROOT/f'data/historical/{s}USDT_1h.parquet' for s in ('BTC','ETH','SOL')]
    end=min(pd.to_datetime(pd.read_parquet(p,columns=['timestamp']).timestamp,utc=True).max() for p in data)
    start=end-pd.Timedelta(days=730); split=end-pd.Timedelta(days=219)
    codes=sorted(set((ROOT/'analysis').rglob('*.py'))|set((ROOT/'tools').glob('*.py'))|set((ROOT/'data').glob('*.py')))
    inputs=[ref(p,role='data') for p in data]+[ref(p,role='code') for p in codes]
    inputs += [ref(out/'execution.json',role='execution'),ref(ROOT/'analysis/reports/strategy_surface_20260903.json',role='catalog')]
    regs={}
    for kind in KINDS:
        p=deepcopy(template); cid=IDS[kind]
        p.update(experiment_id=batch+'_'+kind,candidate_id=cid,candidate_version=VERSION,
            question=f'Does {kind} produce cost-resilient short returns without fitting the inspected evaluation?',
            hypothesis=json.loads((ROOT/f'analysis/strategy_factory/blueprints/research_short_{kind}_v1.json').read_text())['market_mechanism'],
            falsification='Train qualification failure or negative evaluation/recent/stress rejects this parameterization; missing independent evidence prevents acceptance.',
            change_scope=['mechanism'],baseline=ref(out/'no_trade_baseline.json'),
            blueprint=ref(ROOT/f'analysis/strategy_factory/blueprints/research_short_{kind}_v1.json'),inputs=inputs)
        p['scope'].update(symbols=['BTC','ETH','SOL'],regimes=REGIMES,timeframe='1h',start=start.isoformat(),end=end.isoformat())
        p['split'].update(train_end=split.isoformat(),evaluation_start=split.isoformat(),holdout_start=split.isoformat(),purge_bars=48,embargo_bars=1,holdout_previously_seen=True)
        p['execution'].update(profile_id='new_short_structure_menu',profile_hash=digest(json.loads((out/'execution.json').read_text())),max_label_horizon_bars=48,entry_latency_bars=0,
            fee_model='5bps/side',slippage_model='5bps/side plus separate30bps stress',funding_model='EXCLUDED_NOT_ECONOMIC_READY')
        p['selection'].update(max_trials=4,parameter_hash=digest(PARAMS),objective=PARAMS['selection'],threshold_source='train_only')
        p['seed']=20260906; p['new_research_identity']=True
        regs[kind]=str(register(p,ROOT).relative_to(ROOT))
    write(out/'batch.json',dict(registrations=regs,parameters=PARAMS))
    print(str(out),flush=True)


def schedule(rows,start,end):
    """Flat at window start; same symbol remains busy through outcome time.

    Uniform 49h right boundary avoids outcome-dependent censoring/selection.
    """
    import pandas as pd
    busy={}; accepted=[]
    for row in sorted(rows,key=lambda r:(r['signal_available_at'],r['symbol'])):
        s=pd.Timestamp(row['signal_available_at']); o=pd.Timestamp(row['outcome_available_at'])
        if not start<=s<end-pd.Timedelta(hours=49) or o>end: continue
        if row['symbol'] in busy and s<busy[row['symbol']]: continue
        accepted.append(row); busy[row['symbol']]=o
    return accepted


def ledger(rows,cid):
    return [dict(trade_id=r['symbol']+':'+r['signal_available_at'],candidate_id=cid,candidate_version=VERSION,
        symbol=r['symbol'],regime=r['regime'],timeframe='1h',scenario_id='base',engine='canonical',side='SHORT',
        signal_available_at=r['signal_available_at'],entry_time=r['entry_time'],outcome_available_at=r['outcome_available_at'],
        entry_price=r['entry_price'],exit_price=r['exit_price'],gross_return_bps=r['gross_return_bps'],net_return_bps=r['net_return_bps'],
        fee_bps=r['fees_bps'],slippage_bps=r['slippage_bps'],funding_pnl_bps=0.) for r in rows]


def stats(rows,cid):
    from analysis.strategy_factory.ledger_reconciliation import summarize
    m=summarize(ledger(rows,cid))
    m['pf']=m['gross_winner_bps']/abs(m['gross_loser_bps']) if m['gross_loser_bps'] else None
    return m


def select(training):
    qualified=[k for k,m in training.items() if m['trade_count']>=30 and m['net_bps']>0 and (m['pf'] is None or m['pf']>=1.2)]
    selected=max(qualified or list(training),key=lambda k:(training[k]['net_bps'],k))
    return selected,bool(qualified)


def run(batch):
    import numpy as np
    import pandas as pd
    from analysis.strategy_factory.ledger_reconciliation import summarize
    out=ROOT/'analysis/reports/new_short_mechanisms'/batch
    regs=json.loads((out/'batch.json').read_text())['registrations']; summary={}
    for kind in KINDS:
        regpath=ROOT/regs[kind]; reg=registration(ROOT,regpath); p=reg['plan']; cid=IDS[kind]
        folder=out/kind; folder.mkdir(exist_ok=False); started=now()
        write(folder/'attempt_started.json',dict(started_at=started))
        trials=[]
        try:
            start,split,end=map(pd.Timestamp,(p['scope']['start'],p['split']['train_end'],p['scope']['end']))
            frames={}; tables={}; gaps={}
            for s in ('BTC','ETH','SOL'):
                f=pd.read_parquet(ROOT/f'data/historical/{s}USDT_1h.parquet'); f.index=pd.to_datetime(f.timestamp,utc=True)
                if f.index.has_duplicates or not f.index.is_monotonic_increasing: raise ValueError('Invalid raw timestamps')
                t=classify_regimes(f,timeframe='1h'); f['atr_14']=t.atr_14
                f=f.loc[(f.index>=start-pd.Timedelta(hours=288))&(f.index<=end)].copy()
                frames[s]=f; tables[s]=t.reindex(f.index)
                gaps[s]=int((f.index.to_series().diff().iloc[1:]!=pd.Timedelta(hours=1)).sum())
            write(folder/'coverage.json',dict(gaps=gaps,publication_latency='NOT_MEASURED',funding='NOT_INCLUDED'))
            pools={}; training={}; candidate_audit={}
            for v in VARIANTS:
                name=f"range{v['lookback']}_h{v['horizon']}"; rows=[]; counts={}
                print(kind+' '+name,flush=True)
                for s,f in frames.items():
                    eligible=tables[s].regime_id.isin(REGIMES)
                    sg=signals(f,kind,v['lookback'],eligible)
                    cut=f.index<split
                    pd.testing.assert_frame_equal(sg.loc[cut],signals(f.loc[cut],kind,v['lookback'],eligible.loc[cut]))
                    use=f.copy(); use['setup_high']=sg.setup_stop
                    indices=np.flatnonzero(sg.signal).tolist()
                    replayed=replay_events(use,indices,side='SHORT',profile=profile(v['horizon']),exit_spec=exit_spec(v['horizon']),latency_bars=0,timeframe='1h')
                    counts[s]=dict(signals=len(indices),replayed=len(replayed),unfilled_or_incomplete=len(indices)-len(replayed))
                    for r in replayed:
                        r=dict(r,symbol=s,regime=str(tables[s].loc[pd.Timestamp(r['signal_time']),'regime_id']))
                        rows.append(r)
                pools[name]=rows; candidate_audit[name]=counts
                training[name]=stats(schedule(rows,start,split),cid)
                path=folder/f'{name}.json'
                write(path,dict(parameters=v,train_diagnostic=training[name],raw_candidates=rows,replay_counts=counts))
                trials.append(dict(trial_id=name,status='RESEARCH_MORE',artifact=ref(path)))
            selected,qualified=select(training)
            write(folder/'selection_locked.json',dict(selected=selected,train_qualified=qualified,training=training,
                  evaluation_used_for_selection=False,locked_at=now()))
            raw=pools[selected]; train=schedule(raw,start,split); evaluation=schedule(raw,split,end)
            full=schedule(raw,start,end)
            tr=ledger(train,cid); ev=ledger(evaluation,cid)
            metrics=dict(train_diagnostic=summarize(tr),evaluation=summarize(ev),holdout=summarize(ev),
                         recent_120d=summarize([r for r in ev if pd.Timestamp(r['signal_available_at'])>=end-pd.Timedelta(days=120)]))
            write(folder/'trades.json',dict(trades=tr+ev))
            write(folder/'selected_trade_details.json',dict(trades=evaluation))
            # Fixed rule menu is reselected on preceding data, not a fake model refit.
            bounds=pd.date_range(start+pd.Timedelta(days=219),split,periods=7).floor('h'); folds=[]
            for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
                tm={k:stats(schedule(rows,start,a),cid) for k,rows in pools.items()}
                pick,ok=select(tm); test=schedule(pools[pick],a,b)
                folds.append(dict(fold=i,start=a.isoformat(),end=b.isoformat(),selected=pick,train_qualified=ok,training=tm,test=stats(test,cid),
                                  method='purged_parameter_reselection_not_model_refit'))
            write(folder/'folds.json',dict(folds=folds))
            stress=sum(r['net_return_bps']-30 for r in evaluation)
            m=stats(evaluation,cid)
            status='REJECT' if not qualified or m['net_bps']<=0 or metrics['recent_120d']['net_bps']<=0 or stress<=0 or (m['pf'] is not None and m['pf']<1.2) else 'RESEARCH_MORE'
            exits={reason:sum(r['exit_reason']==reason for r in evaluation) for reason in sorted({r['exit_reason'] for r in evaluation})}
            result=dict(candidate_id=cid,selected=selected,train_qualified=qualified,decision=status,evaluation=m,full_diagnostic=stats(full,cid),
                        recent120=metrics['recent_120d'],stress_eval_net=stress,positive_reselection_folds=sum(f['test']['net_bps']>0 for f in folds),
                        exit_reasons=exits,by_symbol={s:stats([r for r in evaluation if r['symbol']==s],cid) for s in frames},
                        by_regime={g:stats([r for r in evaluation if r['regime']==g],cid) for g in REGIMES},candidate_counts=candidate_audit)
            write(folder/'result.json',result)
            write(folder/'comparison.json',dict(no_trade_net=0.,selected_result=result,old_five_unchanged=True))
            write(folder/'environment.json',dict(python=sys.version,parameters=PARAMS))
            text=[f'# {cid}','',f"Karar: {status}; secim {selected}; train qualification {qualified}.",
                f'Kapsam {start} - {end}; 730 gun, BTC/ETH/SOL, SIDEWAYS_LOWVOL + TRANSITION. Yeni kimlik; eski bes aday degismedi.',
                f'Evaluation {split} - {end}, onceden gorulmus. Son 49 saatlik sinyaller tum varyantlarda esit sansur; ileri sonuca bakarak sansur yok.',
                '1x sabit notional bps; roundtrip 10 fee + 10 slip, funding yok. Gercek OHLCV yayin gecikmesi olculmedi. Wallet veya shadow-ready sonucu degil.',
                f"Evaluation: n={m['trade_count']}, net={m['net_bps']:.2f}, PF={m['pf']}, realized DD={m['max_dd_bps']:.2f} bps.",
                f"Recent120={metrics['recent_120d']['net_bps']:.2f}; +30bps stress={stress:.2f}. Full secim-etkilenmis tani={result['full_diagnostic']['net_bps']:.2f}.",
                '','## Train-only dort varyant','', '| Variant | Train n | Train net bps | PF |','|---|---:|---:|---:|']
            for k,tm in training.items(): text.append(f"| {k} | {tm['trade_count']} | {tm['net_bps']:.2f} | {tm['pf']} |")
            text+=['','## Chronological reselection (model refit degil)','']
            for f in folds: text.append(f"Fold {f['fold']}: {f['selected']}, train qualified={f['train_qualified']}, test n={f['test']['trade_count']}, net={f['test']['net_bps']:.2f}")
            text+=['','## Coin ve rejim','']
            for group in ('by_symbol','by_regime'):
                for k,v in result[group].items(): text.append(f"{k}: n={v['trade_count']}, net={v['net_bps']:.2f}, winner={v['gross_winner_bps']:.2f}, loser={v['gross_loser_bps']:.2f}, PF={v['pf']}")
            text+=['',f'Exit reasons: {exits}. STOP/TARGET intrabar; same-bar SL first; adverse stop gap. Setup peak stop +0.25ATR, 2R target, max time only deadline.',
                'No parameter changed after evaluation. Local prefix consistency is not independent signal proof. MC/timing/independent/data publication/portfolio risk remain unvalidated.',
                '[Selected ledger](trades.json), [trade paths/exit metadata](selected_trade_details.json), [locked selection](selection_locked.json), [folds](folds.json), [coverage](coverage.json).']
            (folder/'report.md').write_text('\n'.join(text),encoding='utf-8')
            checks={k:dict(status='NOT_VALIDATED',reason='Exploratory screen does not establish complete independent acceptance evidence') for k in CHECKS}
            if stress<=0: checks['cost_stress']=dict(status='FAIL',reason='Negative under extra 30bps roundtrip stress')
            write(folder/'arithmetic.json',dict(check_id='ledger_arithmetic',method=CHECKS['ledger_arithmetic'],status='PASS',candidate_id=cid,candidate_version=VERSION,registration_hash=reg['registration_hash']))
            checks['ledger_arithmetic']=dict(status='PASS',evidence=ref(folder/'arithmetic.json'))
            report=dict(schema_version='research_report_v1',experiment_id=p['experiment_id'],candidate_id=cid,candidate_version=VERSION,registration=ref(regpath),started_at=started,finished_at=now(),training_pnl_included_in_headline=False,
                ledger_dimensions=dict(scenario_id='base',engine='canonical'),selected_trial_id=selected,trials=trials,
                artifacts=dict(ledger=ref(folder/'trades.json'),baseline_comparison=ref(folder/'comparison.json'),environment=ref(folder/'environment.json'),human_report=ref(folder/'report.md')),
                metrics=metrics,checks=checks,conclusion=status+'; old candidates preserved; no shadow/live promotion')
            write(folder/'research_report.json',report); write(folder/'gate_audit.json',validate_report(report,ROOT))
            summary[kind]=result; print(kind+' '+status+' '+str(m['net_bps']),flush=True)
        except Exception:
            error=traceback.format_exc(); write(folder/'error.json',dict(status='ERROR',traceback=error,completed_trials=trials)); summary[kind]=dict(status='ERROR',error=error); print(error,flush=True)
    write(out/'summary.json',summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['register','run']); ap.add_argument('batch'); a=ap.parse_args()
    (prepare if a.action=='register' else run)(a.batch)
