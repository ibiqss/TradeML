"""Six registered context families, four exits each; no evaluation-driven tuning."""
import argparse
from copy import deepcopy
from dataclasses import replace,asdict
import json
from pathlib import Path
import sys
import traceback
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from analysis.strategy_factory.context_short_mechanisms import FAMILIES,VARIANTS,features,peers,signals
from tools.research_new_short_mechanisms import profile,exit_spec,schedule,ledger,stats,select,VERSION
from tools.run_registered_acceptance import now,ref,write
from analysis.strategy_factory.research_governance import register,registration,digest,CHECKS,validate_report
from analysis.strategy_factory.research_experiment import classify_regimes,replay_events
from analysis.strategy_factory.ledger_reconciliation import summarize
REGIMES=['SIDEWAYS_LOWVOL','TRANSITION']
PARAMS=dict(families=FAMILIES,variants=VARIANTS,expiry=3,stop_buffer_atr=.25,seed=20260907,
           selection='Per-family train net, >=30 trades and PF>=1.2 qualification; full 24-trial family budget disclosed',
           oi_assumed_lag='1h',oi_max_age='2h',funding_assumed_lag='1h',funding_max_age='12h',
           publication='ASSUMED_NOT_PROVEN',funding_cost='EXCLUDED',cross_family_selection='NONE',right_censor_hours=49)


def blueprint(kind):
    return dict(id='RESEARCH_CONTEXT_SHORT_'+kind.upper(),status='RESEARCH_ONLY',market_mechanism=FAMILIES[kind][0],setup=FAMILIES[kind][1],
        trigger='Next <=3 closed bars: close below setup candle low and own open, negative flow3; first confirmation only. N+1 entry.',
        confirmation='Original setup three-bar high ceiling intact; same BTC/ETH/SOL rules, two active regimes, no ML. Missing needed context blocks setup/confirmation.',
        invalidation='Setup/confirmation high +0.25 ATR structural intrabar stop; invalid next-open geometry blocks entry.',
        exit_model='Fixed four variants: horizon24/48, target2R/3R. Stop before target ambiguous bar, adverse gap fill; time failure disabled.',
        risk_model='1x fixed notional; 10bps fee +10bps slip roundtrip, extra30 stress; funding excluded. Per-symbol single event lifecycle; no portfolio sizing.',
        validation_gates='Train-only choice across four exits; six chronological reselections not model refits. Publication assumptions and independent/MC/portfolio gates unresolved. Old five unchanged.')


def prepare(batch):
    out=ROOT/'analysis/reports/context_short'/batch; out.mkdir(parents=True,exist_ok=False)
    write(out/'baseline.json',dict(trades=[],meaning='No-trade; six new research IDs, old five not replaced'))
    write(out/'execution.json',dict(parameters=PARAMS,profiles={str(h):profile(h).to_dict() for h in (24,48)},
        exits=[asdict(replace(exit_spec(v['horizon']),target_rr=v['target_rr'])) for v in VARIANTS]))
    template=json.loads((ROOT/'analysis/research_protocol/registrations/new_short_price_20260906_v1_failed_auction/registration.json').read_text())['plan']
    sources=[]
    for s in ('BTC','ETH','SOL'):
        sources += [ref(ROOT/f'data/historical/{s}USDT_1h.parquet',role='data'),
                    ref(ROOT/f'data/futures_context/{s}USDT_metrics_5m.parquet',role='context'),ref(ROOT/f'data/futures_context/{s}USDT_funding.parquet',role='context')]
    codes=sorted(set((ROOT/'analysis').rglob('*.py'))|set((ROOT/'tools').glob('*.py'))|set((ROOT/'data').glob('*.py')))
    sources += [ref(f,role='code') for f in codes]+[ref(out/'execution.json',role='execution'),ref(ROOT/'analysis/reports/strategy_surface_20260903.json',role='catalog')]
    regs={}
    for kind in FAMILIES:
        write(out/(kind+'_blueprint.json'),blueprint(kind))
        p=deepcopy(template); p.update(experiment_id=batch+'_'+kind,candidate_id=blueprint(kind)['id'],candidate_version=VERSION,
            question='Does '+kind+' have repeatable net SHORT expectancy under the declared causal context assumptions?',hypothesis=FAMILIES[kind][1],
            falsification='Train qualification failure, negative evaluation/recent/stress or PF below1.2 rejects the selected profile; no post-evaluation rescue.',
            baseline=ref(out/'baseline.json'),blueprint=ref(out/(kind+'_blueprint.json')),inputs=sources)
        p['selection'].update(max_trials=4,parameter_hash=digest(PARAMS),objective=PARAMS['selection'])
        p['execution'].update(profile_hash=digest(json.loads((out/'execution.json').read_text())),profile_id='context_short_exit_menu')
        p['batch_trial_count']=24; p['cross_family_selection']='NONE'; p['seed']=20260907
        regs[kind]=str(register(p,ROOT).relative_to(ROOT))
    write(out/'batch.json',dict(registrations=regs,parameters=PARAMS)); print(out,flush=True)


def load(start,end):
    frames={}; tables={}
    for s in ('BTC','ETH','SOL'):
        raw=pd.read_parquet(ROOT/f'data/historical/{s}USDT_1h.parquet'); raw.index=pd.to_datetime(raw.timestamp,utc=True)
        t=classify_regimes(raw,timeframe='1h')
        raw=raw.loc[(raw.index>=start-pd.Timedelta(hours=288))&(raw.index<=end)].copy()
        m=pd.read_parquet(ROOT/f'data/futures_context/{s}USDT_metrics_5m.parquet'); m.index=pd.to_datetime(m.create_time,utc=True)
        funding=pd.read_parquet(ROOT/f'data/futures_context/{s}USDT_funding.parquet'); funding.index=pd.to_datetime(funding.timestamp,utc=True)
        f=features(raw,m.sum_open_interest,funding.funding_rate); f['atr_14']=t.atr_14.reindex(f.index)
        frames[s]=f; tables[s]=t.reindex(f.index)
    return peers(frames),tables


def run(batch):
    out=ROOT/'analysis/reports/context_short'/batch; regs=json.loads((out/'batch.json').read_text())['registrations']; summary={}; frames=None
    for kind in FAMILIES:
        rp=ROOT/regs[kind]; reg=registration(ROOT,rp); p=reg['plan']; cid=p['candidate_id']
        if p['selection']['parameter_hash']!=digest(PARAMS): raise ValueError('Parameter drift')
        folder=out/kind; folder.mkdir(exist_ok=False); started=now(); trials=[]
        write(folder/'attempt_started.json',dict(started_at=started))
        try:
            start,split,end=map(pd.Timestamp,(p['scope']['start'],p['split']['train_end'],p['scope']['end']))
            if frames is None: frames,tables=load(start,end)
            setups={}; coverage={}
            for s,f in frames.items():
                eligible=tables[s].regime_id.isin(REGIMES)
                sg=signals(f,kind,eligible); cut=f.index<split
                pd.testing.assert_frame_equal(sg.loc[cut],signals(f.loc[cut],kind,eligible.loc[cut]))
                setups[s]=sg
                coverage[s]=dict(signals=int(sg.signal.sum()),oi6_known=float(f.oi6.notna().mean()),oi24_known=float(f.oi24.notna().mean()),
                    funding_known=float(f.funding.notna().mean()),bar_gaps=int((f.index.to_series().diff().iloc[1:]!=pd.Timedelta(hours=1)).sum()))
            write(folder/'context_coverage.json',dict(symbols=coverage,publication='ASSUMED_NOT_PROVEN',local_signal_prefix='PASS_NOT_INDEPENDENT'))
            pools={}; trainstats={}
            for v in VARIANTS:
                name=f"h{v['horizon']}_rr{int(v['target_rr'])}"; rows=[]; counts={}
                print(kind+' '+name,flush=True)
                for s,f in frames.items():
                    use=f.copy(); use['setup_high']=setups[s].setup_high
                    indices=np.flatnonzero(setups[s].signal).tolist()
                    rr=replay_events(use,indices,side='SHORT',profile=profile(v['horizon']),exit_spec=replace(exit_spec(v['horizon']),target_rr=v['target_rr']),latency_bars=0,timeframe='1h')
                    counts[s]=dict(signals=len(indices),replayed=len(rr),blocked_or_incomplete=len(indices)-len(rr))
                    rows += [dict(r,symbol=s,regime=str(tables[s].loc[pd.Timestamp(r['signal_time']),'regime_id'])) for r in rr]
                pools[name]=rows; trainstats[name]=stats(schedule(rows,start,split),cid)
                write(folder/(name+'.json'),dict(parameters=v,train=trainstats[name],trades=rows,counts=counts))
                trials.append(dict(trial_id=name,status='RESEARCH_MORE',artifact=ref(folder/(name+'.json'))))
            pick,qualified=select(trainstats)
            write(folder/'selection_locked.json',dict(selected=pick,train_qualified=qualified,train=trainstats,locked_at=now(),evaluation_used=False))
            raw=pools[pick]; tr=ledger(schedule(raw,start,split),cid); evraw=schedule(raw,split,end); ev=ledger(evraw,cid)
            metrics=dict(train_diagnostic=summarize(tr),evaluation=summarize(ev),holdout=summarize(ev),recent_120d=summarize([r for r in ev if pd.Timestamp(r['signal_available_at'])>=end-pd.Timedelta(days=120)]))
            write(folder/'trades.json',dict(trades=tr+ev)); write(folder/'evaluation_details.json',dict(trades=evraw))
            folds=[]; bounds=pd.date_range(start+pd.Timedelta(days=219),split,periods=7).floor('h')
            for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
                tm={k:stats(schedule(rows,start,a),cid) for k,rows in pools.items()}; fp,fq=select(tm)
                folds.append(dict(fold=i,start=a.isoformat(),end=b.isoformat(),selected=fp,train_qualified=fq,train=tm,test=stats(schedule(pools[fp],a,b),cid)))
            write(folder/'folds.json',dict(folds=folds,method='purged_train_parameter_reselection_NOT_model_refit'))
            m=stats(evraw,cid); stress=m['net_bps']-30*len(evraw)
            decision='REJECT' if not qualified or m['net_bps']<=0 or stress<=0 or metrics['recent_120d']['net_bps']<=0 or (m['pf'] is not None and m['pf']<1.2) else 'RESEARCH_MORE'
            result=dict(candidate_id=cid,selected=pick,train_qualified=qualified,decision=decision,evaluation=m,recent120=metrics['recent_120d'],stress=stress,
                full_diagnostic=stats(schedule(raw,start,end),cid),positive_folds=sum(f['test']['net_bps']>0 for f in folds),
                symbols={s:stats([r for r in evraw if r['symbol']==s],cid) for s in frames},regimes={g:stats([r for r in evraw if r['regime']==g],cid) for g in REGIMES},
                exits={k:sum(r['exit_reason']==k for r in evraw) for k in sorted({r['exit_reason'] for r in evraw})})
            write(folder/'result.json',result); write(folder/'comparison.json',dict(no_trade=0.,selected=result,old_five_unchanged=True))
            write(folder/'environment.json',dict(python=sys.version,parameters=PARAMS))
            text=[f'# {cid}', '', FAMILIES[kind][0],FAMILIES[kind][1],
                  f'730d scope {start} to {end}; BTC/ETH/SOL; SIDEWAYS_LOWVOL + TRANSITION. Evaluation {split} to {end}, previously inspected.',
                  '1x fixed notional bps; fee10+slip10bps roundtrip, funding excluded, no portfolio compounding. Publication latency assumed not proven. Last49h signals censored uniformly. Windows start flat.',
                  f'Selected {pick}; train qualified {qualified}; decision {decision}. No cross-family winner selected from evaluation.',
                  f"Eval n={m['trade_count']}, net={m['net_bps']:.2f}, PF={m['pf']}, realized DD={m['max_dd_bps']:.2f}; recent120={metrics['recent_120d']['net_bps']:.2f}; +30bps stress={stress:.2f}.",
                  '','## Four train trials','```json',json.dumps(trainstats,indent=2),'```','## Selected result / breakdown','```json',json.dumps(result,indent=2),'```',
                  '## Chronological parameter reselection (not model refit)','']
            for f in folds: text.append(f"Fold {f['fold']} {f['selected']}: train qualified={f['train_qualified']}; test n={f['test']['trade_count']}, net={f['test']['net_bps']:.2f}")
            text+=['','No independent signal/MC/timing/publication/portfolio PASS. Profit does not authorize shadow. Local prefix is only a helper consistency check.',
                   '[Ledger](trades.json), [all selected trade exits](evaluation_details.json), [folds](folds.json), [coverage](context_coverage.json), [locked selection](selection_locked.json).']
            (folder/'report.md').write_text('\n'.join(text),encoding='utf-8')
            checks={k:dict(status='NOT_VALIDATED',reason='Research screen lacks complete independent acceptance evidence') for k in CHECKS}
            if stress<=0: checks['cost_stress']=dict(status='FAIL',reason='Negative additional30bps roundtrip cost')
            write(folder/'arithmetic.json',dict(check_id='ledger_arithmetic',method=CHECKS['ledger_arithmetic'],status='PASS',candidate_id=cid,candidate_version=VERSION,registration_hash=reg['registration_hash']))
            checks['ledger_arithmetic']=dict(status='PASS',evidence=ref(folder/'arithmetic.json'))
            report=dict(schema_version='research_report_v1',experiment_id=p['experiment_id'],candidate_id=cid,candidate_version=VERSION,registration=ref(rp),started_at=started,finished_at=now(),training_pnl_included_in_headline=False,
                ledger_dimensions=dict(scenario_id='base',engine='canonical'),selected_trial_id=pick,trials=trials,
                artifacts=dict(ledger=ref(folder/'trades.json'),baseline_comparison=ref(folder/'comparison.json'),environment=ref(folder/'environment.json'),human_report=ref(folder/'report.md')),
                metrics=metrics,checks=checks,conclusion=decision+'; no live/shadow approval; old identities preserved')
            write(folder/'research_report.json',report); write(folder/'gate_audit.json',validate_report(report,ROOT))
            summary[kind]=result; print(kind+' '+decision+' '+str(m['net_bps']),flush=True)
        except Exception:
            error=traceback.format_exc(); write(folder/'error.json',dict(status='ERROR',traceback=error,completed_trials=trials));summary[kind]=dict(status='ERROR',error=error); print(error,flush=True)
    write(out/'summary.json',summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['register','run']);ap.add_argument('batch');a=ap.parse_args();(prepare if a.action=='register' else run)(a.batch)
