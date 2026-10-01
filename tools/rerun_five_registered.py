"""Frozen five-candidate validation batch. No search, promotion or CSV export."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_registered_acceptance import now, write, ref, training_mask
from analysis.strategy_factory.research_governance import register, registration, digest, CHECKS, validate_report

CONFIG = {
 'LONG_FROZEN_CORE_69K': dict(kind='core', side='LONG', regime=['SIDEWAYS_LOWVOL','TRANSITION','SIDEWAYS_SHOCK'], h=96, q=None, delay=4, latency=dict(BTC=4,ETH=4,SOL=4), blueprint='long_69k_parent_core_v1.json', version='long_69k_parent_reconstruction_v1'),
 'LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER': dict(kind='barrier', side='LONG', regime=['SIDEWAYS_LOWVOL'], h=48, q=.7, delay=6, latency=dict(BTC=0,ETH=0,SOL=0), blueprint='long_sideways_barrier_path_classifier_v2.json', version='research_v1'),
 'LONG_TRANSITION_BARRIER_PATH_CLASSIFIER': dict(kind='barrier', side='LONG', regime=['TRANSITION'], h=48, q=.7, delay=0, latency=dict(BTC=0,ETH=0,SOL=0), blueprint='long_transition_barrier_path_classifier_v2.json', version='research_v1'),
 'SHORT_70K_SIDEWAYS_FEATURE_GUARD': dict(kind='guard', side='SHORT', regime=['SIDEWAYS_LOWVOL'], h=72, q=.8, delay=0, latency=dict(BTC=2,ETH=5,SOL=4), blueprint='short_sideways_feature_guard_v2.json', version='feature_guard_train_only_v1'),
 'SHORT_70K_TARGETED_CAUSAL_RANKER': dict(kind='ranker', side='SHORT', regime=['TRANSITION'], h=96, q=.7, delay=0, latency=dict(BTC=2,ETH=4,SOL=4), blueprint='short_transition_targeted_causal_ranker_v2.json', version='targeted_quantile_scan_v1'),
}


def profile(cfg):
    from analysis.pipeline_contracts import ExecutionProfile
    return ExecutionProfile(profile_id=f"registered_raw_{cfg['kind']}_{cfg['regime'][0]}_h{cfg['h']}", timeframe='1h', horizon_bars=cfg['h'], fee_bps_per_side=5., slippage_bps_per_side=5., leverage=1., sizing_mode='fixed_notional', required_context=('ohlcv','aggtrade_large_flow','oi','funding'))


def prepare(batch):
    import pandas as pd
    from analysis.strategy_factory.strategy_gate_audit import SOURCE_REPORTS
    template = json.loads((ROOT/'analysis/research_protocol/registrations/pipeline_transition_short_acceptance_20260906_v4/registration.json').read_text())['plan']
    code = sorted(set((ROOT/'analysis').rglob('*.py')) | set((ROOT/'tools').glob('*.py')) | set((ROOT/'data').glob('*.py')))
    inputs = [ref(ROOT/r['path'], role=r['role']) for r in template['inputs'] if r['role'] in ('data','context','catalog')]
    inputs += [ref(p,role='code') for p in code]
    for name in ('long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json','long_50k_loss_gate_combo_search_730d_20260828.json'):
        inputs.append(ref(ROOT/'archive/strategy_surface_overflow_20260903'/name, role='execution'))
    end = min(pd.to_datetime(pd.read_parquet(ROOT/f'data/historical/{s}USDT_1h.parquet',columns=['timestamp']).timestamp,utc=True).max() for s in ('BTC','ETH','SOL'))
    start, split = end-pd.Timedelta(days=730), end-pd.Timedelta(days=219)
    paths = {}
    for cid,cfg in CONFIG.items():
        p = deepcopy(template)
        p.update(experiment_id=batch+'_'+cid.lower(),candidate_id=cid,candidate_version=cfg['version'],question='Rerun this exact frozen candidate without alpha selection; report all failed or missing gates.',hypothesis='The frozen mechanism can be replayed honestly on the declared evaluation window.',falsification='Negative metrics or missing/failed evidence preclude readiness.',baseline=ref(ROOT/SOURCE_REPORTS[cid]),blueprint=ref(ROOT/'analysis/strategy_factory/blueprints'/cfg['blueprint']),inputs=inputs+[ref(ROOT/'analysis/strategy_factory/blueprints'/cfg['blueprint'],role='execution')])
        p['scope'].update(start=start.isoformat(),end=end.isoformat(),regimes=cfg['regime'])
        p['split'].update(train_end=split.isoformat(),evaluation_start=split.isoformat(),holdout_start=split.isoformat(),purge_bars=cfg['h']+max(cfg['delay'],max(cfg['latency'].values())),embargo_bars=1)
        p['execution'].update(profile_id=profile(cfg).profile_id,profile_hash=digest(profile(cfg).to_dict()),max_label_horizon_bars=cfg['h'],entry_latency_bars=max(cfg['delay'],max(cfg['latency'].values())))
        p['selection'].update(parameter_hash=digest(cfg),max_trials=1)
        paths[cid] = str(register(p,ROOT).relative_to(ROOT))
    out=ROOT/'analysis/reports/five_registered'/batch
    out.mkdir(parents=True,exist_ok=False)
    write(out/'batch.json',dict(registrations=paths,configs=CONFIG))
    print(out,flush=True)


def fit_signal(frame, cfg, start, split, end, plan):
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from analysis.strategy_factory.short_70k_causal_ranker import _features, _target, _train_model
    from tools.validate_transition_long_barrier_classifier_loss_pause import _barrier_labels
    x=_features(frame)
    regime=frame.attrs['_contract_regime_table'].regime_id.eq(cfg['regime'][0])
    y = _barrier_labels(frame,horizon=cfg['h'],up_bps=500.,down_bps=300.,regime_id=cfg['regime'][0]) if cfg['kind']=='barrier' else _target(frame,cfg['h'])
    mask=regime & training_mask(frame.index,start,split,plan) & y.notna()
    if cfg['kind']=='barrier':
        med=x.loc[mask].median().fillna(0.)
        model=HistGradientBoostingClassifier(max_iter=180,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=8.,random_state=20260902,early_stopping=False)
        model.fit(x.loc[mask].fillna(med).fillna(0.),y.loc[mask].astype(int))
        scores=pd.Series(model.predict_proba(x.fillna(med).fillna(0.))[:,1],index=x.index)
    else:
        model,scores,med=_train_model(x,y,mask)
    threshold=float(scores.loc[mask].quantile(cfg['q']))
    signal=regime & scores.ge(threshold)
    guards={}
    if cfg['kind']=='barrier':
        signal &= frame.peer_basket_return_24.ge(0.)
    elif cfg['kind']=='guard':
        for name,q in [('peer_basket_return_24',.2),('range_position48',.4),('atr_rank_240',.2)]:
            guards[name]=float(x.loc[mask,name].quantile(q))
            signal &= x[name].ge(guards[name])
    signal &= (frame.index>=split)&(frame.index<end)
    if cfg['delay'] and cfg['kind']=='barrier':
        signal=signal.shift(cfg['delay'],fill_value=False) & regime
    return signal,dict(train_rows=int(mask.sum()),train_end=str(x.index[mask].max()),threshold=threshold,guards=guards,model_class=type(model).__name__)


def replay(frames, signals, cfg, end, *, extra_cost=0.):
    import numpy as np
    import pandas as pd
    from analysis.strategy_factory.research_experiment import replay_events, ExitSpec, _non_overlapping_signal_indices
    from tools.validate_transition_long_ranker_loss_pause import _apply_loss_pause
    rows=[]
    for s,f in frames.items():
        latency=cfg['latency'][s]
        events=_non_overlapping_signal_indices(f,list(np.flatnonzero(signals[s])),horizon_bars=cfg['h']+latency)
        current=replay_events(f,events,side=cfg['side'],profile=profile(cfg),exit_spec=ExitSpec('fixed_'+str(cfg['h']),cfg['h']),latency_bars=latency,timeframe='1h')
        for r in current:
            if pd.Timestamp(r['outcome_available_at'])<=end:
                r=dict(r,symbol=s)
                r['net_return_bps']-=extra_cost
                r['fees_bps']+=extra_cost
                rows.append(r)
    return _apply_loss_pause(rows,36) if cfg['kind']=='barrier' else rows


def normalized(rows,cid,cfg,frames):
    import pandas as pd
    answer=[]
    for r in rows:
        s=r['symbol']
        st=pd.Timestamp(r['signal_time'])
        regime=str(frames[s].attrs['_contract_regime_table'].loc[st,'regime_id'])
        answer.append(dict(trade_id=s+':'+st.isoformat(),candidate_id=cid,candidate_version=cfg['version'],symbol=s,regime=regime,timeframe='1h',scenario_id='base',engine='canonical',side=cfg['side'],signal_available_at=r.get('signal_available_at',(st+pd.Timedelta(hours=1)).isoformat()),entry_time=str(r['entry_time']),outcome_available_at=r.get('outcome_available_at',(pd.Timestamp(r['exit_time'])+pd.Timedelta(hours=1)).isoformat()),entry_price=float(r['entry_price']),exit_price=float(r['exit_price']),gross_return_bps=float(r['gross_return_bps']),net_return_bps=float(r['net_return_bps']),fee_bps=float(r.get('fees_bps',10.)),slippage_bps=float(r.get('slippage_bps',10.)),funding_pnl_bps=0.))
    return sorted(answer,key=lambda r:r['signal_available_at'])


def run(batch):
    import pandas as pd
    from analysis.strategy_factory.regime_mechanism_search import _load_frames
    from analysis.strategy_factory.ledger_reconciliation import summarize
    out=ROOT/'analysis/reports/five_registered'/batch
    registrations=json.loads((out/'batch.json').read_text())['registrations']
    frames=_load_frames(('BTC','ETH','SOL'),ROOT/'data/historical',ROOT/'data/microstructure',ROOT/'data/futures_context',allow_derived_oi=True)
    summary={}
    for cid,cfg in CONFIG.items():
        regpath=ROOT/registrations[cid]
        reg=registration(ROOT,regpath); p=reg['plan']
        folder=out/cid.lower(); folder.mkdir(exist_ok=False)
        started=now(); write(folder/'attempt_started.json',dict(started_at=started,registration_hash=reg['registration_hash']))
        print('START '+cid,flush=True)
        try:
            start,split,end=map(pd.Timestamp,(p['scope']['start'],p['split']['train_end'],p['scope']['end']))
            folds=[]; fitmeta={}; full_diagnostic=None
            if cfg['kind']=='core':
                from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import _build_events,COMBO_DEFAULT
                from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX,apply_window,WindowSpec
                raw,_=_build_events(COMBO_DEFAULT,EXTENSION_MIX)
                accepted,diag=apply_window(raw,WindowSpec('global_loss2_window48h_pause48h','global',2,48,48))
                write(folder/'raw_full_diagnostic.json',dict(trades=accepted,scheduler=diag,warning='Historically selected rules; not untouched OOS; legacy timestamp semantics need independent proof'))
                full_diagnostic=dict(trades=len(accepted),net_bps=sum(r['net_return_bps'] for r in accepted))
                rows=[r for r in accepted if split<=pd.Timestamp(r['signal_time'])<end and pd.Timestamp(r.get('outcome_available_at',pd.Timestamp(r['exit_time'])+pd.Timedelta(hours=1)))<=end]
                stress_net=sum(r['net_return_bps']-30 for r in rows)
            else:
                signals={}
                for s,f in frames.items():
                    signals[s],fitmeta[s]=fit_signal(f,cfg,start,split,end,p)
                rows=replay(frames,signals,cfg,end)
                stress_rows=replay(frames,signals,cfg,end,extra_cost=30.)
                stress_net=sum(r['net_return_bps'] for r in stress_rows)
                write(folder/'stress_trades.json',dict(trades=stress_rows,extra_roundtrip_bps=30.,funding_included=False))
                bounds=pd.date_range(start+pd.Timedelta(days=219),split,periods=7).floor('h')
                for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
                    sig={}; meta={}
                    for s,f in frames.items():
                        sig[s],meta[s]=fit_signal(f,cfg,start,a,b-pd.Timedelta(hours=p['split']['purge_bars']+1),p)
                    fr=replay(frames,sig,cfg,b)
                    write(folder/f'fold_{i}.json',dict(trades=fr,fit=meta,test_start=a.isoformat(),test_end=b.isoformat()))
                    folds.append(dict(fold=i,net_bps=sum(r['net_return_bps'] for r in fr),trades=len(fr),evidence=ref(folder/f'fold_{i}.json')))
                    print(cid+' fold '+str(i)+' done',flush=True)
            ledger=normalized(rows,cid,cfg,frames)
            write(folder/'trades.json',dict(trades=ledger))
            metrics=dict(train_diagnostic=summarize([]),evaluation=summarize(ledger),holdout=summarize(ledger),recent_120d=summarize([r for r in ledger if pd.Timestamp(r['signal_available_at'])>=end-pd.Timedelta(days=120)]))
            write(folder/'baseline_comparison.json',dict(historical=ref(ROOT/p['baseline']['path']),metrics=metrics,legacy_full_diagnostic=full_diagnostic,warning='Training PnL excluded; historical headline not same measurement; holdout previously inspected'))
            write(folder/'environment.json',dict(python=sys.version,fit=fitmeta))
            write(folder/'folds.json',dict(folds=folds))
            checks={k:dict(status='NOT_VALIDATED',reason='No complete independent acceptance evidence; old PASS is not inherited') for k in CHECKS}
            evidence=dict(check_id='ledger_arithmetic',method=CHECKS['ledger_arithmetic'],status='PASS',candidate_id=cid,candidate_version=cfg['version'],registration_hash=reg['registration_hash'],ledger=ref(folder/'trades.json'))
            write(folder/'arithmetic.json',evidence); checks['ledger_arithmetic']=dict(status='PASS',evidence=ref(folder/'arithmetic.json'))
            positives=sum(f['net_bps']>0 for f in folds)
            if folds and positives<5:
                checks['walk_forward']=dict(status='FAIL',reason=f'Actual refits: {positives}/6 positive',folds=folds)
            if stress_net<=0:
                checks['cost_stress']=dict(status='FAIL',reason='Negative with additional 30 bps roundtrip cost')
            pf=metrics['evaluation']['gross_winner_bps']/abs(metrics['evaluation']['gross_loser_bps']) if metrics['evaluation']['gross_loser_bps'] else None
            result=dict(candidate_id=cid,metrics=metrics,pf=pf,stress_net_bps=stress_net,wf_positive=positives if folds else None,wf_folds=len(folds),legacy_full_diagnostic=full_diagnostic,status='RESEARCH_MORE')
            write(folder/'trial.json',result)
            text=f"# {cid}\n\nFrozen raw candidate; no stop/TP added. 730d data scope {start} to {end}; evaluation {split} to {end}. BTC/ETH/SOL.\n\nEvaluation: {len(ledger)} trades, {metrics['evaluation']['net_bps']:.3f} net bps; PF {pf}; realized DD {metrics['evaluation']['max_dd_bps']:.3f} bps. Recent120: {metrics['recent_120d']['net_bps']:.3f} bps. Additional 30bps cost: {stress_net:.3f} bps. Fees/slippage baseline 20bps roundtrip; funding excluded. Not wallet compounding.\n\nActual model refits: {positives}/{len(folds)} positive. Core has no new model fit; its historical selection cannot be reconstructed as untouched WF. Holdout is previously seen, not independent. In-sample historical headlines are not current evaluation returns.\n\n[Trades](trades.json), [folds](folds.json), [comparison](baseline_comparison.json). Full independent causality/source freshness/timing/MC/portfolio evidence is not claimed. Live BLOCKED.\n"
            (folder/'report.md').write_text(text,encoding='utf-8')
            report=dict(schema_version='research_report_v1',experiment_id=p['experiment_id'],candidate_id=cid,candidate_version=cfg['version'],registration=ref(regpath),started_at=started,finished_at=now(),training_pnl_included_in_headline=False,ledger_dimensions=dict(scenario_id='base',engine='canonical'),selected_trial_id='fixed',trials=[dict(trial_id='fixed',status='RESEARCH_MORE',artifact=ref(folder/'trial.json'))],artifacts={k:ref(folder/n) for k,n in dict(ledger='trades.json',baseline_comparison='baseline_comparison.json',environment='environment.json',human_report='report.md').items()},metrics=metrics,checks=checks,conclusion='Frozen validation rerun; no acceptance without remaining gates')
            write(folder/'research_report.json',report)
            audit=validate_report(report,ROOT); write(folder/'gate_audit.json',audit)
            result['contract']=audit['status']; summary[cid]=result
        except Exception:
            error=traceback.format_exc(); write(folder/'error.json',dict(status='ERROR',traceback=error)); summary[cid]=dict(status='ERROR',reason=error)
        print('DONE '+cid+' '+summary[cid]['status'],flush=True)
    write(out/'summary.json',summary)
    lines=['# Five frozen candidate rerun','', 'All returns are evaluation-only fixed-notional 1x bps, not wallet ROI. Funding excluded. Holdout previously seen.','', '| Candidate | Trades | Net bps | PF | Realized DD bps | Recent120 bps | +30bps stress | Actual refit |','|---|---:|---:|---:|---:|---:|---:|---|']
    for cid,r in summary.items():
        if r['status']=='ERROR': lines.append(f'| {cid} | ERROR | — | — | — | — | — | — |'); continue
        m=r['metrics']['evaluation']; lines.append(f"| [{cid}]({cid.lower()}/report.md) | {m['trade_count']} | {m['net_bps']:.1f} | {r['pf']} | {m['max_dd_bps']:.1f} | {r['metrics']['recent_120d']['net_bps']:.1f} | {r['stress_net_bps']:.1f} | {r['wf_positive']}/{r['wf_folds']} |")
    (out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,default=str),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['register','run']); ap.add_argument('batch'); a=ap.parse_args()
    (prepare if a.action=='register' else run)(a.batch)
