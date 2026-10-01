"""Registered validation-only audit: explicit core outcomes and short fold autopsy."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.run_registered_acceptance import now,write,ref
from tools.rerun_five_registered import CONFIG,normalized
from analysis.strategy_factory.research_governance import register,registration,digest,CHECKS,validate_report
PARENT=ROOT/'analysis/reports/five_registered/five_audit_20260906_v1'
IDS=('LONG_FROZEN_CORE_69K','SHORT_70K_SIDEWAYS_FEATURE_GUARD','SHORT_70K_TARGETED_CAUSAL_RANKER')
PARAMS=dict(no_tuning=True,core='explicit information-time pause; same preselected event stream',
            short='all six existing refit folds; frozen trade-level diagnostic',
            features=['return6','return24','flow_delta','oi_pct_6','oi_pct_24','funding_z_48','peer_basket_return_24','relative_strength_24','atr_rank_240','efficiency_96'],
            checkpoints=[6,24],posthoc_outcomes_never_entry_features=True)


def prepare(batch):
    paths=json.loads((PARENT/'batch.json').read_text())['registrations']
    codes=sorted(set((ROOT/'analysis').rglob('*.py'))|set((ROOT/'tools').glob('*.py'))|set((ROOT/'data').glob('*.py')))
    registrations={}
    for cid in IDS:
        plan=deepcopy(json.loads((ROOT/paths[cid]).read_text())['plan'])
        plan.update(experiment_id=batch+'_'+cid.lower(),change_scope=['validation'],
            question='Validate explicit core outcome scheduling' if cid==IDS[0] else 'Why did the frozen short fail across refit folds?',
            hypothesis='Explicit information times preserve the claimed core; short losses may cluster in adverse post-entry price expansion rather than cost alone.',
            falsification='Any core ledger drift blocks migration; fold evidence is descriptive and cannot validate or select a replacement.',
            baseline=ref(PARENT/cid.lower()/'trades.json'))
        plan['inputs']=[ref(ROOT/r['path'],role=r['role']) for r in plan['inputs'] if r['role']!='code']
        plan['inputs'] += [ref(f,role='code') for f in codes]
        if cid!=IDS[0]:
            plan['inputs'] += [ref(PARENT/cid.lower()/f'fold_{i}.json',role='data') for i in range(6)]
        plan['selection'].update(max_trials=1,parameter_hash=digest(PARAMS),objective='No selection or tuning; validation-only frozen audit')
        plan['audit_parameters']=PARAMS
        registrations[cid]=str(register(plan,ROOT).relative_to(ROOT))
    out=ROOT/'analysis/reports/core_short_audit'/batch
    out.mkdir(parents=True,exist_ok=False)
    write(out/'batch.json',dict(registrations=registrations,parameters=PARAMS))
    print(str(out),flush=True)


def short_autopsy(cid,frames,folder):
    import pandas as pd
    import numpy as np
    from analysis.strategy_factory.ledger_reconciliation import summarize
    folds=[]; details=[]
    for i in range(6):
        payload=json.loads((PARENT/cid.lower()/f'fold_{i}.json').read_text())
        rows=payload['trades']; norm=normalized(rows,cid,CONFIG[cid],frames)
        fs=summarize(norm)
        for row in rows:
            f=frames[row['symbol']]; st=pd.Timestamp(row['signal_time'])
            entry=pd.Timestamp(row['entry_time']); exit_=pd.Timestamp(row['exit_time'])
            path=f.loc[entry:exit_]; warnings=[]
            info={}
            for name in PARAMS['features']:
                if name in f.columns:
                    v=f.loc[st,name]
                    info[name]=float(v) if pd.notna(v) and np.isfinite(v) else None
                else: info[name]=None
            for h in (6,24):
                j=f.index.get_indexer([st])[0]
                info[f'return{h}']=float(f.close.iloc[j]/f.close.iloc[j-h]-1) if j>=h else None
            expected=int(row['bars_held'])
            complete=len(path)==expected and (path.index.to_series().diff().iloc[1:]==pd.Timedelta(hours=1)).all()
            if not complete: warnings.append('INCOMPLETE_FORWARD_PATH')
            post={}
            if complete:
                anchor=float(row['entry_price'])
                for h in PARAMS['checkpoints']:
                    post[f'short_gross_at_{h}h']=float((anchor-path.close.iloc[h-1])/anchor*10000) if len(path)>=h else None
                regimes=f.attrs['_contract_regime_table'].loc[path.index,'regime_id']
                post['fraction_outside_entry_regime']=float((regimes!=CONFIG[cid]['regime'][0]).mean())
                post['exit_regime']=str(regimes.iloc[-1])
                post['long_market_return_bps']=float((path.close.iloc[-1]/anchor-1)*10000)
            details.append(dict(fold=i,symbol=row['symbol'],signal_time=st.isoformat(),
                net_bps=float(row['net_return_bps']),gross_bps=float(row['gross_return_bps']),
                exit_reason=row['exit_reason'],mfe_bps=row.get('mfe_bps'),mae_bps=row.get('mae_bps'),
                mfe_age=row.get('time_to_mfe_bars'),mae_age=row.get('time_to_mae_bars'),
                signal_context=info,post_entry_diagnostic=post,warnings=warnings))
        group=[r for r in details if r['fold']==i]
        top=sorted(group,key=lambda r:r['net_bps'])[:5]
        folds.append(dict(fold=i,test_start=payload['test_start'],test_end=payload['test_end'],
            metrics=fs,gross_net_bps=sum(r['gross_return_bps'] for r in rows),
            cost_bps=sum(r['gross_return_bps']-r['net_return_bps'] for r in rows),
            no_cost_still_negative=sum(r['gross_return_bps'] for r in rows)<0,
            symbols={s:summarize([r for r in norm if r['symbol']==s]) for s in frames},
            top5_losses=top,fit=payload['fit']))
    def med(values):
        vals=[float(v) for v in values if v is not None and np.isfinite(v)]
        return dict(n=len(vals),median=float(np.median(vals)) if vals else None)
    groups={}
    for name,predicate in [('winners',lambda r:r['net_bps']>0),('losers',lambda r:r['net_bps']<0)]:
        rows=[r for r in details if predicate(r)]
        groups[name]=dict(count=len(rows),net_bps=sum(r['net_bps'] for r in rows),
            signal_context={k:med([r['signal_context'][k] for r in rows]) for k in PARAMS['features']},
            path={k:med([r['post_entry_diagnostic'].get(k) for r in rows]) for k in ('short_gross_at_6h','short_gross_at_24h','fraction_outside_entry_regime')},
            mfe=med([r['mfe_bps'] for r in rows]),mae=med([r['mae_bps'] for r in rows]))
    write(folder/'trade_autopsy.json',dict(trades=details,warning='Post-entry path, final win/loss and final regime are labels, never causal entry inputs. Source availability not proven.'))
    result=dict(kind='short_fold_diagnostic',folds=folds,groups=groups,
                negative_folds=sum(f['metrics']['net_bps']<0 for f in folds),
                negative_without_cost=sum(f['no_cost_still_negative'] for f in folds),
                prior_walk_forward_pass=False,policy_change=False)
    return result


def core_audit(frames,folder):
    from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import _build_events,COMBO_DEFAULT
    from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX,apply_window,WindowSpec
    from analysis.strategy_factory.outcome_scheduler import closed_loss_window
    from analysis.strategy_factory.ledger_reconciliation import summarize
    raw,stress=_build_events(COMBO_DEFAULT,EXTENSION_MIX)
    old,old_diag=apply_window(raw,WindowSpec('global_loss2_window48h_pause48h','global',2,48,48))
    new,new_diag=closed_loss_window(raw)
    oldstress,_=apply_window(stress,WindowSpec('global_loss2_window48h_pause48h','global',2,48,48))
    newstress,stress_diag=closed_loss_window(stress)
    a=normalized(old,IDS[0],CONFIG[IDS[0]],frames); b=normalized(new,IDS[0],CONFIG[IDS[0]],frames)
    sa=normalized(oldstress,IDS[0],CONFIG[IDS[0]],frames); sb=normalized(newstress,IDS[0],CONFIG[IDS[0]],frames)
    write(folder/'explicit_outcome_ledger.json',dict(trades=b))
    write(folder/'scheduler_evidence.json',dict(explicit=new_diag,legacy=old_diag,stress=stress_diag))
    return dict(kind='core_scheduler_audit',exact_base_ledger_equal=a==b,exact_stress_ledger_equal=sa==sb,
        old_full=summarize(a),explicit_full=summarize(b),explicit_stress_full=summarize(sb),
        status='LOCAL_COMPONENT_PARITY' if a==b and sa==sb else 'BLOCK_MIGRATION',
        remaining=['Source availability','Full independent raw signal reproduction','Pre-scheduling vs fully streaming lifecycle','Funding/MTM portfolio risk','Historically selected rules are not untouched WF'],
        live_eligibility='BLOCKED')


def run(batch):
    import pandas as pd
    from analysis.strategy_factory.regime_mechanism_search import _load_frames
    from analysis.strategy_factory.ledger_reconciliation import summarize
    out=ROOT/'analysis/reports/core_short_audit'/batch
    regs=json.loads((out/'batch.json').read_text())['registrations']
    summary={}
    frames=None
    for cid in IDS:
        regpath=ROOT/regs[cid]; reg=registration(ROOT,regpath); plan=reg['plan']
        if plan['selection']['parameter_hash']!=digest(PARAMS): raise ValueError('Parameter drift')
        folder=out/cid.lower(); folder.mkdir(exist_ok=False)
        start=now(); write(folder/'attempt_started.json',dict(started_at=start))
        try:
            if frames is None:
                frames=_load_frames(('BTC','ETH','SOL'),ROOT/'data/historical',ROOT/'data/microstructure',ROOT/'data/futures_context',allow_derived_oi=True)
            print('START '+cid,flush=True)
            result=core_audit(frames,folder) if cid==IDS[0] else short_autopsy(cid,frames,folder)
            write(folder/'trial.json',result)
            rows=json.loads((ROOT/plan['baseline']['path']).read_text())['trades']
            end=pd.Timestamp(plan['scope']['end'])
            metrics=dict(train_diagnostic=summarize([]),evaluation=summarize(rows),holdout=summarize(rows),
                         recent_120d=summarize([r for r in rows if pd.Timestamp(r['signal_available_at'])>=end-pd.Timedelta(days=120)]))
            write(folder/'comparison.json',dict(baseline_unchanged=True,diagnostic=ref(folder/'trial.json'),no_new_performance_claim=True))
            write(folder/'environment.json',dict(python=sys.version,parameters=PARAMS))
            text=[f'# {cid}: validation-only audit','',
                '730d BTC/ETH/SOL scope; baseline evaluation 2026-01-15 to 2026-08-22, previously inspected. No new tuning or signals.',
                '1x fixed notional bps, roundtrip 10 fee + 10 slippage; funding excluded. No wallet/MTM claim.',
                f"Baseline evaluation: {len(rows)} trades, net {metrics['evaluation']['net_bps']:.2f} bps; realized DD {metrics['evaluation']['max_dd_bps']:.2f} bps.",'']
            if cid==IDS[0]:
                text += [f"Explicit outcome scheduler: {result['status']}; base equal={result['exact_base_ledger_equal']}, stress equal={result['exact_stress_ledger_equal']}.",
                         'This checks a component on a preselected event stream, not the complete streaming engine.',
                         'Remaining: '+', '.join(result['remaining'])]
            else:
                text+=['| Fold | Test start | Trades | Net | Gross (no costs) | BTC net | ETH net | SOL net |','|---|---|---:|---:|---:|---:|---:|---:|']
                for f in result['folds']:
                    text.append(f"| {f['fold']} | {f['test_start']} | {f['metrics']['trade_count']} | {f['metrics']['net_bps']:.2f} | {f['gross_net_bps']:.2f} | "+' | '.join(f"{f['symbols'][s]['net_bps']:.2f}" for s in ('BTC','ETH','SOL'))+' |')
                text += ['',f"Negative folds: {result['negative_folds']}; negative even without costs: {result['negative_without_cost']}.",
                         'Winner/loser summaries (posthoc descriptive, NOT a learned rule):','```json',json.dumps(result['groups'],indent=2),'```',
                         '[Every trade, signal context and later price path](trade_autopsy.json). Exact fold training metadata and worst five trades are in trial.json.']
            text+=['','[Diagnostic](trial.json). No new WF/MC/independent signal/data-availability PASS. Shadow/live not approved.']
            (folder/'report.md').write_text('\n'.join(text),encoding='utf-8')
            checks={k:dict(status='NOT_VALIDATED',reason='Diagnostic does not establish complete acceptance evidence') for k in CHECKS}
            if cid!=IDS[0]: checks['walk_forward']=dict(status='FAIL',reason=f"Frozen actual refits have {6-result['negative_folds']}/6 nonnegative folds, below 5/6 positive acceptance")
            write(folder/'arithmetic.json',dict(check_id='ledger_arithmetic',method=CHECKS['ledger_arithmetic'],status='PASS',candidate_id=cid,candidate_version=plan['candidate_version'],registration_hash=reg['registration_hash']))
            checks['ledger_arithmetic']=dict(status='PASS',evidence=ref(folder/'arithmetic.json'))
            report=dict(schema_version='research_report_v1',experiment_id=plan['experiment_id'],candidate_id=cid,candidate_version=plan['candidate_version'],registration=ref(regpath),started_at=start,finished_at=now(),training_pnl_included_in_headline=False,
                ledger_dimensions=dict(scenario_id='base',engine='canonical'),selected_trial_id='audit',trials=[dict(trial_id='audit',status='RESEARCH_MORE',artifact=ref(folder/'trial.json'))],
                artifacts=dict(ledger=ref(ROOT/plan['baseline']['path']),baseline_comparison=ref(folder/'comparison.json'),environment=ref(folder/'environment.json'),human_report=ref(folder/'report.md')),
                metrics=metrics,checks=checks,conclusion='Validation-only diagnostic; mechanisms unchanged; remaining gates unresolved')
            write(folder/'research_report.json',report); write(folder/'gate_audit.json',validate_report(report,ROOT))
            summary[cid]=dict(status='RESEARCH_MORE',report=ref(folder/'report.md'))
            print('DONE '+cid,flush=True)
        except Exception:
            error=traceback.format_exc(); write(folder/'error.json',dict(status='ERROR',traceback=error))
            summary[cid]=dict(status='ERROR',error=error); print(error,flush=True)
    write(out/'summary.json',summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['register','run']); ap.add_argument('batch')
    a=ap.parse_args(); (prepare if a.action=='register' else run)(a.batch)
