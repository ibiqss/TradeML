"""The only authoritative runner for new mechanism-only proposals.

The proposal cannot choose imports, executables, data, costs, split, gates or
report fields. Failures consume the campaign budget and are durably journaled.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.ledger_reconciliation import summarize
from . import store
from .contracts import validate, feature_names
from .data import load
from .signals import build_features,fit_thresholds,generate,prefix_audit,HOUR
from .evaluate import replay,bt_parity,with_funding,joint_path,block_bootstrap,controls,overlap


def metric(rows):
    result=summarize(rows)
    loss=result["gross_loser_bps"]
    result["profit_factor"]=result["gross_winner_bps"]/-loss if loss else None
    return result


def blueprint(proposal):
    return dict(candidate_id="MECH_LONG_"+proposal["proposal_id"].upper(),market_mechanism=proposal["hypothesis"],
                setup=proposal["setup"],trigger=proposal["trigger"],confirmation=proposal["confirmation"],invalidation=proposal["invalidation"],
                exit_model=dict(type="raw_fixed_horizon",horizon_bars=proposal["horizon_bars"],stop="not part of this raw-alpha contract"),
                risk_model="1x fixed notional research; no compounding/leverage or live permission",
                validation_gates="maintainer-owned mechanism campaign; cannot be set by proposal")


def register(campaign,proposal,folder,root):
    policy=campaign["policy"];cid=blueprint(proposal)["candidate_id"]
    start=pd.Timestamp(policy["start"]);end=pd.Timestamp(policy["end"]);split=start+(end-start)*.7
    snapshot=store.write(folder/"proposal.json",proposal)
    bp=store.write(folder/"blueprint.json",blueprint(proposal))
    prof=dict(horizon_bars=proposal["horizon_bars"],entry="N+1 open",exit="entry+H-1 close",costs=policy["cost_scenarios"])
    profile_path=store.write(folder/"execution.json",prof)
    plan=dict(schema_version="research_plan_v1",experiment_id=f"mp_{gov.digest([campaign['seal_hash'],proposal])[:24]}",
              candidate_id=cid,candidate_version="mechanism_pipeline_v1",question=proposal["hypothesis"],hypothesis=proposal["expected_path"],falsification=proposal["falsification"],
              change_scope=["mechanism"],baseline=campaign["baseline"],blueprint=store.ref(root,bp),
              inputs=[dict(store.ref(root,snapshot),role="code"),dict(campaign["archive"],role="code"),dict(store.ref(root,profile_path),role="execution"),dict(campaign["catalog"],role="catalog")]+
                     [dict(path=r["path"],sha256=r["sha256"],role="data" if r["kind"]=="ohlcv" else "context") for r in campaign["inputs"]],
              scope=dict(symbols=policy["symbols"],regimes=[proposal["regime"]],timeframe="1h",start=start.isoformat(),end=end.isoformat()),
              split=dict(train_end=split.isoformat(),evaluation_start=split.isoformat(),holdout_start=split.isoformat(),purge_bars=proposal["horizon_bars"]+1,embargo_bars=0,holdout_previously_seen=True),
              execution=dict(profile_id="mechanism_raw_fixed_horizon_v1",profile_hash=gov.digest(prof),max_label_horizon_bars=proposal["horizon_bars"],entry_latency_bars=0,
                             fee_model="fixed conservative 10bps roundtrip",slippage_model="scenario floor; not calibrated live fill",funding_model="historical signed settlement",
                             return_basis="unlevered_fixed_notional_bps"),
              selection=dict(objective="single frozen mechanism; no automatic parameter optimization",threshold_source="train_only",max_trials=1,parameter_hash=gov.digest(proposal)),seed=policy["seed"],
              mechanism_pipeline=dict(campaign_id=policy["campaign_id"],proposal_id=proposal["proposal_id"],seal_hash=campaign["seal_hash"]))
    store.write(folder/"plan.json",plan)
    reg_path=gov.register(plan,root)
    return plan,reg_path


def execute(campaign,proposal,raw,rates,coverage,policy,log):
    """Pure evaluation entry for regression fixtures; CLI inputs remain sealed."""
    start=pd.Timestamp(policy["start"]);end=pd.Timestamp(policy["end"]);split=start+(end-start)*.7
    h=proposal["horizon_bars"];features=build_features(raw)
    required=sorted(feature_names(proposal)); data_ok=True
    measured={}
    for symbol,frame in features.items():
        sample=frame.loc[start:end]
        fraction=float(sample[required].notna().all(axis=1).mean())
        measured[symbol]=dict(required_feature_fraction=fraction,required_features=required,**coverage.get(symbol,{}))
        data_ok &= fraction>=policy["minimum_feature_coverage"]
    if not data_ok:raise ValueError("NON_COMPARABLE: required feature coverage below locked minimum: "+json.dumps(measured))
    log("CALIBRATION_START",dict(cutoff=split.isoformat()))
    fitted=fit_thresholds(proposal,features,start,split,h);signals=generate(proposal,features,fitted)
    train=replay(features,signals,h,begin=start,end=split)
    base=replay(features,signals,h,begin=split,end=end)
    log("PRIMARY_REPLAY",dict(train=len(train),evaluation=len(base)))
    # No trial is selected from the holdout; it is always labeled inspected.
    realistic=with_funding(base,rates,raw,policy["cost_scenarios"]["S1"])
    train=with_funding(train,rates,raw,policy["cost_scenarios"]["S1"])
    causality=prefix_audit(raw,proposal,fitted,[split,split+(end-split)/2])
    parity=bt_parity(features,signals,h,split,end,base)
    log("ENGINE_PARITY",dict(status=parity["status"]))
    # Each fold separately calibrates from past data, generates signals and
    # resimulates. Never partition a precomputed trade list and call it refit.
    initial=start+(split-start)*.6
    boundaries=pd.date_range(initial.floor("h"),split,periods=7)
    wf=[]
    for i in range(6):
        a,b=boundaries[i].floor("h"),boundaries[i+1].floor("h")
        trained=fit_thresholds(proposal,features,start,a,h)
        fold_signals=generate(proposal,features,trained)
        rows=with_funding(replay(features,fold_signals,h,begin=a,end=b),rates,raw,policy["cost_scenarios"]["S1"])
        wf.append(dict(fold=i,train_cutoff=a.isoformat(),test_end=b.isoformat(),calibration=trained,metrics=metric(rows)))
        log("FOLD_COMPLETE",dict(fold=i,trades=len(rows)))
    stress={}
    for name,cost in policy["cost_scenarios"].items():
        if name=="S0":
            rows=[dict(r,net_return_bps=r["gross_return_bps"],fee_bps=0,slippage_bps=0,funding_pnl_bps=0) for r in base]
        else:rows=with_funding(base,rates,raw,cost)
        stress[name]=metric(rows)
    path=joint_path(realistic,features,split,end)
    monte=block_bootstrap(path,policy["bootstrap_runs"],policy["seed"])
    log("MONTE_CARLO",dict(status=monte["status"]))
    timing=controls(features,signals,proposal,fitted,split,end,policy)
    evaluation=metric(realistic)
    recent=[r for r in realistic if pd.Timestamp(r["signal_available_at"])>=end-pd.Timedelta(days=120)]
    raw_gates=dict(positive_evaluation=evaluation["net_bps"]>0,
                   minimum_trades=len(realistic)>=policy["minimum_evaluation_trades"],
                   profit_factor=evaluation["gross_winner_bps"]>=policy["minimum_pf"]*-evaluation["gross_loser_bps"] and evaluation["gross_winner_bps"]>0,
                   recent_positive=sum(r["net_return_bps"] for r in recent)>0,
                   walk_forward=sum(f["metrics"]["net_bps"]>0 for f in wf)>=5,
                   monte_carlo=monte["status"]=="PASS",timing_controls=timing["status"]=="PASS",
                   cost_stress=all(stress[s]["net_bps"]>0 for s in ("S1","S2","S3")),
                   causality=causality["status"]=="PASS",data_coverage=data_ok,external_engine=parity["status"]=="PASS")
    return dict(train=train,ledger=realistic,metrics=dict(train_diagnostic=metric(train),evaluation=evaluation,holdout=evaluation,recent_120d=metric(recent)),
                fit=fitted,coverage=measured,causality=causality,engine_parity=parity,walk_forward=wf,monte_carlo=monte,
                timing=timing,cost_stress=stress,gates=raw_gates,
                status="RAW_RESEARCH_SURVIVOR" if all(raw_gates.values()) else "RESEARCH_MORE",
                limitations=["Inspected holdout, not fresh OOS confirmation", "Fixed cost floors are not orderbook-calibrated capacity estimates",
                             "Raw MAX_TIME research, no leverage/stop profile", "MC is joint raw bps path, not compounding portfolio",
                             "Publication latency of historical hourly aggregates unmeasured", "Calibration is declarative rule quantiles, not a supervised ranker"])


def report(campaign,proposal,plan,reg_path,folder,result,started,root):
    cid=plan["candidate_id"];reg=gov.read(reg_path)
    evidence_path=store.write(folder/"evaluation.json",result)
    rows=[]
    for source in result.get("train",[])+result.get("ledger",[]):
        r=dict(source);r.update(candidate_id=cid,candidate_version=plan["candidate_version"],timeframe="1h",regime=proposal["regime"],
                                trade_id=f"{cid}:{r['symbol']}:{r['signal_time']}",scenario_id="S1",engine="canonical")
        rows.append(r)
    ledger=folder/"ledger.parquet";pd.DataFrame(rows).to_parquet(ledger,index=False)
    baseline=pd.read_parquet(gov.reference(root,campaign["baseline"])).to_dict("records")
    comparison=store.write(folder/"baseline_comparison.json",overlap(result.get("ledger",[]),baseline))
    environment=store.write(folder/"environment.json",dict(python=sys.version,campaign_seal=campaign["seal_hash"],code=campaign["archive"],
                                                            authority="central runner; not proposal-authored evidence"))
    empty=metric([])
    metrics=result.get("metrics",{k:dict(empty) for k in ("train_diagnostic","evaluation","holdout","recent_120d")})
    lines=[f"# {cid}","",f"Durum: **{result.get('status','ERROR')}**. Araştırma-only; shadow/live izni yok.","",
           f"Mekanizma: {proposal['hypothesis']}","",f"Rejim: {proposal['regime']}; BTC/ETH/SOL; tarih: {plan['scope']['start']} → {plan['scope']['end']}","",
           "| Pencere | İşlem | Net bps | PF | Kazanç bps | Kayıp bps | DD bps |","|---|---:|---:|---:|---:|---:|---:|"]
    for name,m in metrics.items():lines.append(f"| {name} | {m['trade_count']} | {m['net_bps']:.2f} | {m.get('profit_factor')} | {m['gross_winner_bps']:.2f} | {m['gross_loser_bps']:.2f} | {m['max_dd_bps']:.2f} |")
    lines += ["", "Training diagnostic kazanç başlık performansı değildir. Holdout daha önce incelenmiştir. Birimler: 1x giriş-notional bps toplamı; cüzdan/bileşik ROI değil.","",
              "## Sistem tarafından hesaplanan kontroller",""]
    for key,value in result.get("gates",{}).items():lines.append(f"- {key}: {'PASS' if value else 'FAIL'}")
    if "error" in result:lines += ["",f"Hata: {result['error']}"]
    lines += ["", "## Sınırlar",""]+[f"- {s}" for s in result.get("limitations",[])]+["", "[Tüm kanıtlar](evaluation.json) · [Core overlap](baseline_comparison.json) · [Makine raporu](research_report.json)",""]
    human=folder/"README.md";human.write_text("\n".join(lines),encoding="utf-8")
    checks={k:dict(status="NOT_VALIDATED",reason="Not produced by this raw research lane; no inherited PASS") for k in gov.CHECKS}
    # Scope-specific computed evidence; a producer cannot inject this via JSON.
    mappings={"causality":"causality","data_coverage":"data_coverage","walk_forward":"walk_forward","timing_controls":"timing_controls","cost_stress":"cost_stress"}
    for name,key in mappings.items():
        if key not in result.get("gates",{}):continue
        passed=result["gates"][key]
        checks[name] = (
            dict(status="NOT_VALIDATED", reason="Raw mechanism boolean is diagnostic; method-specific registered evidence was not produced.")
            if passed
            else dict(status="FAIL", reason="Computed central gate failed; see evaluation.json")
        )
    if "error" not in result:
        checks["ledger_arithmetic"] = dict(
            status="NOT_VALIDATED",
            reason="Raw mechanism ledger was emitted, but independent price/cost reconciliation evidence was not produced.",
        )
    checks["monte_carlo"]=dict(status="NOT_VALIDATED",reason="Raw joint fixed-notional block bootstrap is calculated; leveraged wallet path bootstrap is a separate risk stage, not interchangeable")
    checks["independent_signal"]=dict(status="NOT_VALIDATED",reason="Backtrader independently executes the full position strategy; feature equations are shared intentionally")
    checks["portfolio_risk"]=dict(status="NOT_VALIDATED",reason="No chosen risk/leverage/stop profile; Core overlap is reported, not claimed as marginal wallet alpha")
    value=dict(schema_version="research_report_v1",experiment_id=plan["experiment_id"],candidate_id=cid,candidate_version=plan["candidate_version"],registration=store.ref(root,reg_path),
               started_at=started,finished_at=store.now(),training_pnl_included_in_headline=False,conclusion=f"{result.get('status','ERROR')}; no untouched holdout or portfolio/live acceptance",
               trials=[dict(trial_id=proposal["proposal_id"],status="ERROR" if "error" in result else "RESEARCH_MORE",artifact=store.ref(root,evidence_path))],selected_trial_id=proposal["proposal_id"],
               artifacts=dict(ledger=store.ref(root,ledger),baseline_comparison=store.ref(root,comparison),environment=store.ref(root,environment),human_report=store.ref(root,human)),
               metrics=metrics,checks=checks,ledger_dimensions=dict(engine="canonical",scenario_id="S1"),
               mechanism_pipeline=dict(campaign_id=campaign["policy"]["campaign_id"],proposal_id=proposal["proposal_id"],seal_hash=campaign["seal_hash"]),
               shadow_permission=False,live_eligibility="BLOCKED")
    path=store.write(folder/"research_report.json",value)
    audit=gov.validate_report(value,root);store.write(folder/"report_contract.json",audit)
    store.write(folder/"manifest.json",dict(files=[store.ref(root,p) for p in sorted(folder.iterdir()) if p.is_file()],authority="mechanism_pipeline_v1"))
    return path


def run(campaign_id,proposal_path,root=store.ROOT):
    campaign=store.load_campaign(campaign_id,root)
    proposal=gov.read(proposal_path);validate(proposal,campaign["policy"])
    # This raw mechanism runner still emits v1 registrations and reports. A
    # fresh proposal must not consume campaign budget only to fail at the
    # read-only registration boundary. Existing registered historical runs
    # remain diagnostic; full v2 strategy migration is a maintainer change.
    experiment_id=f"mp_{gov.digest([campaign['seal_hash'],proposal])[:24]}"
    legacy_registration=Path(root)/gov.STORE/experiment_id/"registration.json"
    if not legacy_registration.is_file():
        raise ValueError(
            "CAPABILITY_REQUIRED: mechanism_pipeline_v1 cannot register a new "
            "authoritative trial; migrate the executable strategy to v2"
        )
    folder=store.claim(campaign,proposal,root);folder.mkdir(parents=True,exist_ok=False)
    identity=proposal["proposal_id"];started=store.now();reg_path=None
    try:
        plan,reg_path=register(campaign,proposal,folder,root)
        started=store.now()
        def log(kind,payload):
            store.event(campaign_id,identity,kind,payload,root)
            print(kind,json.dumps(payload),flush=True)
        raw,rates,coverage=load(campaign,root)
        result=execute(campaign,proposal,raw,rates,coverage,campaign["policy"],log)
        store.load_campaign(campaign_id,root)  # reject mid-run source/code changes
        path=report(campaign,proposal,plan,reg_path,folder,result,started,root)
        store.finish(campaign_id,identity,"COMPLETE",dict(report=store.ref(root,path),status=result["status"]),root)
        return path
    except BaseException as exc:
        state="INTERRUPTED" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else "ERROR"
        result=dict(status=state,error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
        try:
            if reg_path is not None and not (folder/"evaluation.json").exists():
                path=report(campaign,proposal,plan,reg_path,folder,result,started,root)
                result["report"]=store.ref(root,path)
            else:store.write(folder/"error.json",result)
        finally:store.finish(campaign_id,identity,state,dict(error=result["error"],folder=folder.relative_to(root).as_posix()),root)
        raise


def verify_authority(report_value,root=store.ROOT):
    """Reject hand-written reports or changed output, including at packaging boundary."""
    authority=report_value.get("mechanism_pipeline")
    if not authority:raise ValueError("mechanism pipeline receipt required")
    campaign=store.load_campaign(authority["campaign_id"],root,verify=False)
    if campaign["seal_hash"]!=authority["seal_hash"]:raise ValueError("campaign mismatch")
    matches=[r for r in store.status(authority["campaign_id"],root) if r["id"]==authority["proposal_id"]]
    if len(matches)!=1 or matches[0]["status"]!="COMPLETE":raise ValueError("central trial did not complete")
    receipt=json.loads(matches[0]["result"])
    expected=gov.read(gov.reference(root,receipt["report"]))
    if gov.digest(expected)!=gov.digest(report_value):raise ValueError("report differs from central trial receipt")
    return dict(status="CENTRAL_RUNNER_RECEIPT_PASS",scientific_acceptance=False,shadow_permission=False)
