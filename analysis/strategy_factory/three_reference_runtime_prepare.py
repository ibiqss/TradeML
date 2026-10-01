"""Registered exact-reference preparation; no search or observation approval.

Exports separately identified historical and production rankers, compares the
inference equations and runs the fixed next-open external engine. Risk/stress
acceptance is deliberately not manufactured by this preparation stage.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import joblib
from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.three_reference_strategy_backtrader import (
    ROOT, IDS, SYMBOLS, START, SPLIT, END, summarize, ref, now, source_recipe,
    LONG_SOURCE, LONG_GATES, LONG_BASELINE, SHORT_SOURCE)
from analysis.strategy_factory.backtrader_reference_strategy import run_engine
from live_trading.strategies.three_reference import long_setup, short_features
from live_trading.core.frozen_model import load_frozen_model, predict_frozen


def write(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False, default=str)
    return path


def register_stage(out):
    from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix
    recipes = source_recipe()
    original = gov.read(LONG_SOURCE)["results"][0]["mechanism_research"]["choices"]
    recipes[IDS[0]] = dict(choices={s:{k:original[s][k] for k in ("base_config","rule")} for s in SYMBOLS},
        gates=[{k:g[k] for k in ("scope","mode","conditions")} for g in gov.read(LONG_GATES)["results"][0]["gates"]],
        extensions=_extension_mix("SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96"))
    recipe_path = write(out/"recipes.json", recipes)
    code = [ref(p,"code") for folder in ("analysis","data","live_trading") for p in sorted((ROOT/folder).rglob("*.py"))]
    sources = []
    for symbol in SYMBOLS:
        for folder,suffix in (("historical","1h"),("microstructure","aggtrades_1h"),
                ("futures_context","metrics_5m"),("futures_context","open_interest_1h"),("futures_context","funding")):
            path = ROOT/"data"/folder/f"{symbol}USDT_{suffix}.parquet"
            if path.exists():
                sources.append(ref(path,"data" if folder=="historical" else "context"))
    inventory = write(out/"source_inventory.json",dict(code=code,data=sources))
    plans, registrations = {}, {}
    for i,candidate in enumerate(IDS):
        directory = out/candidate.lower()
        directory.mkdir()
        recipe = write(directory/"recipe.json",recipes[candidate])
        profile = ExecutionProfile(profile_id="three_reference_next_open_prepare_v1_"+str(i), timeframe="1h",
            horizon_bars=48 if i==0 else 96,entry_latency_bars=4 if i==0 else 0).to_dict()
        profile_path = write(directory/"execution_profile.json",profile)
        blueprint = write(directory/"blueprint.json",dict(candidate_id=candidate,
            market_mechanism="Existing frozen structure/context LONG" if i==0 else "Existing frozen per-symbol H96 SHORT ranker",
            setup=dict(recipe=ref(recipe)),trigger="Closed-bar frozen setup",confirmation="Frozen recipe conditions and valid input context",
            invalidation="Missing data, occupied lifecycle, realized LONG pause",
            exit_model="Closed H48/H96 checkpoint then next open; frozen BTC/SOL extension" if i==0 else "H96 then next open",
            risk_model="Fixed unit diagnostic, fixed 20bps; not wallet economics",
            validation_gates="Preparation only, no scientific/economic/shadow approval"))
        plan = dict(schema_version="research_plan_v1",experiment_id=out.name+"_"+str(i),candidate_id=candidate,
            candidate_version="three_reference_runtime_prepare_v1",
            question="Can the fixed recipe be exported for inference and executed with explicit next-open clocks?",
            hypothesis="Purged frozen inference and executable lifecycle can be reproduced without changing mechanisms.",
            falsification="Feature/score mismatch, invalid chronology, missing bars, artifact hash drift or engine errors.",
            change_scope=["validation"],baseline=ref(LONG_BASELINE if i==0 else SHORT_SOURCE),blueprint=ref(blueprint),
            inputs=sources+code+[ref(recipe_path,"context"),ref(inventory,"code"),ref(profile_path,"execution"),
                                   ref(ROOT/"analysis/reports/strategy_surface_20260903.json","catalog")],
            scope=dict(symbols=list(SYMBOLS),regimes=["SIDEWAYS_LOWVOL","TRANSITION"] if i==0 else [recipes[candidate]["regime"]],
                       timeframe="1h",start=START.isoformat(),end=END.isoformat()),
            split=dict(train_end=SPLIT.isoformat(),evaluation_start=SPLIT.isoformat(),holdout_start=SPLIT.isoformat(),
                       purge_bars=101 if i==0 else 97,embargo_bars=1,holdout_previously_seen=True),
            execution=dict(profile_id=profile["profile_id"],profile_hash=gov.digest(profile),max_label_horizon_bars=96,
                entry_latency_bars=4 if i==0 else 0,fee_model="fixed_raw_10bps_roundtrip",slippage_model="fixed_raw_10bps_roundtrip",
                funding_model="excluded_from_raw_diagnostic",return_basis="unlevered_fixed_notional_bps"),
            selection=dict(objective="fixed preparation, no PnL selection; historical and production fit are predetermined",threshold_source="train_only",
                max_trials=1,parameter_hash=gov.digest(recipes[candidate])),seed=20260901)
        write(directory/"plan.json",plan)
        registrations[candidate] = gov.register(plan)
        plans[candidate] = plan
        print("REGISTERED",candidate,flush=True)
    return recipes,plans,registrations,code+sources


def export_model(directory, candidate, symbol, purpose, model, medians, x, train, scores, quantile, cutoff, available):
    stem = symbol+"_"+purpose
    path = directory/(stem+".joblib")
    if path.exists():
        raise ValueError("immutable model exists")
    joblib.dump(model,path)
    schema_hash = gov.digest(dict(columns=list(x.columns),equations=ref(ROOT/"live_trading/strategies/three_reference.py")))
    meta = dict(schema_version="frozen_ranker_v1",candidate_id=candidate,candidate_version="three_reference_runtime_prepare_v1",
        symbol=symbol,feature_schema_hash=schema_hash,feature_columns=list(x.columns),training_medians=medians,
        model_purpose=purpose,fit_cutoff=cutoff.isoformat(),max_training_label_available_at=(x.index[train].max()+pd.Timedelta(hours=97)).isoformat(),
        inference_start=available.isoformat(),model_available_at=available.isoformat(),threshold=float(scores.loc[train].quantile(quantile)),
        threshold_source="purged_training_only",sklearn_version=version("scikit-learn"),live_execution_enabled=False,
        model_artifact=dict(path=path.name,sha256=gov.file_hash(path)))
    metadata = write(directory/(stem+".json"),meta)
    reference = dict(path=metadata.name,sha256=gov.file_hash(metadata))
    loaded,verified = load_frozen_model(directory,reference,candidate_id=candidate,candidate_version=meta["candidate_version"],
        symbol=symbol,feature_schema_hash=schema_hash,decision_at=available.isoformat())
    reproduced,_ = predict_frozen(loaded,verified,x)
    np.testing.assert_allclose(reproduced,scores.to_numpy(),rtol=1e-12,atol=1e-10)
    return reference,meta


def prepare(candidate,raw,recipe,directory):
    frames,model_refs,audit = {},{},{}
    if candidate==IDS[0]:
        from analysis.strategy_factory.three_reference_strategy_backtrader import prepare_long
        expected = prepare_long(raw)
        for symbol,frame in raw.items():
            signal=long_setup(frame,symbol,recipe)
            frame_out=frame[["open","high","low","close","volume"]].copy()
            frame_out.attrs={}
            frame_out["setup"]=signal.astype(float)
            frame_out["oi6"],frame_out["shock"]=frame["oi_pct_6"],frame["shock_ratio"]
            frames[symbol]=frame_out.loc[START:END]
            np.testing.assert_array_equal(frames[symbol]["setup"],expected[symbol]["setup"])
        config=dict(side="LONG",delay=4,horizon=48,extensions=recipe["extensions"],loss_pause=True,legacy_reservations=False)
    else:
        from analysis.strategy_factory.short_70k_causal_ranker import _prep,_features,_target,_train_model,classify_regimes
        for symbol,source in raw.items():
            frame=_prep(source,symbol)
            regime=classify_regimes(frame,timeframe="1h")["regime_id"].eq(recipe["regime"])
            x=short_features(frame); pd.testing.assert_frame_equal(x,_features(frame))
            y=_target(frame,96)
            # One additional embargo bar; labels must be known strictly before cutoff.
            base=regime & (frame.index>=START) & y.notna()
            train=base & (frame.index+pd.Timedelta(hours=98)<SPLIT)
            model,scores,medians=_train_model(x,y,train)
            quantile=recipe["selected_by_symbol"][symbol]["quantile"]
            hist_ref,hist_meta=export_model(directory,candidate,symbol,"historical_replay",model,medians,x,train,scores,quantile,SPLIT,SPLIT)
            signal=regime & (scores>=hist_meta["threshold"]) & (frame.index>=SPLIT) & (frame.index<END)
            frame_out=frame[["open","high","low","close","volume"]].copy();frame_out.attrs={}
            frame_out["setup"]=signal.astype(float);frame_out["oi6"],frame_out["shock"]=0.,0.
            frames[symbol]=frame_out.loc[START:END]
            production_train=base & (frame.index+pd.Timedelta(hours=98)<END)
            prod,prod_scores,prod_medians=_train_model(x,y,production_train)
            available=pd.Timestamp(datetime.now(timezone.utc))
            prod_ref,prod_meta=export_model(directory,candidate,symbol,"production",prod,prod_medians,x,production_train,prod_scores,quantile,END,available)
            model_refs[symbol]=dict(historical=hist_ref,production=prod_ref)
            audit[symbol]=dict(historical_train_rows=int(train.sum()),production_train_rows=int(production_train.sum()),
                historical_threshold=hist_meta["threshold"],production_threshold=prod_meta["threshold"],
                production_has_no_forward_performance_claim=True)
            print("MODEL_EXPORTED",candidate,symbol,flush=True)
        config=dict(side="SHORT",delay=0,horizon=96)
    for symbol,frame in frames.items():
        frame.to_parquet(directory/(symbol+"_engine_inputs.parquet"))
    result=run_engine(frames,exit_mode="next_open",**config)
    result.update(model_artifacts=model_refs,model_audit=audit,production_observation_allowed=False)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run-id",required=True);args=parser.parse_args()
    if not args.run_id.replace("_","").isalnum():raise ValueError("invalid run ID")
    out=ROOT/"analysis/reports"/args.run_id;out.mkdir(exist_ok=False)
    recipes,plans,registrations,inventory=register_stage(out)
    started=now()
    environment=write(out/"environment.json",dict(python=sys.version,sklearn=version("scikit-learn"),backtrader=version("backtrader"),started_at=started))
    from analysis.strategy_factory.regime_mechanism_search import _load_frames
    print("LOAD_HISTORICAL",flush=True)
    raw=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True)
    summary=[]
    for candidate in IDS:
        directory=out/candidate.lower(); print("PREPARE",candidate,flush=True)
        try:
            result=prepare(candidate,raw,recipes[candidate],directory);status="RESEARCH_MORE"
        except Exception as exc:
            result=dict(error=str(exc),traceback=traceback.format_exc(),trades=[]);status="ERROR"
        result_path=write(directory/"preparation.json",result)
        rows=result["trades"];ledger=directory/"trades.parquet";pd.DataFrame(rows).to_parquet(ledger,index=False)
        windows=dict(train_diagnostic=[r for r in rows if pd.Timestamp(r["signal_time"])<SPLIT],
            evaluation=[r for r in rows if pd.Timestamp(r["signal_time"])>=SPLIT],
            holdout=[r for r in rows if pd.Timestamp(r["signal_time"])>=SPLIT],
            recent_120d=[r for r in rows if pd.Timestamp(r["signal_time"])>=END-pd.Timedelta(days=120)])
        metrics={name:summarize(items) for name,items in windows.items()}
        comparison=write(directory/"baseline_comparison.json",dict(status="NOT_VALIDATED",reason="Changed explicit executable scheduler/purged fit; old totals are not inherited",baseline=plans[candidate]["baseline"]))
        human=directory/"README.md"
        human.write_text(f"# {candidate}\n\nPreparation: {status}. Raw fixed-cost, non-compounded diagnostic only.\n\n"
            +json.dumps(metrics,indent=2)+"\n\nInspected evaluation is not untouched holdout. Production refit has no forward performance yet. Risk/stress/WF/MC and shadow acceptance remain unvalidated.\n",encoding="utf-8")
        report=dict(schema_version="research_report_v1",experiment_id=plans[candidate]["experiment_id"],candidate_id=candidate,
            candidate_version=plans[candidate]["candidate_version"],registration=ref(registrations[candidate]),started_at=started,finished_at=now(),
            training_pnl_included_in_headline=False,selected_trial_id="fixed_preparation",
            trials=[dict(trial_id="fixed_preparation",status=status,artifact=ref(result_path))],
            artifacts=dict(ledger=ref(ledger),baseline_comparison=ref(comparison),environment=ref(environment),human_report=ref(human)),metrics=metrics,
            checks={k:dict(status="NOT_VALIDATED",reason="Preparation evidence only; full acceptance audit still required") for k in gov.CHECKS},
            conclusion="Exact inference/export and next-open diagnostic preparation. No risk profile selection, scientific acceptance or shadow activation.")
        report_path=write(directory/"research_report.json",report)
        audit=gov.validate_report(report);write(directory/"report_contract.json",audit)
        summary.append(dict(candidate_id=candidate,status=status,evaluation=metrics["evaluation"],error=result.get("error"),report=ref(report_path)))
        print("RESULT",candidate,status,metrics["evaluation"],result.get("error"),flush=True)
    drift=[r["path"] for r in inventory if gov.file_hash(ROOT/r["path"])!=r["sha256"]]
    write(out/"summary.json",dict(results=summary,source_drift=drift,shadow_started=False,live_execution_enabled=False))
    print("PREPARATION_COMPLETE",out,flush=True)


if __name__=="__main__":main()
