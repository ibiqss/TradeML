"""Build/verify an immutable, NON-RUNNABLE three-reference staging package.

This is not a shadow bundle producer and never grants observation permission.
It allows dependency/model import and memory validation without activation.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile
import time

IDS=("LONG_FROZEN_CORE_69K","SHORT_CAUSAL_RANKER_SIDEWAYS_H96","SHORT_CAUSAL_RANKER_TRANSITION_H96")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output):
    from deploy.deploy import iter_deploy_files, ROOT
    source=ROOT/"analysis/reports/three_reference_runtime_prepare_20260908_v1"
    output.mkdir(parents=True,exist_ok=False)
    manifest=dict(schema_version="three_reference_staging_v1",release_id=output.name,
                  live_execution_enabled=False,activation_enabled=False,installation_status="LOCAL_STAGING_ONLY",
                  source_preparation_run=source.name,files=[],candidates=[],
                  deferred_by_user=["new 5m stop research and selection"],
                  remaining=["collector-to-feature integration and shared-wallet acceptance", "risk S0-S4 acceptance (no new stop selected)",
                             "model-refit walk-forward and policy-replay bootstrap", "governed observation bundles",
                             "final runtime acceptance"])
    files={p.relative_to(ROOT).as_posix():p for p in iter_deploy_files()}
    files["deploy/reference_stage.py"]=Path(__file__)
    for candidate in IDS:
        folder=source/candidate.lower()
        refs=[folder/"recipe.json"]
        if candidate!=IDS[0]:
            refs += [folder/(s+"_production"+suffix) for s in ("BTC","ETH","SOL") for suffix in (".json",".joblib")]
        records=[]
        for path in refs:
            target="reference_artifacts/"+candidate.lower()+"/"+path.name
            files[target]=path
            records.append(dict(path=target,sha256=digest(path)))
        manifest["candidates"].append(dict(candidate_id=candidate,candidate_version="three_reference_runtime_prepare_v1",
            contract_status="INCOMPLETE",scientific_status="NOT_VALIDATED",economic_status="NON_COMPARABLE",
            observation_eligibility="BLOCKED",artifacts=records))
    requirements="\n".join(["numpy==2.5.3","scipy==1.18.1","pandas==3.0.5","scikit-learn==1.9.0",
        "joblib==1.6.0","threadpoolctl==3.6.0","PyYAML>=6.0","pyarrow>=14.0","ccxt>=4.0",
        "aiohttp>=3.9","websockets>=12.0","python-dotenv>=1.0","requests>=2.31","python-binance>=1.0.17"])+"\n"
    requirement_file=output/"requirements-reference.txt"
    with requirement_file.open("x",encoding="utf-8") as handle:
        handle.write(requirements)
    files["deploy/requirements-reference.txt"]=requirement_file
    for path,source_path in sorted(files.items()):
        if Path(path).name==".env" or source_path.is_symlink():
            raise ValueError("secret/symlink forbidden in staging")
        manifest["files"].append(dict(path=path,sha256=digest(source_path),size=source_path.stat().st_size))
    manifest_file=output/"staging_manifest.json"
    with manifest_file.open("x",encoding="utf-8") as handle:
        json.dump(manifest,handle,indent=2)
    archive=output/"release.tar.gz"
    with tarfile.open(archive,"x:gz") as bundle:
        for path,source_path in sorted(files.items()):
            bundle.add(source_path,arcname=path,recursive=False)
        bundle.add(manifest_file,arcname="staging_manifest.json",recursive=False)
    print(json.dumps(dict(archive=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,
                          files=len(files),status="STAGED_BLOCKED_NOT_A_SHADOW_BUNDLE")))


def verify(root, *, expected_manifest_sha256):
    import resource
    if not expected_manifest_sha256 or digest(root/"staging_manifest.json")!=expected_manifest_sha256:
        raise ValueError("external staging manifest hash mismatch")
    manifest=json.loads((root/"staging_manifest.json").read_text())
    if manifest["schema_version"]!="three_reference_staging_v1" or manifest["activation_enabled"] is not False or manifest["live_execution_enabled"] is not False:
        raise ValueError("staging activation forbidden")
    if {x["candidate_id"] for x in manifest["candidates"]}!=set(IDS) or len(manifest["candidates"])!=3:
        raise ValueError("staging roster mismatch")
    for record in manifest["files"]:
        lexical=root/record["path"]
        path=lexical.resolve()
        if (not path.is_relative_to(root.resolve()) or any(p.is_symlink() for p in (lexical,*lexical.parents))
                or digest(path)!=record["sha256"]):
            raise ValueError("staging integrity mismatch: "+record["path"])
    from live_trading.core.shadow_activation import check
    try:
        check(root/"config/three_reference_activation.json",root/"config/three_reference_deployment/manifest.json")
    except ValueError as exc:
        if "activation disabled" not in str(exc):
            raise
    else:
        raise ValueError("staging activation unexpectedly allowed")
    import pandas as pd
    from live_trading.core.frozen_model import load_frozen_model, predict_frozen
    loaded=[]
    model_records=[]
    timings=[]
    started=time.monotonic()
    now=datetime.now(timezone.utc).isoformat()
    for item in manifest["candidates"]:
        if item["observation_eligibility"]!="BLOCKED":
            raise ValueError("staging not allowed to grant observation")
        folder=root/"reference_artifacts"/item["candidate_id"].lower()
        recipe=json.loads((folder/"recipe.json").read_text())
        if not recipe:
            raise ValueError("recipe missing")
        if item["candidate_id"]==IDS[0]:
            continue
        for symbol in ("BTC","ETH","SOL"):
            path=folder/(symbol+"_production.json")
            meta=json.loads(path.read_text())
            model,verified=load_frozen_model(folder,dict(path=path.name,sha256=digest(path)),
                candidate_id=item["candidate_id"],candidate_version=item["candidate_version"],symbol=symbol,
                feature_schema_hash=meta["feature_schema_hash"],decision_at=now)
            frame=pd.DataFrame([verified["training_medians"]],columns=verified["feature_columns"])
            point=time.monotonic()
            for _ in range(100):
                predict_frozen(model,verified,frame)
            timings.append(dict(candidate=item["candidate_id"],symbol=symbol,mean_inference_ms=(time.monotonic()-point)*10))
            loaded.append(model)  # Keep every model resident for peak RSS.
            model_records.append((symbol,model,verified))
    warmup=synthetic_feature_check(root,model_records)
    return dict(status="STAGING_IMPORT_MODEL_CHECK_ONLY",models_resident=len(loaded),
                elapsed_seconds=time.monotonic()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                timings=timings,synthetic_feature_warmup=warmup,
                feature_warmup_tested="SYNTHETIC_ONLY",full_runtime_tested=False,
                observation_eligibility="BLOCKED",shadow_started=False,live_execution_enabled=False,
                manifest_sha256=digest(root/"staging_manifest.json"))


def synthetic_feature_check(root, model_records):
    """Exercise actual frozen equations and all loaded models, not live feeds.

    No trade ledger/economic result or observation permission is produced.
    """
    import numpy as np
    import pandas as pd
    from live_trading.core.reference_features import build_closed_features
    from live_trading.core.frozen_model import predict_frozen
    from live_trading.strategies.three_reference import long_setup, short_features
    random=np.random.default_rng(20260908)
    stamps=pd.date_range("2026-08-01",periods=512,freq="h",tz="UTC")
    sources={}
    for symbol in ("BTC","ETH","SOL"):
        close=100+np.cumsum(random.normal(0,.15,len(stamps)))
        frame=pd.DataFrame(dict(open=close,high=close+1,low=close-1,close=close,volume=100.,
            delta_ratio=.1,open_interest=1000+np.arange(len(stamps)),
            funding_rate=random.normal(0,.0001,len(stamps)),agg_trade_quote_volume=10000.,
            agg_large_delta_quote_10k=random.normal(0,1000,len(stamps)),
            agg_large_delta_quote_50k=20.,agg_large_sell_quote_50k=random.uniform(0,100,len(stamps))),index=stamps)
        for name in ("ohlcv_available_at","flow_available_at","oi_available_at","funding_available_at"):
            frame[name]=stamps+pd.Timedelta(hours=1)
        sources[symbol]=frame
    started=time.monotonic()
    frames=build_closed_features(sources,decision_at=stamps[-1]+pd.Timedelta(hours=1),schema_hashes={})
    recipe=json.loads((root/"reference_artifacts"/IDS[0].lower()/"recipe.json").read_text())
    for symbol,frame in frames.items():
        result=long_setup(frame,symbol,recipe)
        if len(result)!=len(stamps) or result.isna().any():
            raise ValueError("synthetic LONG inference invalid")
    for symbol,model,meta in model_records:
        features=short_features(frames[symbol]).iloc[-8:]
        scores,accepted=predict_frozen(model,meta,features)
        for i in range(len(features)):
            score,decision=predict_frozen(model,meta,features.iloc[i:i+1])
            if not np.allclose(score[0],scores[i],rtol=0,atol=1e-12) or decision[0]!=accepted[i]:
                raise ValueError("batch/row inference mismatch")
    broken={s:f.copy() for s,f in sources.items()}
    broken["SOL"].loc[stamps[-1],"open_interest"]=np.nan
    try:
        build_closed_features(broken,decision_at=stamps[-1]+pd.Timedelta(hours=1),schema_hashes={})
    except RuntimeError:
        pass
    else:
        raise ValueError("missing source did not block")
    return dict(status="PASS_SYNTHETIC_ONLY",bars_per_symbol=len(stamps),symbols=3,
                missing_context_blocks=True,batch_row_inference_equal=True,
                elapsed_seconds=time.monotonic()-started,live_source_tested=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("build","verify"))
    parser.add_argument("path",type=Path)
    parser.add_argument("--manifest-sha256")
    args=parser.parse_args()
    if args.mode=="build":
        build(args.path)
    else:
        print(json.dumps(verify(args.path,expected_manifest_sha256=args.manifest_sha256),indent=2))


if __name__=="__main__":
    main()
