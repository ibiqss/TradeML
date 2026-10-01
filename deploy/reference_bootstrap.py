"""Build a bounded retrospective feature seed, never a live signal ledger.

Source timestamps here express historical observation semantics, not historical
receipt proof. The manifest retains actual build time and explicitly forbids
using warmup decisions as live entries. No model is trained or selected.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import pandas as pd
from live_trading.core.reference_feature_state import ReferenceFeatureState
from live_trading.core.reference_sources import align_reference_sources

ROOT=Path(__file__).resolve().parents[1]
IDS=("LONG_FROZEN_CORE_69K","SHORT_CAUSAL_RANKER_SIDEWAYS_H96","SHORT_CAUSAL_RANKER_TRANSITION_H96")


def read(path):
    value=pd.read_parquet(path)
    column="timestamp" if "timestamp" in value else "create_time"
    value[column]=pd.to_datetime(value[column],utc=True)
    value=value.set_index(column).sort_index()
    if not value.index.is_unique: raise ValueError("duplicate source timestamps:"+str(path))
    return value


def merge(primary,tail,columns):
    overlap=primary.index.intersection(tail.index)
    import numpy as np
    if len(overlap) and not np.allclose(primary.loc[overlap,columns].to_numpy(dtype=float),
        tail.loc[overlap,columns].to_numpy(dtype=float),rtol=1e-8,atol=1e-8,equal_nan=True):
        raise RuntimeError("SOURCE_OVERLAP_REVISION_REQUIRES_REVIEW")
    return pd.concat([primary,tail.loc[~tail.index.isin(primary.index)]]).sort_index()


def normalize_recent_archive_oi(metrics, rest, *, start):
    """Bounded current warmup only, not a rewrite of historical research.

    Observed 5-minute label offset must be proven over at least one day on
    EACH symbol in the provided immutable snapshots. Older archive labeling
    is intentionally unsupported here; the June boundary needs provenance.
    """
    import numpy as np
    start=pd.Timestamp(start)
    if start < pd.Timestamp("2026-06-26T00:00Z"):
        raise RuntimeError("OI_ARCHIVE_OLDER_CONVENTION_REQUIRES_SEPARATE_REVIEW")
    original=metrics.loc[metrics.index>=start,["open_interest"]].copy()
    normalized=original.copy()
    normalized.index=normalized.index+pd.Timedelta(minutes=5)
    overlap=normalized.index.intersection(rest.index)
    if len(overlap)<288:
        raise RuntimeError("OI_TIME_MAPPING_INSUFFICIENT_OVERLAP")
    left=normalized.loc[overlap,"open_interest"].to_numpy(dtype=float)
    right=rest.loc[overlap,"open_interest"].to_numpy(dtype=float)
    if not (np.isfinite(left).all() and np.isfinite(right).all() and np.array_equal(left,right)):
        raise RuntimeError("OI_TIME_MAPPING_NOT_EXACT")
    proof=dict(policy="recent_archive_label_plus_5m_to_rest_end_v1",offset_seconds=300,
        overlap_count=len(overlap),overlap_start=overlap[0].isoformat(),overlap_end=overlap[-1].isoformat(),
        max_absolute_difference=float(np.abs(left-right).max()),historical_archive_modified=False)
    return merge(normalized,rest[["open_interest"]],["open_interest"]),proof


def build(root,*,end,rest_dir,flow_dir,intraday_dir):
    root=Path(root).resolve()
    rest_dir,flow_dir,intraday_dir=(Path(p).resolve() for p in (rest_dir,flow_dir,intraday_dir))
    end=pd.Timestamp(end)
    if end.tzinfo is None or end!=end.floor("h"):
        raise ValueError("explicit UTC whole-hour bootstrap end required")
    prepared=root/"analysis/reports/three_reference_runtime_prepare_20260908_v1"
    original=json.loads((prepared/IDS[0].lower()/"plan.json").read_text(encoding="utf-8"))
    start=pd.Timestamp(original["scope"]["start"])
    history,sources,lineage,oi_proofs={},{},[],{}
    def load(path):
        path=Path(path)
        lineage.append(dict(path=str(path.relative_to(root)).replace("\\","/"),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return read(path)
    for symbol in ("BTC","ETH","SOL"):
        key=symbol+"USDT"
        price=merge(load(root/"data/historical"/(key+"_1h.parquet")),load(rest_dir/(key+"_1h.parquet")),
                    ["open","high","low","close","volume"])
        price=price.loc[(price.index>=start)&(price.index<end)]
        if price.index[0]!=start or price.index[-1]+pd.Timedelta(hours=1)!=end:
            raise RuntimeError("REGISTERED_PRICE_START_OR_END_MISSING")
        history[symbol]=price
        # Additional context before the retained 512 bars avoids rolling
        # warmup NaNs throughout the actual retained feature window.
        bars=price.tail(800).copy()
        bars["available_at"]=bars.index+pd.Timedelta(hours=1)
        micro=merge(load(root/"data/microstructure"/(key+"_aggtrades_1h.parquet")),
            load(flow_dir/(key+"_aggtrades_1h.parquet")),["agg_trade_quote_volume"])
        micro=merge(micro,load(intraday_dir/(key+"_aggtrades_1h.parquet")),["agg_trade_quote_volume"])
        required=bars.index
        if not required.isin(micro.index).all(): raise RuntimeError("FLOW_WARMUP_GAP")
        micro=micro.loc[required].copy()
        # Completed daily partitions are a historical source, not first-receipt
        # proof. Same-day REST carries independent contiguous-ID proof.
        micro["coverage_verified"]=True
        micro["available_at"]=micro.index+pd.Timedelta(hours=1)
        metrics=load(root/"data/futures_context"/(key+"_metrics_5m.parquet"))
        metrics=metrics.rename(columns={"sum_open_interest":"open_interest"})
        oi,oi_proofs[symbol]=normalize_recent_archive_oi(metrics,
            load(rest_dir/(key+"_open_interest_5m.parquet")),start=bars.index[0]-pd.Timedelta(hours=1))
        oi=oi.loc[oi.index>=bars.index[0]-pd.Timedelta(hours=1)].copy()
        oi["available_at"]=oi.index
        funding=merge(load(root/"data/futures_context"/(key+"_funding.parquet")),
                      load(rest_dir/(key+"_funding.parquet")),["funding_rate"])
        funding=funding.loc[funding.index>=bars.index[0]-pd.Timedelta(hours=8)].copy()
        funding["available_at"]=funding.index
        sources[symbol]=align_reference_sources(bars,micro,oi,funding,decision_at=end,context_policy="frozen_archive_end_v2")
    schemas={}
    for candidate in IDS[1:]:
        metadata=json.loads((prepared/candidate.lower()/"BTC_production.json").read_text(encoding="utf-8"))
        schemas[candidate]=metadata["feature_schema_hash"]
    # LONG must bind the same frozen recipe separately; this is a seed, not
    # an executable bundle and does not manufacture a bundle schema hash.
    schemas[IDS[0]]=hashlib.sha256((prepared/IDS[0].lower()/"recipe.json").read_bytes()).hexdigest()
    seed=ReferenceFeatureState.bootstrap_from_price_history(history,sources,decision_at=end,schema_hashes=schemas)
    seed.state["bootstrap_evidence"]=dict(mode="RETROSPECTIVE_WARMUP_ONLY",allow_historical_live_entries=False,
        built_at=datetime.now(timezone.utc).isoformat(),sources=lineage,registered_price_start=start.isoformat(),
        feature_schema_binding_status="BUNDLE_BINDING_REQUIRED",historical_receipt_proven=False,
        oi_time_mapping=oi_proofs,source_context_policy="frozen_archive_end_v2")
    return seed.state


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--end",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--rest-dir",type=Path,default=ROOT/"data/reference_launch_tail/rest_20260908")
    parser.add_argument("--flow-dir",type=Path,default=ROOT/"data/reference_launch_tail/microstructure")
    parser.add_argument("--intraday-dir",type=Path,default=ROOT/"data/reference_launch_tail/intraday_flow_20260908_17")
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError("immutable seed already exists")
    state=build(ROOT,end=args.end,rest_dir=args.rest_dir,flow_dir=args.flow_dir,intraday_dir=args.intraday_dir)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as handle:
        json.dump(state,handle,allow_nan=False,separators=(",",":"))
    print(json.dumps(dict(status="WARMUP_ONLY_NOT_ACTIVATION",checkpoint=state["checkpoint"],
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),bytes=args.output.stat().st_size)))


if __name__=="__main__": main()
