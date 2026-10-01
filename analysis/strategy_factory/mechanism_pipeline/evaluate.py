"""Fixed evaluators shared by every declarative mechanism. No gate overrides."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory.research_experiment import replay_events, ExitSpec, _non_overlapping_signal_indices
from analysis.strategy_factory.backtrader_reference_strategy import run_engine
from analysis.strategy_factory.ledger_reconciliation import summarize
from .signals import HOUR, fit_thresholds, generate, prefix_audit
from .data import funding_for_trade


def replay(frames,signals,horizon,*,begin,end,cost=20,latency=0):
    rows=[]
    profile=ExecutionProfile(profile_id=f"mechanism_raw_h{horizon}",horizon_bars=horizon,
                             fee_bps_per_side=5,slippage_bps_per_side=5,entry_latency_bars=latency)
    for symbol,frame in frames.items():
        f=frame.loc[begin:end].copy();f.attrs={"symbol":symbol,"timeframe":"1h"}
        mask=signals[symbol].reindex(f.index).fillna(False)&(f.index<end)
        indices=_non_overlapping_signal_indices(f,np.flatnonzero(mask.to_numpy()).tolist(),horizon_bars=horizon+latency)
        values=replay_events(f,indices,side="LONG",profile=profile,exit_spec=ExitSpec("MAX_TIME",horizon),latency_bars=latency)
        for r in values:
            if pd.Timestamp(r["outcome_available_at"])>end:continue
            r.update(symbol=symbol,fee_bps=10.,slippage_bps=cost-10.,funding_pnl_bps=0.,net_return_bps=r["gross_return_bps"]-cost)
            rows.append(r)
    return sorted(rows,key=lambda r:(r["signal_time"],r["symbol"]))


def bt_parity(frames,signals,horizon,begin,end,expected):
    feeds={}
    for symbol,frame in frames.items():
        f=frame.loc[begin:end,["open","high","low","close","volume"]].copy()
        f["setup"]=signals[symbol].reindex(f.index).fillna(False).astype(float)
        f["oi6"],f["shock"]=0.,0.
        feeds[symbol]=f
    result=run_engine(feeds,side="LONG",horizon=horizon,cost_bps=20)
    def key(r):return r["symbol"],pd.Timestamp(r["signal_time"]).isoformat()
    actual={key(r):r for r in result["trades"] if pd.Timestamp(r["outcome_available_at"])<=end}
    target={key(r):r for r in expected};mismatch=[]
    for k in actual.keys()&target.keys():
        a,b=actual[k],target[k]
        if any(pd.Timestamp(a[f])!=pd.Timestamp(b[f]) for f in ("entry_time","exit_time")) or any(abs(a[f]-b[f])>1e-6 for f in ("entry_price","exit_price","gross_return_bps")):
            mismatch.append(k)
    return dict(status="PASS" if actual.keys()==target.keys() and not mismatch else "FAIL",actual_count=len(actual),expected_count=len(target),
                missing=list(target.keys()-actual.keys()),extra=list(actual.keys()-target.keys()),mismatch=mismatch,
                unfinished=result["unfinished"],engine="Backtrader",scope="bar-driven position engine; shared feature equations")


def with_funding(rows,rates,raw,cost):
    output=[]
    for source in rows:
        r=dict(source);r["funding_pnl_bps"]=funding_for_trade(r,rates[r["symbol"]],raw[r["symbol"]])
        r.update(fee_bps=10.,slippage_bps=cost-10.)
        r["net_return_bps"]=r["gross_return_bps"]-cost+r["funding_pnl_bps"]
        output.append(r)
    return output


def joint_path(rows,frames,start,end):
    """Additive 1x fixed-notional MTM bps; not a leveraged wallet simulation."""
    index=pd.date_range(pd.Timestamp(start).ceil("h"),pd.Timestamp(end).floor("h"),freq="h"); changes=pd.Series(0.,index=index)
    for row in rows:
        a=pd.Timestamp(row["entry_time"]);b=pd.Timestamp(row["exit_time"])
        prices=frames[row["symbol"]].close.loc[a:b]
        path=(prices/row["entry_price"]-1)*10000
        # Timestamp marks at close availability, aggregate simultaneous symbols.
        path.index=path.index+HOUR
        increment=path.diff();increment.iloc[0]=path.iloc[0]-row["fee_bps"]-row["slippage_bps"]
        increment.iloc[-1]+=row["funding_pnl_bps"]  # total funding at exit: explicitly not cash-timed equity
        changes.loc[increment.index]+=increment
    return changes


def block_bootstrap(changes,runs=10000,seed=20260907):
    values=changes.to_numpy(dtype=float)
    if len(values)<336:return dict(status="NOT_VALIDATED",reason="fewer than two weekly blocks")
    block=168
    # Equal-length moving weekly blocks; partial terminal blocks must not
    # change sampling probabilities or cause enormous over-allocation.
    chunks=[values[i:i+block] for i in range(0,len(values)-block+1,24)]
    rng=np.random.default_rng(seed); terminals=[];dds=[]
    for _ in range(runs):
        sample=np.concatenate([chunks[i] for i in rng.integers(0,len(chunks),size=math.ceil(len(values)/block))])[:len(values)]
        curve=np.r_[0.,np.cumsum(sample)];terminals.append(float(curve[-1]));dds.append(float((np.maximum.accumulate(curve)-curve).max()))
    return dict(status="PASS" if np.percentile(terminals,5)>0 else "FAIL",net_bps_p05=float(np.percentile(terminals,5)),dd_bps_p95=float(np.percentile(dds,95)),runs=runs,seed=seed,block_hours=168,
                scope="joint hourly fixed-notional path; not wallet/policy resimulation; funding total booked at exit")


def controls(frames,signals,proposal,trained,begin,end,policy):
    h=proposal["horizon_bars"];baseline=replay(frames,signals,h,begin=begin,end=end)
    base=sum(r["net_return_bps"] for r in baseline); shifted={}; latency={}
    for shift in (-4,-1,1,4):
        moved={s:v.shift(shift,fill_value=False) for s,v in signals.items()}
        # Negative shifts are explicitly placebo controls, never tradable candidates.
        rows=replay(frames,moved,h,begin=begin,end=end); shifted[str(shift)]=sum(r["net_return_bps"] for r in rows)
    for delay in (1,3):
        rows=replay(frames,signals,h,begin=begin,end=end,latency=delay);latency[str(delay)]=sum(r["net_return_bps"] for r in rows)
    rng=np.random.default_rng(policy["seed"]);random_nets=[];counts={s:sum(r["symbol"]==s for r in baseline) for s in frames}
    # Cache single-event outcomes from the same eligible regime universe.
    pools={}
    for symbol,frame in frames.items():
        f=frame.loc[begin:end].copy();f.attrs={"symbol":symbol,"timeframe":"1h"}
        positions=np.flatnonzero(f.regime_id.eq(proposal["regime"]).to_numpy())
        p=ExecutionProfile(horizon_bars=h,fee_bps_per_side=5,slippage_bps_per_side=5)
        rows=replay_events(f,positions,side="LONG",profile=p,exit_spec=ExitSpec("MAX_TIME",h))
        pools[symbol]=[r for r in rows if pd.Timestamp(r["outcome_available_at"])<=end]
    for _ in range(policy["random_runs"]):
        total=0.
        for symbol,pool in pools.items():
            taken=[]
            for idx in rng.permutation(len(pool)):
                r=pool[int(idx)]
                if all(r["signal_index"]>t["exit_index"] or t["signal_index"]>r["exit_index"] for t in taken):taken.append(r)
                if len(taken)>=counts[symbol]:break
            if counts[symbol]==0:taken=[]
            if len(taken)!=counts[symbol]:return dict(status="NOT_VALIDATED",reason="cannot form matched nonoverlapping random universe")
            total+=sum(r["net_return_bps"] for r in taken)
        random_nets.append(total)
    p90=float(np.percentile(random_nets,90))
    return dict(status="PASS" if base>p90 and base>max(shifted.values()) and min(latency.values())>0 else "FAIL",baseline_net_bps=base,
                shifted=shifted,latency=latency,random_p90_bps=p90,random_runs=len(random_nets),negative_shift_is_placebo_not_candidate=True)


def overlap(rows,baseline):
    """Additional exposure and overlapping opportunity, not additive wallet alpha."""
    overlapping=[];novel=[]
    for row in rows:
        a=pd.Timestamp(row["entry_time"]);b=pd.Timestamp(row["outcome_available_at"])
        hit=any(r["symbol"]==row["symbol"] and a<pd.Timestamp(r["outcome_available_at"]) and pd.Timestamp(r["entry_time"])<b for r in baseline)
        (overlapping if hit else novel).append(row)
    return dict(total=len(rows),overlapping=len(overlapping),nonoverlapping=len(novel),
                overlapping_net_bps=sum(r["net_return_bps"] for r in overlapping),nonoverlapping_net_bps=sum(r["net_return_bps"] for r in novel),
                marginal_portfolio_alpha="NOT_VALIDATED: separate synchronous sized portfolio replay required")
