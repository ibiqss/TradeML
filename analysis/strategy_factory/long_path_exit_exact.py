# -*- coding: utf-8 -*-
"""Canonical-style replay of early-peak exhaustion exits.

Unlike the post-hoc probe, this replay re-applies the one-position-per-symbol
rule after an early exit, so the result is not contaminated by a fixed sample
of overlapping signals.  It is intentionally a research adapter until the
policy is accepted into the shared ``ExitSpec`` contract.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, REGIME, SYMBOLS, _candidate_configs, _mask_from_config, _scope_frames
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask
from analysis.strategy_factory.regime_mechanism_search import _load_frames

BASE_INDEX=288
RULE={"return48_max":.03,"return72_max":.03,"return96_max":.06,"prior_range48_max":.90,"prior_shift":3}

def _replay(frame, signal_indices, checkpoint=None, peak_threshold=200., stale_bars=3, current_threshold=-25., stress=0.):
    opens=pd.to_numeric(frame["open"],errors="coerce").to_numpy(float); highs=pd.to_numeric(frame["high"],errors="coerce").to_numpy(float); lows=pd.to_numeric(frame["low"],errors="coerce").to_numpy(float); closes=pd.to_numeric(frame["close"],errors="coerce").to_numpy(float); rows=[]; previous_exit=-1
    for raw in sorted(int(x) for x in signal_indices):
        entry=raw+1+4; deadline=entry+HORIZON_BARS-1
        if raw<=previous_exit or entry>=len(frame) or deadline>=len(frame): continue
        ep=opens[entry]
        if not np.isfinite(ep) or ep<=0: continue
        exit_idx=deadline; reason="MAX_TIME"
        if checkpoint is not None:
            cp=entry+int(checkpoint)-1
            if cp<deadline and cp+1<len(frame):
                fav=(highs[entry:cp+1]-ep)/ep*10000.; close_ret=(closes[cp]-ep)/ep*10000.; finite=fav[np.isfinite(fav)]
                if len(finite):
                    peak=float(np.max(finite)); last_high=int(np.flatnonzero(np.isfinite(fav)&(fav>=peak-1e-12))[-1]); stale=(len(fav)-1)-last_high
                    if peak>=peak_threshold and stale>=stale_bars and np.isfinite(close_ret) and close_ret<=current_threshold:
                        exit_idx=cp+1; reason="EARLY_PEAK_EXHAUSTION"
        xp=closes[exit_idx] if exit_idx==deadline else opens[exit_idx]
        if not np.isfinite(xp): continue
        gross=(xp-ep)/ep*10000.; net=gross-20.-float(stress); rows.append({"signal_index":raw,"signal_time":frame.index[raw].isoformat(),"entry_index":entry,"exit_index":exit_idx,"entry_time":frame.index[entry].isoformat(),"exit_time":frame.index[exit_idx].isoformat(),"gross_return_bps":gross,"net_return_bps":net,"exit_reason":reason})
        previous_exit=exit_idx
    return rows

def _summ(rows):
    x=np.asarray([r["net_return_bps"] for r in rows],float); pos=x[x>0]; neg=x[x<0]; loss=float(-neg.sum()) if len(neg) else 0.; eq=np.cumsum(x); dd=float(abs((eq-np.maximum.accumulate(eq)).min())) if len(x) else 0.; return {"trade_count":int(len(x)),"net_return_bps":float(x.sum()),"pf":float(pos.sum()/loss) if loss else None,"max_dd_bps":dd,"positive_trades":int(len(pos)),"negative_trades":int(len(neg)),"loss_bps_abs":loss,"worst_loser_bps":float(neg.min()) if len(neg) else None,"early_exit_count":sum(r["exit_reason"]!="MAX_TIME" for r in rows)}

def _controls(rows, scope_end, runs=100):
    if not rows:
        return {"recent": _summ([]), "walk_forward": {"status": "INSUFFICIENT"}, "monte_carlo": {"status": "INSUFFICIENT"}}
    end_time = pd.Timestamp(scope_end)
    recent = [r for r in rows if pd.Timestamp(r["signal_time"]) >= end_time - pd.Timedelta(days=120)]
    x = np.asarray([r["net_return_bps"] for r in recent], float)
    chunks = np.array_split(np.arange(len(x)), 6) if len(x) else []
    positive = sum(float(x[c].sum()) > 0 for c in chunks if len(c))
    rng = np.random.default_rng(20260813)
    paths = rng.choice(x, size=(runs, len(x)), replace=True).sum(axis=1) if len(x) > 1 else np.asarray([])
    p05 = float(np.percentile(paths, 5)) if len(paths) else None
    return {"recent": _summ(recent), "walk_forward": {"status": "PASS" if positive >= 5 else "FAIL", "positive_windows": int(positive), "windows": 6, "required_positive": 5}, "monte_carlo": {"status": "PASS" if p05 is not None and p05 > 0 else "FAIL", "p05_final_bps": p05, "p50_final_bps": float(np.percentile(paths, 50)) if len(paths) else None, "runs": runs, "seed": 20260813}}


def run(scope_days=730):
    frames=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); end=min(x.index.max() for x in frames.values()); start=end-pd.Timedelta(days=scope_days); _scope_frames(frames,start); config=_candidate_configs()[BASE_INDEX]; signals={s:_temporal_mask(frames[s],_mask_from_config(frames[s],config),RULE)&(frames[s].index>=start) for s in SYMBOLS}; out=[]
    policies=[{"name":"baseline_fixed48","checkpoint":None,"peak_threshold":None,"stale_bars":None,"current_threshold":None},{"name":"peak200_stale3_ret-25_at12","checkpoint":12,"peak_threshold":200.,"stale_bars":3,"current_threshold":-25.},{"name":"peak200_stale5_ret-25_at12","checkpoint":12,"peak_threshold":200.,"stale_bars":5,"current_threshold":-25.},{"name":"peak200_stale3_ret0_at12","checkpoint":12,"peak_threshold":200.,"stale_bars":3,"current_threshold":0.},{"name":"peak150_stale5_ret-25_at12","checkpoint":12,"peak_threshold":150.,"stale_bars":5,"current_threshold":-25.}]
    for policy in policies:
        # Preserve zero-valued thresholds; ``or`` would accidentally turn 0
        # into the default -25 bps and make the probe non-reproducible.
        peak_threshold = policy["peak_threshold"] if policy["peak_threshold"] is not None else 200.0
        stale_bars = policy["stale_bars"] if policy["stale_bars"] is not None else 3
        current_threshold = policy["current_threshold"] if policy["current_threshold"] is not None else -25.0
        base=[]; stress=[]
        for s,frame in frames.items():
            idx=np.flatnonzero(signals[s].to_numpy()); base.extend([{**r,"symbol":s} for r in _replay(frame,idx,policy["checkpoint"],peak_threshold,stale_bars,current_threshold,0.)]); stress.extend([{**r,"symbol":s} for r in _replay(frame,idx,policy["checkpoint"],peak_threshold,stale_bars,current_threshold,30.)])
        base.sort(key=lambda r:r["signal_time"]); stress.sort(key=lambda r:r["signal_time"]); out.append({"policy":policy,"base":_summ(base),"stress":_summ(stress),"controls":_controls(base,end,100),"rows":base})
    return {"schema_version":"long_path_exit_exact_v1","report":"LONG_PATH_EXIT_EXACT","research_only":True,"strategy_candidate_generation":False,"live_promotion":False,"scope":{"scope_days":scope_days,"scope_start":start.isoformat(),"scope_end":end.isoformat()},"candidate":{"base_config_index":BASE_INDEX,"base_config":config,"temporal_rule":RULE},"results":out,"report_hash":canonical_hash({"results":out,"scope_end":end.isoformat()})}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--scope-days",type=int,default=730); p.add_argument("--save",default="analysis/reports/long_path_exit_exact_730d_20260828.json"); a=p.parse_args(); d=run(max(180,a.scope_days)); Path(a.save).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8");
    for x in d["results"]: print(x["policy"]["name"],x["base"],"stress=",x["stress"])
    print("Saved:",a.save)
if __name__=="__main__": main()
