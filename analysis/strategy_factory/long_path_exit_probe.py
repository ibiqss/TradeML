# -*- coding: utf-8 -*-
"""Post-hoc causal path checkpoint probe for the low-loss LONG rule.

At each checkpoint the decision sees only closed prices through that bar and
fills at the following open.  The probe keeps the canonical eligible signal
set fixed, so it is a conservative comparison; a production implementation
would re-run overlap selection after early exits.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS


def _summ(values):
    x=np.asarray(values,float); pos=x[x>0]; neg=x[x<0]; loss=float(-neg.sum()) if len(neg) else 0.; eq=np.cumsum(x); dd=float(abs((eq-np.maximum.accumulate(eq)).min())) if len(x) else 0.; return {"trade_count":int(len(x)),"net_return_bps":float(x.sum()),"pf":float(pos.sum()/loss) if loss else None,"max_dd_bps":dd,"positive_trades":int(len(pos)),"negative_trades":int(len(neg)),"loss_bps_abs":loss,"worst_loser_bps":float(neg.min()) if len(neg) else None}


def run(source="analysis/reports/long_loss_aware_validation_730d_20260828.json"):
    report=json.loads(Path(source).read_text(encoding="utf-8")); chosen=next(r for r in report["results"] if r.get("loss_aware",{}).get("shortlist_name")=="mc_pass_low_tail"); frames=_load_frames(SYMBOLS,"data/historical","data/microstructure","data/futures_context",allow_derived_oi=True); base=chosen["trades"]; probes=[]
    for bars in (8,12,16,18,24,30):
        for threshold in (-100.0,-50.0,0.0,25.0,50.0):
            adjusted=[]; saved=0.; sacrificed=0; exited=0
            for t in base:
                frame=frames[t["symbol"]]; ei=int(t["entry_index"]); xi=int(t["exit_index"]); entry=float(t["entry_price"]); cp=ei+bars-1; fill=xi
                if cp<xi and cp+1<len(frame):
                    close=float(frame["close"].iloc[cp]); favorable=(close-entry)/entry*10000.
                    if np.isfinite(favorable) and favorable<=threshold:
                        fill=cp+1; exited+=1
                out=float(frame["open"].iloc[fill]) if fill!=xi else float(t["exit_price"]); net=(out-entry)/entry*10000.-20.; original=float(t["net_return_bps"]); adjusted.append(net)
                if original<0 and net>original: saved+=net-original
                if original>0 and net<original: sacrificed+=original-net
                s=_summ(adjusted); s.update({"checkpoint_bars":bars,"threshold_bps":threshold,"early_exits":exited,"loss_saved_bps":saved,"winner_sacrificed_bps":sacrificed,"net_change_bps":s["net_return_bps"]-float(chosen["pooled"]["full"]["net_return_bps"])}) ; probes.append(s)
    # Conditional early-peak exhaustion: unlike a plain checkpoint return,
    # this requires an observable favourable excursion followed by a stale
    # high.  All values are known at the closed checkpoint bar.
    for bars in (12, 18, 24):
        for peak_threshold in (100.0, 150.0, 200.0):
            for stale_bars in (3, 5, 8):
                for current_threshold in (-25.0, 0.0, 25.0):
                    adjusted=[]; saved=0.; sacrificed=0.; exited=0
                    for t in base:
                        frame=frames[t["symbol"]]; ei=int(t["entry_index"]); xi=int(t["exit_index"]); entry=float(t["entry_price"]); cp=ei+bars-1; fill=xi
                        if cp<xi and cp+1<len(frame):
                            highs=pd.to_numeric(frame["high"],errors="coerce").iloc[ei:cp+1].to_numpy(float); closes=pd.to_numeric(frame["close"],errors="coerce").iloc[ei:cp+1].to_numpy(float)
                            fav=(highs-entry)/entry*10000.; cur=(closes[-1]-entry)/entry*10000.; high_ix=np.flatnonzero(np.isfinite(fav)&(fav>=np.nanmax(fav)-1e-12)); last_high=int(high_ix[-1]) if len(high_ix) else 0; stale=(len(fav)-1)-last_high
                            if np.isfinite(np.nanmax(fav)) and np.isfinite(cur) and np.nanmax(fav)>=peak_threshold and stale>=stale_bars and cur<=current_threshold:
                                fill=cp+1; exited+=1
                        out=float(frame["open"].iloc[fill]) if fill!=xi else float(t["exit_price"]); net=(out-entry)/entry*10000.-20.; original=float(t["net_return_bps"]); adjusted.append(net)
                        if original<0 and net>original: saved+=net-original
                        if original>0 and net<original: sacrificed+=original-net
                    s=_summ(adjusted); s.update({"kind":"early_peak_exhaustion","checkpoint_bars":bars,"peak_threshold_bps":peak_threshold,"stale_bars":stale_bars,"current_threshold_bps":current_threshold,"early_exits":exited,"loss_saved_bps":saved,"winner_sacrificed_bps":sacrificed,"net_change_bps":s["net_return_bps"]-float(chosen["pooled"]["full"]["net_return_bps"])}) ; probes.append(s)
    probes.sort(key=lambda x:(x["net_return_bps"],-x["max_dd_bps"]),reverse=True)
    return {"schema_version":"long_path_exit_probe_v1","report":"LONG_PATH_EXIT_PROBE","research_only":True,"source_report":source,"candidate":"mc_pass_low_tail","baseline":chosen["pooled"]["full"],"probes":probes}


def main():
    p=argparse.ArgumentParser(); p.add_argument("--source",default="analysis/reports/long_loss_aware_validation_730d_20260828.json"); p.add_argument("--save",default="analysis/reports/long_path_exit_probe_730d_20260828.json"); a=p.parse_args(); d=run(a.source); Path(a.save).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8");
    for x in d["probes"][:15]: print(x)
    print("Saved:",a.save)
if __name__=="__main__": main()
