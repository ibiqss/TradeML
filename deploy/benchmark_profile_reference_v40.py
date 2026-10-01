import contextlib, cProfile, io, json, pstats, sys, time
import pandas as pd
sys.path.insert(0, "/opt/tradebot/releases/reference-shadow-20260912v40")
from live_trading.core.reference_feature_state import ReferenceFeatureState

state=json.load(open("/var/lib/tradebot/reference-shadow/worker/research_paper_state.json")); payload=state["reference_feature_state"]
checkpoint=pd.Timestamp(payload["checkpoint"]); base=ReferenceFeatureState(payload).warm_cache()
for symbol,cached in base._raw_frames.items():
    cached=cached.copy()
    for column in cached:
        if column.endswith("_available_at") or column=="decision_available_at": cached[column]=cached.index+pd.Timedelta(hours=1)
    base._raw_frames[symbol]=cached

def make_rows(base):
    rows={}
    for symbol in ("BTC","ETH","SOL"):
        frame=base._raw_frames[symbol].tail(1).copy(); frame.index=frame.index+pd.Timedelta(hours=1); available=frame.index[0]+pd.Timedelta(hours=1)
        for column in frame:
            if column.endswith("_available_at") or column=="decision_available_at": frame[column]=pd.Timestamp(available)
        rows[symbol]=frame
    return rows

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    first=base.fork(); first.append(make_rows(base),decision_at=checkpoint+pd.Timedelta(hours=1))
    second=first.fork(); profile=cProfile.Profile(); profile.enable(); start=time.perf_counter(); second.append(make_rows(first),decision_at=checkpoint+pd.Timedelta(hours=2)); elapsed=time.perf_counter()-start; profile.disable()
summary=io.StringIO(); pstats.Stats(profile,stream=summary).sort_stats("cumtime").print_stats(15)
print(json.dumps({"elapsed":elapsed,"profile":summary.getvalue()},separators=(",",":")))
