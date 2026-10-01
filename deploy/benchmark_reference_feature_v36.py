"""Read-only remote continuation benchmark (does not touch production state)."""
import contextlib
import io
import json
import sys
import time

import pandas as pd

sys.path.insert(0, "/opt/tradebot/releases/reference-shadow-20260912v40")
from live_trading.core.reference_feature_state import ReferenceFeatureState, unpack

state = json.load(open("/var/lib/tradebot/reference-shadow/worker/research_paper_state.json"))
payload = state["reference_feature_state"]
checkpoint = pd.Timestamp(payload["checkpoint"])
base = ReferenceFeatureState(payload).warm_cache()
# The live checkpoint mixes frozen and receipt-bounded historical rows.  For a
# CPU-only benchmark normalize the temporary decoded copy's timestamps so all
# rows satisfy the same validation window; production state is never changed.
for symbol, cached in base._raw_frames.items():
    cached = cached.copy()
    for column in cached:
        if column.endswith("_available_at") or column == "decision_available_at":
            cached[column] = cached.index + pd.Timedelta(hours=1)
    base._raw_frames[symbol] = cached
times = []
checkpoint = pd.Timestamp(payload["checkpoint"])
for _ in range(4):
    rows = {}
    for symbol in ("BTC", "ETH", "SOL"):
        frame = base._raw_frames[symbol].tail(1).copy()
        frame.index = frame.index + pd.Timedelta(hours=1)
        available = frame.index[0] + pd.Timedelta(hours=1)
        for column in frame:
            if column.endswith("_available_at") or column == "decision_available_at":
                frame[column] = pd.Timestamp(available)
        rows[symbol] = frame
    staged = base.fork()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        started = time.perf_counter()
        staged.append(rows, decision_at=checkpoint + pd.Timedelta(hours=1))
        times.append(time.perf_counter() - started)
    base = staged
    checkpoint = checkpoint + pd.Timedelta(hours=1)
print(json.dumps({"append_seconds": times, "checkpoint": payload["checkpoint"]}, separators=(",", ":")))
