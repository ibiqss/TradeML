from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

name = sys.argv[1] if len(sys.argv) > 1 else "short_70k_causal_ranker_1h_730d_20260901.json"
idx = int(sys.argv[2]) if len(sys.argv) > 2 else 1
doc = json.loads((Path("analysis/reports") / name).read_text(encoding="utf-8"))
row = doc["canonical_validation"][idx]
trades = row.get("trades", [])
if not trades:
    trades = [trade for sym in row.get("per_symbol", {}).values() for trade in sym.get("trades", [])]
end = max((t["signal_time"] for t in trades), default=None)
start = (np.datetime64(end) - np.timedelta64(120, "D")) if end else None
recent = [t for t in trades if start is not None and np.datetime64(t["signal_time"]) >= start]
returns = np.asarray([float(t.get("net_return_bps", 0.0)) for t in recent], dtype=float)
rng = np.random.default_rng(20260901)
paths = rng.choice(returns, size=(10000, len(returns)), replace=True).sum(axis=1) if len(returns) >= 2 else np.asarray([])
print("all_trades",len(trades),"recent",len(recent),"recent_net",float(returns.sum()) if len(returns) else None,"p05",float(np.percentile(paths,5)) if len(paths) else None,"p50",float(np.percentile(paths,50)) if len(paths) else None)
