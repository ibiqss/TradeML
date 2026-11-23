"""1m klines for the NL_D10_H28 stop days (posthoc refinement of plan B1; the plan's B1 bound = fill at the stop hour's high).

Stop-market model (fixed here before looking at minute data): the stop triggers in the first minute whose high reaches entry x 1.5;
fill = max(stop level, that minute's open) — a gap through the stop fills at the open. Bound reported alongside: that minute's high.
BTC leg closes at that minute's close. Output data/snapshots/minute_stops_20261123/<SYM>_<DAY>_1m.parquet.
Usage: py tools/gaps_minute.py
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gaps_study as gs  # noqa: E402
import hourly_klines_download as hk  # noqa: E402

OUT = ROOT / "data/snapshots/minute_stops_20261123"


def main():
    _, _, _, rows, positions, _ = gs.nl_positions()
    jobs = sorted({(s, str(p["pnl"].index[-1].date())) for r, p in zip(rows, positions) if p["how"] == "stop" for s in (r["symbol"], "BTCUSDT")})
    OUT.mkdir(parents=True, exist_ok=True)

    def one(job):
        s, d = job
        f = OUT / f"{s}_{d}_1m.parquet"
        if f.exists():
            return job, True
        b = hk.get(f"{hk.S3}/data/futures/um/daily/klines/{s}/1m/{s}-1m-{d}.zip")
        if b is None:
            return job, False
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            raw = z.read(z.namelist()[0]).decode()
        x = pd.DataFrame([ln.split(",")[:6] for ln in raw.splitlines() if ln[:1].isdigit()], columns=["t", "open", "high", "low", "close", "volume"])
        x["time"] = pd.to_datetime(x.pop("t").astype("int64"), unit="ms", utc=True)
        x.set_index("time").astype(float).to_parquet(f)
        return job, True

    with ThreadPoolExecutor(64) as ex:
        res = list(ex.map(one, jobs))
    (OUT / "manifest.json").write_text(json.dumps(dict(jobs=len(jobs), missing=[j for j, ok in res if not ok]), indent=1), encoding="utf-8")
    print("jobs", len(jobs), "missing", sum(not ok for _, ok in res))


if __name__ == "__main__":
    main()
