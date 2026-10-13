"""alternative.me Crypto Fear & Greed index (key-free): full daily history -> parquet snapshot + manifest.

Each row has a unix timestamp at 00:00 UTC of day D. Publication time is not documented precisely (the API reports
`time_until_update` for the latest row), so studies treat the value stamped D as known at D+1 00:00 UTC (conservative).

Usage: python tools/agent_fng_fetch.py OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.alternative.me/fng/?limit=0&format=json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fetched = datetime.now(timezone.utc)
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    raw = out / "fng_raw.json"
    raw.write_bytes(r.content)
    j = r.json()
    rows = j["data"]
    df = pd.DataFrame(dict(timestamp=pd.to_datetime([int(x["timestamp"]) for x in rows], unit="s", utc=True),
                           value=[int(x["value"]) for x in rows], classification=[x["value_classification"] for x in rows]))
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    pq = out / "fng_daily.parquet"
    df.to_parquet(pq, index=False)
    full = pd.date_range(df["timestamp"].iloc[0], df["timestamp"].iloc[-1], freq="D")
    missing = full.difference(pd.DatetimeIndex(df["timestamp"]))
    off_midnight = int((df["timestamp"].dt.hour != 0).sum() + (df["timestamp"].dt.minute != 0).sum())
    latest = rows[0]
    man = dict(schema_version="fng_snapshot_v1", fetched_at=fetched.isoformat(), source=URL,
               publication_note=("Rows stamped 00:00 UTC of day D. Latest row at fetch had time_until_update="
                                 f"{latest.get('time_until_update')}s (value {latest['value']}, stamp {latest['timestamp']}). "
                                 "Studies use the value stamped D only from D+1 00:00 UTC."),
               files={p.name: dict(rows=len(df) if p == pq else None, first=str(df["timestamp"].iloc[0]), last=str(df["timestamp"].iloc[-1]),
                                   sha256=sha(p), bytes=p.stat().st_size) for p in (pq, raw)},
               missing_days=[str(x.date()) for x in missing], missing_days_since_2022=[str(x.date()) for x in missing if x >= pd.Timestamp("2022-01-01", tz="UTC")],
               off_midnight_stamps=off_midnight, api_metadata=j.get("metadata"))
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "missing_days"}, indent=1))
    print("missing total", len(missing))


if __name__ == "__main__":
    main()
