"""Fetch Coinbase USDT-USD hourly candles (public, no key) into a new immutable snapshot with a sha256 manifest.

Needed to express the Coinbase premium in like-for-like units: Coinbase X-USD / (Binance X-USDT * USDT-USD) - 1.

Usage: python tools/fetch_usdt_usd.py data/snapshots/<new_dir>
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_new_data as fnd  # noqa: E402


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing snapshot {out}")
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    frame = fnd.coinbase("USDT-USD", now)
    path = out / "coinbase/USDT-USD_1h.parquet"
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)
    manifest = dict(schema_version="usdt_usd_snapshot_v1", fetched_at=now.isoformat(), source="https://api.exchange.coinbase.com/products/USDT-USD/candles",
                    files={str(path.relative_to(out)).replace("\\", "/"): dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=len(frame),
                                                                                 start=str(frame.timestamp.min()), end=str(frame.timestamp.max()))})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
