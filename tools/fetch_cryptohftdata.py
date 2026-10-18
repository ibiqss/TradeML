"""Download hourly parquet objects from cryptohftdata.com (api.cryptohftdata.com/v1) into an immutable snapshot.

Key: CRYPTOHFTDATA_API_KEY from the project .env (never printed or written anywhere); exchanged for a 4-hour bearer token via POST /v1/jwt-token.
Signed-URL redirects (302) are followed WITHOUT the Authorization header. Files are data only (parquet); never executed.
Coverage (probed 2026-10-18): binance_futures liquidations / orderbook from ~2025-06-28.
Usage: python tools/fetch_cryptohftdata.py --exchange binance_futures --types liquidations --symbols BTCUSDT,ETHUSDT,SOLUSDT
       --from 2026-10-13 --to 2026-10-17 [--hours 0-23] [--out DIR] [--workers 8]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "api.cryptohftdata.com"
UA = {"User-Agent": "TradeBOTU-research/1.0"}


def api_key():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("CRYPTOHFTDATA_API_KEY="):
            v = line.split("=", 1)[1].strip().strip('"').strip("'")
            if v:
                return v
    raise SystemExit("CRYPTOHFTDATA_API_KEY missing in .env")


class Client:
    def __init__(self):
        self.key, self.token, self.t0 = api_key(), None, 0.0

    def bearer(self):
        if self.token is None or time.time() - self.t0 > 3 * 3600:
            c = http.client.HTTPSConnection(HOST, timeout=60)
            c.request("POST", "/v1/jwt-token", headers={**UA, "X-API-Key": self.key})
            r = c.getresponse()
            body = r.read()
            c.close()
            if r.status != 200:
                raise RuntimeError(f"jwt-token HTTP {r.status}")
            d = json.loads(body)
            self.token = d.get("jwt_token") or d.get("token") or d.get("access_token")
            if not self.token:
                raise RuntimeError(f"jwt-token response keys {sorted(d)}")
            self.t0 = time.time()
        return self.token

    def download(self, path, retries=5):
        for attempt in range(retries):
            try:
                c = http.client.HTTPSConnection(HOST, timeout=120)
                c.request("GET", "/v1/download?file=" + urllib.parse.quote(path), headers={**UA, "Authorization": "Bearer " + self.bearer()})
                r = c.getresponse()
                if r.status == 404:
                    r.read()
                    return None
                if r.status == 429:
                    r.read()
                    time.sleep(float(r.getheader("Retry-After") or 5))
                    continue
                if r.status in (301, 302, 303, 307, 308):
                    loc = r.getheader("Location")
                    r.read()
                    u = urllib.parse.urlsplit(loc)
                    c2 = http.client.HTTPSConnection(u.netloc, timeout=120)
                    c2.request("GET", u.path + ("?" + u.query if u.query else ""), headers=UA)  # no Authorization on the signed URL
                    r2 = c2.getresponse()
                    body = r2.read()
                    if r2.status != 200:
                        raise RuntimeError(f"signed GET HTTP {r2.status}")
                    return body
                body = r.read()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {body[:120]!r}")
                return body
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="binance_futures")
    ap.add_argument("--types", default="liquidations")
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT")
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--hours", default="0-23")
    ap.add_argument("--out", default=str(ROOT / f"data/snapshots/cryptohftdata_{dt.date.today():%Y%m%d}"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    h0, h1 = (int(x) for x in a.hours.split("-"))
    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    jobs = []
    for typ in a.types.split(","):
        for sym in a.symbols.split(","):
            d = d0
            while d <= d1:
                for h in range(h0, h1 + 1):
                    jobs.append(f"{a.exchange}/{d.isoformat()}/{h:02d}/{sym}_{typ}.parquet")
                d += dt.timedelta(days=1)
    cl = Client()
    cl.bearer()
    mf = out / "manifest.json"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else dict(schema_version="cryptohftdata_snapshot_v1", source=f"https://{HOST}/v1/download", files={})

    def one(path):
        p = out / path
        if p.exists():
            if path in manifest["files"]:
                return path, "exists", 0
            body = p.read_bytes()  # downloaded by an interrupted run: record it now
            return path, hashlib.sha256(body).hexdigest(), len(body)
        body = cl.download(path)
        if body is None:
            return path, "missing", 0
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(p)
        return path, hashlib.sha256(body).hexdigest(), len(body)

    n_ok = n_miss = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for path, h, size in ex.map(one, jobs):
            if h == "missing":
                n_miss += 1
                manifest.setdefault("missing", []).append(path)
            elif h != "exists":
                n_ok += 1
                manifest["files"][path] = dict(sha256=h, bytes=size, fetched_at=dt.datetime.now(dt.timezone.utc).isoformat())
    mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"downloaded {n_ok}, missing {n_miss}, total jobs {len(jobs)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
