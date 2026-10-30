"""Lookahead-detector steps 3-4 for the paper system (2026-10-30): live API inputs vs the Binance Vision archive the research uses.

Research reads Vision files and assumes known times (5m L/S ratio known at create_time + 5 min; 1h kline keyed by open time, known at open + 1h;
OI 1h snapshot known at its timestamp). The paper recorders fetch the live API and key rows by the API timestamp. If the two disagree on a
timestamp convention, research has been trading on values earlier (lookahead) or later than the paper can see them.
1. Offset scan: for each Vision row, is the value stored by the paper at Vision time + offset (offsets -10 .. +10 min)? The matching offset is
   the real convention; research is causal iff it is +5 min for the ratio and 0 for klines / OI.
2. Decision replay: rebuild the paper's CROWD frame with the forward ratio and closes taken from Vision (research inputs) and recompute every
   logged decision (z24, side, weight). Same inputs and same code -> must match the decisions the paper logged live.
Usage: python tools/lookahead_recon.py STATE_DIR OUT_DIR [--from 2026-10-01] [--to 2026-10-29]
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_paper as cp  # noqa: E402

VISION = "https://data.binance.vision/data/futures/um/daily"
CACHE = ROOT / "data/snapshots/vision_recon_20261030"
OFFSETS = (-10, -5, 0, 5, 10)
MIN = 60_000


def vision(kind, s, day):
    """One daily Vision CSV (metrics or 1h klines), cached as the original zip."""
    name = f"{s}USDT-metrics-{day}.zip" if kind == "metrics" else f"{s}USDT-1h-{day}.zip"
    url = f"{VISION}/metrics/{s}USDT/{name}" if kind == "metrics" else f"{VISION}/klines/{s}USDT/1h/{name}"
    p = CACHE / kind / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tradebotu-recon"}), timeout=60) as r:
                p.write_bytes(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:  # the newest day is published with a lag
                return None
            raise
    with zipfile.ZipFile(p) as z:
        raw = z.read(z.namelist()[0]).decode()
    if kind == "klines" and not raw.startswith("open_time"):
        raw = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n" + raw
    return pd.read_csv(io.StringIO(raw))


def utc_ms(x):
    return (pd.to_datetime(x, utc=True).astype("int64") // 10**6).astype("int64")


def offset_scan(vt, vv, stored):
    """Per offset: share of Vision rows the paper stored at Vision time + offset with the same value, and the median / max relative gap
    (the API rounds the ratio to 4 decimals and its OI is a separate snapshot, so the matching offset shows as a tiny gap, not equality)."""
    out = {}
    for off in OFFSETS + (-60, 60):
        gaps = []
        for t, v in zip(vt, vv):
            x = stored.get(int(t) + off * MIN)
            if x is not None and v:
                gaps.append(abs(x / v - 1))
        gaps.sort()
        out[str(off)] = dict(compared=len(gaps), equal_share=round(sum(g <= 1e-9 for g in gaps) / len(gaps), 4) if gaps else None,
                             median_rel_gap=gaps[len(gaps) // 2] if gaps else None, max_rel_gap=gaps[-1] if gaps else None)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("out")
    ap.add_argument("--from", dest="lo", default="2026-10-01")
    ap.add_argument("--to", dest="hi", default="2026-10-29")
    a = ap.parse_args()
    state, out = Path(a.state), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(a.lo, a.hi, freq="D")]
    res = dict(schema_version="lookahead_recon_v1", days=[days[0], days[-1]], ratio={}, kline={}, oi={}, decisions={})
    decisions = [json.loads(x) for x in (state / "crowd_paper/decisions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    for s in cp.SYMBOLS:
        st = cp.load_store(state / "crowd_paper", s)
        m = pd.concat([vision("metrics", s, d) for d in days])
        k = pd.concat([vision("klines", s, d) for d in days])
        mt, kt = utc_ms(m["create_time"]), k["open_time"].astype("int64")
        res["ratio"][s] = offset_scan(mt, m["count_long_short_ratio"].astype(float), st["ratio"])
        res["kline"][s] = offset_scan(kt, k["close"].astype(float), st["kline"])
        oi = pd.read_parquet(state / f"crowd_paper/k2c4/store/oi_{s}.parquet")
        oi_store = dict(zip(utc_ms(oi["timestamp"]).tolist(), oi["sum_open_interest"].astype(float)))
        hourly = m[pd.to_datetime(m["create_time"], utc=True).dt.minute == 0]
        res["oi"][s] = offset_scan(utc_ms(hourly["create_time"]), hourly["sum_open_interest"].astype(float), oi_store)
        # decision replay on Vision inputs (research conventions): ratio at create_time + 5 min, close keyed by open time
        lo = int(pd.Timestamp(days[0], tz="UTC").timestamp() * 1000)
        rs = copy.deepcopy(st)
        rs["ratio"] = {t: v for t, v in st["ratio"].items() if t < lo}
        rs["ratio"].update({int(t) + 5 * MIN: float(v) for t, v in zip(mt, m["count_long_short_ratio"]) if pd.notna(v)})
        rs["kline"] = {t: v for t, v in st["kline"].items() if t < lo}
        rs["kline"].update({int(t): float(v) for t, v in zip(kt, k["close"])})
        hi = int(pd.Timestamp(days[-1], tz="UTC").timestamp() * 1000) + cp.DAY
        rows = {r["t"]: r for r in cp.frame(rs, hi)}
        cmp = []
        for d in decisions:
            t = cp.ms_iso(d["time"])
            if d["symbol"] != s or t >= hi - cp.H or t not in rows:
                continue
            side, w = cp.decide(rows[t])
            z = rows[t]["z24"]
            cmp.append(dict(time=d["time"], z24_paper=d["z24"], z24_vision=None if z is None else round(z, 4), side_paper=d["side"], side_vision=side,
                            w_paper=d["CROWD_MA200"], w_vision=w))
        res["decisions"][s] = dict(n=len(cmp), side_equal=sum(c["side_paper"] == c["side_vision"] for c in cmp),
                                   weight_equal=sum(c["w_paper"] == c["w_vision"] for c in cmp),
                                   max_abs_z24_diff=max((abs(c["z24_paper"] - c["z24_vision"]) for c in cmp if c["z24_vision"] is not None and c["z24_paper"] is not None), default=None),
                                   rows=cmp)
        print(s, "ratio", res["ratio"][s], "\n  kline", res["kline"][s], "\n  oi", res["oi"][s],
              "\n  decisions", {k: v for k, v in res["decisions"][s].items() if k != "rows"}, flush=True)
    (out / "lookahead_recon.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
