"""Intraday maker feasibility: markout of passive fills from Binance USD-M aggTrades (plan analysis/reports/maker_markout_20261111/PLAN_maker_markout.md).
Usage: python tools/maker_markout.py download
       python tools/maker_markout.py run OUT_DIR
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
DAYS = ("2025-11-30", "2025-12-16", "2026-01-07", "2026-02-28", "2026-03-28", "2026-04-26", "2026-05-03", "2026-06-21", "2026-07-02", "2026-08-02", "2026-09-24", "2026-10-12")
BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades"
STORE = ROOT / "data/snapshots/binance_aggtrades_20261111"
HORIZONS_MS = (1000, 10000, 60000)
MAKER_FEE_BPS = 1.8
COLS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


# ------------------------------------------------------------------ pure parts
def markouts(t_ms, price, qty, buyer_maker, horizons=HORIZONS_MS, through_ms=1000):
    """Notional-weighted maker markout in bps for all fills (A) and for fills that price traded through within `through_ms` (B).
    t_ms must be sorted. Maker side: +1 when the passive side bought (buyer is maker), -1 when it sold."""
    t, p, q = np.asarray(t_ms, np.int64), np.asarray(price, float), np.asarray(qty, float)
    side = np.where(np.asarray(buyer_maker, bool), 1.0, -1.0)
    w = p * q
    # price at t + h: last trade at or before that time
    out = {}
    # trade-through within through_ms: min / max of later prices in the window
    end = np.searchsorted(t, t + through_ms, side="right")
    run_min, run_max = _window_extremes(p, end)
    through = np.where(side > 0, run_min < p, run_max > p)
    for h in horizons:
        j = np.searchsorted(t, t + h, side="right") - 1
        valid = t + h <= t[-1]
        m = side * (p[j] / p - 1) * 1e4
        out[h] = dict(A=_wmean(m, w, valid), B=_wmean(m, w, valid & through), n_A=int(valid.sum()), n_B=int((valid & through).sum()))
    return out


def _wmean(x, w, mask):
    return float((x[mask] * w[mask]).sum() / w[mask].sum()) if mask.any() else float("nan")


def _window_extremes(p, end):
    """For each i, min and max of p over (i, end[i]) (later trades only)."""
    n = len(p)
    mn, mx = np.full(n, np.inf), np.full(n, -np.inf)
    # sparse-table range queries
    k = max(1, int(np.ceil(np.log2(n + 1))))
    lo, hi = [p.copy()], [p.copy()]
    for j in range(1, k):
        s = 1 << (j - 1)
        a, b = lo[-1], hi[-1]
        lo.append(np.minimum(a, np.r_[a[s:], np.full(s, np.inf)]))
        hi.append(np.maximum(b, np.r_[b[s:], np.full(s, -np.inf)]))
    start = np.arange(n) + 1
    length = end - start
    ok = length > 0
    lg = np.zeros(n, int)
    lg[ok] = np.floor(np.log2(length[ok])).astype(int)
    for j in np.unique(lg[ok]):
        idx = np.flatnonzero(ok & (lg == j))
        s, e = start[idx], end[idx] - (1 << j)
        mn[idx] = np.minimum(lo[j][s], lo[j][e])
        mx[idx] = np.maximum(hi[j][s], hi[j][e])
    return mn, mx


def read_zip(raw):
    """aggTrades CSV inside a zip, with or without a header row."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = z.namelist()[0]
        head = z.open(name).readline().decode()
        d = pd.read_csv(z.open(name), header=0 if head.startswith("agg_trade_id") else None)
    d.columns = COLS
    d["is_buyer_maker"] = d["is_buyer_maker"].astype(str).str.lower().eq("true")
    return d.sort_values(["transact_time", "agg_trade_id"])


def checksum_ok(raw, text):
    return hashlib.sha256(raw).hexdigest() == text.split()[0].strip().lower()


def verdict(per_coin):
    """per_coin: {symbol: {"A10", "A60", "B10", "days_above"}}."""
    good = [s for s, v in per_coin.items() if v["A10"] > MAKER_FEE_BPS and v["A60"] > MAKER_FEE_BPS and v["B10"] > 0 and v["days_above"] >= 9]
    return ("FIZIBIL" if len(good) >= 2 else "FIZIBIL_DEGIL"), good


# ------------------------------------------------------------------ io
def download():
    from data.binance_vision import fetch_zip_bytes
    STORE.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for s in SYMBOLS:
        for d in DAYS:
            out = STORE / f"{s}-aggTrades-{d}.zip"
            url = f"{BASE}/{s}/{s}-aggTrades-{d}.zip"
            if not out.exists():
                raw = fetch_zip_bytes(url)
                chk = fetch_zip_bytes(url + ".CHECKSUM").decode()
                if not checksum_ok(raw, chk):
                    raise SystemExit(f"checksum mismatch {url}")
                out.write_bytes(raw)
            manifest[out.name] = dict(url=url, bytes=out.stat().st_size, sha256=hashlib.sha256(out.read_bytes()).hexdigest())
            print(out.name, round(out.stat().st_size / 1e6, 1), "MB", flush=True)
    (STORE / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "maker_markout.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    rows = []
    for s in SYMBOLS:
        for d in DAYS:
            t = read_zip((STORE / f"{s}-aggTrades-{d}.zip").read_bytes())
            m = markouts(t["transact_time"].to_numpy(), t["price"].to_numpy(), t["quantity"].to_numpy(), t["is_buyer_maker"].to_numpy())
            rows.append(dict(symbol=s, day=d, trades=len(t), **{f"{k}_{h // 1000}s": v[k] for h, v in m.items() for k in ("A", "B", "n_B")}))
            print(s, d, rows[-1], flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(out / "days.csv", index=False)
    per = {}
    for s, g in T.groupby("symbol"):
        tt = lambda x: float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if x.std(ddof=1) > 0 else float("nan")  # noqa: E731
        per[s] = dict(A1=round(float(g["A_1s"].mean()), 3), A10=round(float(g["A_10s"].mean()), 3), A60=round(float(g["A_60s"].mean()), 3), B1=round(float(g["B_1s"].mean()), 3), B10=round(float(g["B_10s"].mean()), 3), B60=round(float(g["B_60s"].mean()), 3),
                      t_A10=round(tt(g["A_10s"]), 2), days_above=int((g["A_10s"] > MAKER_FEE_BPS).sum()), median_trades=int(g["trades"].median()), share_through=round(float((g["n_B_10s"] / g["trades"]).mean()), 3))
    v, good = verdict(per)
    path.write_text(json.dumps(dict(schema_version="maker_markout_v1", maker_fee_bps=MAKER_FEE_BPS, verdict=v, coins_passing=good, per_coin=per), indent=1), encoding="utf-8")
    print(json.dumps(dict(verdict=v, per_coin=per)), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["download"]:
        download()
    elif sys.argv[1:2] == ["run"]:
        run(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
