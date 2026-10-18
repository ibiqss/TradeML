"""Daily dealer gamma exposure (GEX) from the full Deribit option trade history, BTC and ETH.

Plan: analysis/reports/gamma_20261018/PLAN_dealer_gamma.md (commit 5d66b2ad). Taker = customer, maker = dealer; dealer position per instrument =
-(cumulative taker buys - taker sells) since 2022-01-01; instruments already trading on 2022-01-01..03 (pre-listed, incomplete inventory) excluded.
At each 00:00 UTC: Black-Scholes gamma (r = 0, instrument's last trade iv, spot = last index price, expiry 08:00 UTC);
GEX = sum(dealer position * gamma * S^2 * 0.01) in USD per 1% move; GEX0 = expiries within 24h. Row known_at = 00:00 of the next day.
Usage: python tools/deribit_gex.py OUT_DIR
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from deribit_daily_features import MON, PAT, SNAP  # noqa: E402

YEAR = 365 * 86400.0
SKIP_UNTIL = pd.Timestamp("2022-01-04", tz="UTC")


def parse(names):
    p = pd.Series(names).str.extract(PAT)
    ok = p[0].notna().to_numpy()
    exp = pd.to_datetime(p[0].str.zfill(2) + p[1].map(lambda m: f"{MON.get(m, 0):02d}") + "20" + p[2], format="%d%m%Y", utc=True, errors="coerce") + pd.Timedelta(hours=8)
    K = pd.to_numeric(p[3].str.replace("d", "."), errors="coerce")
    return {n: (e, k) for n, e, k, o in zip(names, exp, K, ok) if o and pd.notna(e) and pd.notna(k)}


def run(cur):
    files = sorted((SNAP / cur).glob("*.parquet"))
    info, pos, iv, excluded, rows = {}, {}, {}, set(), []
    for path in files:
        day = pd.Timestamp(path.stem, tz="UTC")
        t = day + pd.Timedelta(days=1)
        f = pd.read_parquet(path, columns=["timestamp", "instrument_name", "direction", "iv", "index_price", "amount"])
        if not f.empty:
            new = [n for n in f["instrument_name"].unique() if n not in info]
            info.update(parse(new))
            for n in new:
                info.setdefault(n, None)
            if day < SKIP_UNTIL:
                excluded.update(f["instrument_name"].unique())
            f = f.sort_values("timestamp")
            sgn = np.where(f["direction"].to_numpy() == "buy", 1.0, -1.0) * f["amount"].to_numpy(float)
            for n, v in pd.Series(sgn).groupby(f["instrument_name"].to_numpy()).sum().items():
                pos[n] = pos.get(n, 0.0) + v
            last = f.dropna(subset=["iv"]).groupby("instrument_name")["iv"].last()
            iv.update(last.to_dict())
            S = float(f["index_price"].iloc[-1])
        elif not rows:
            continue
        else:
            S = rows[-1]["S"]
        names = [n for n in pos if info.get(n) is not None and info[n][0] > t and n not in excluded and n in iv]
        for n in [n for n in pos if info.get(n) is not None and info[n][0] <= t]:
            pos.pop(n, None)
            iv.pop(n, None)
        if not names:
            continue
        E = np.array([(info[n][0] - t).total_seconds() / YEAR for n in names])
        K = np.array([info[n][1] for n in names], float)
        sig = np.array([iv[n] for n in names], float) / 100
        q = -np.array([pos[n] for n in names], float)  # dealer position (coins)
        good = (sig > 0) & np.isfinite(sig) & (K > 0)
        with np.errstate(all="ignore"):
            d1 = (np.log(S / K) + 0.5 * sig ** 2 * E) / (sig * np.sqrt(E))
            gam = np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) / (S * sig * np.sqrt(E))
        dg = np.where(good & np.isfinite(gam), q * gam * S * S * 0.01, 0.0)
        near = E * 365 <= 1.0
        call = np.array([n.endswith("-C") for n in names])
        rows.append(dict(known_at=t, S=S, gex=float(dg.sum()), gex0=float(dg[near].sum()), gex_rest=float(dg[~near].sum()),
                         gex_calls=float(dg[call].sum()), gex_puts=float(dg[~call].sum()), n_live=int(good.sum()),
                         dealer_net_coins=float(q[good].sum()), gross_coins=float(np.abs(q[good]).sum())))
    d = pd.DataFrame(rows)
    print(cur, len(d), d["known_at"].min(), d["known_at"].max(), flush=True)
    return cur, d


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as ex:
        for cur, d in ex.map(run, ("BTC", "ETH")):
            d.to_parquet(out / f"{cur}_gex_daily.parquet", index=False)


if __name__ == "__main__":
    main()
