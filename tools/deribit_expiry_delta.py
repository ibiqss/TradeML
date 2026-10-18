"""Z1 input: at 07:00 UTC each day, the dealer net delta (USD) of the Deribit options expiring at 08:00 that day, BTC and ETH.

Plan: analysis/reports/forced_flow_20261018/PLAN_forced_flow.md (commit e05d940c). Same inventory convention as tools/deribit_gex.py
(taker = customer, dealer position = -(cumulative taker buys - sells) since 2022-01-01, pre-listed instruments excluded).
Rows: day, S, D (dealer delta USD, all expiring), D_itm (in-the-money part), gross_usd (|dealer position| x S), n, friday.
Usage: python tools/deribit_expiry_delta.py OUT_DIR
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from deribit_daily_features import SNAP  # noqa: E402
from deribit_gex import SKIP_UNTIL, YEAR, parse  # noqa: E402

COLS = ["timestamp", "instrument_name", "direction", "iv", "index_price", "amount"]


def run(cur):
    info, pos, iv, excluded, rows = {}, {}, {}, set(), []

    def absorb(f):
        new = [n for n in f["instrument_name"].unique() if n not in info]
        info.update(parse(new))
        for n in new:
            info.setdefault(n, None)
        sgn = np.where(f["direction"].to_numpy() == "buy", 1.0, -1.0) * f["amount"].to_numpy(float)
        for n, v in pd.Series(sgn).groupby(f["instrument_name"].to_numpy()).sum().items():
            pos[n] = pos.get(n, 0.0) + v
        iv.update(f.dropna(subset=["iv"]).groupby("instrument_name")["iv"].last().to_dict())

    for path in sorted((SNAP / cur).glob("*.parquet")):
        day = pd.Timestamp(path.stem, tz="UTC")
        f = pd.read_parquet(path, columns=COLS).sort_values("timestamp")
        if f.empty:
            continue
        if day < SKIP_UNTIL:
            excluded.update(f["instrument_name"].unique())
        t7, t8 = day + pd.Timedelta(hours=7), day + pd.Timedelta(hours=8)
        pre = f[f["timestamp"] < t7]
        if len(pre):
            absorb(pre)
            S = float(pre["index_price"].iloc[-1])
            names = [n for n in pos if info.get(n) is not None and info[n][0] == t8 and n not in excluded and n in iv]
            if names:
                K = np.array([info[n][1] for n in names], float)
                sig = np.array([iv[n] for n in names], float) / 100
                q = -np.array([pos[n] for n in names], float)
                call = np.array([n.endswith("-C") for n in names])
                E = 1 / (365 * 24)
                with np.errstate(all="ignore"):
                    d1 = (np.log(S / K) + 0.5 * sig ** 2 * E) / (sig * np.sqrt(E))
                nd = ndtr(np.nan_to_num(d1))
                delta = np.where(call, nd, nd - 1)
                ok = np.isfinite(d1) & (sig > 0)
                dusd = np.where(ok, q * delta * S, 0.0)
                itm = np.where(call, S > K, S < K)
                rows.append(dict(day=day, S=S, D=float(dusd.sum()), D_itm=float(dusd[itm].sum()), gross_usd=float(np.abs(q[ok]).sum() * S),
                                 n=int(ok.sum()), friday=bool(day.dayofweek == 4)))
        post = f[f["timestamp"] >= t7]
        if len(post):
            absorb(post)
        for n in [n for n in pos if info.get(n) is not None and info[n][0] <= day + pd.Timedelta(days=1)]:
            if info[n][0] <= t8 + pd.Timedelta(hours=1):
                pos.pop(n, None)
                iv.pop(n, None)
    d = pd.DataFrame(rows)
    print(cur, len(d), "days; friday share", round(d["friday"].mean(), 2), "| median |D| $M", round(d["D"].abs().median() / 1e6, 1),
          "| friday median |D| $M", round(d.loc[d.friday, "D"].abs().median() / 1e6, 1), flush=True)
    return cur, d


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as ex:
        for cur, d in ex.map(run, ("BTC", "ETH")):
            d.to_parquet(out / f"{cur}_expiry_delta.parquet", index=False)


if __name__ == "__main__":
    main()
