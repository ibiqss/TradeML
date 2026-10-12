"""EXPLORATION: does a walk-forward ridge over ALL past-only features forecast 24h returns? (not evidence)

Every single-rule screen on these coins came back empty; this asks whether a linear combination of the
individually weak features carries information. Fixed before running (no feature/penalty search):

features at an hourly close t (per symbol, each z-scored on its trailing 720 h, shifted so the bar's own
value is not in its normalizer): returns 1/4/24/72/168 h, 24h/168h realized-vol ratio, position in the
72 h range, 6/24 h signed taker quote-flow ratio (1h klines), 24 h quote volume vs 30 d, OI change 24/72 h,
top-trader long/short ratio level and 24 h change, taker long/short volume ratio 24 h mean (metrics,
usable from their create_time + 5 min). Funding/premium are excluded (BTC/ETH funding absent before 2023-08).
target: open[t+1] -> open[t+25] return (bps), pooled across symbols.
walk-forward: refit at each month start M on every row whose label is complete before M (t + 25 h < M),
expanding from 2022-01; ridge penalty RIDGE on standardized features, intercept unpenalized.
out of sample: 2023-01 .. 2026-10 (2022 is training only).

Reported: monthly Spearman IC (mean, t over months), and a daily trade at the 00 UTC close per coin:
side = sign(prediction) when |prediction| > COST_BPS (else flat), hold 24 h, 20 bps round trip; also the
same with the prediction made 24 h earlier (timing check) and buy-and-hold.

Usage: python tools/ridge_walkforward_screen.py OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/refresh_20261008"
SYMBOLS = ("BTC", "ETH", "SOL")
DATA_START, OOS_START, END = "2022-01-01", "2023-01-01", "2026-10-08"
HORIZON, NORM, RIDGE, COST_BPS = 24, 720, 100.0, 20.0


def features(symbol):
    k = pd.read_parquet(SNAP / f"historical/{symbol}USDT_1h.parquet")
    k.index = pd.to_datetime(k["timestamp"], utc=True)
    k = k.sort_index()
    k = k[(k.index >= pd.Timestamp(DATA_START, tz="UTC") - pd.Timedelta(days=60)) & (k.index < pd.Timestamp(END, tz="UTC"))]
    c, o = k["close"].astype(float), k["open"].astype(float)
    r1 = c.pct_change()
    raw = {f"ret{h}": c.pct_change(h) for h in (1, 4, 24, 72, 168)}
    raw["vol_ratio"] = r1.rolling(24).std() / r1.rolling(168).std()
    hi, lo = k["high"].rolling(72).max(), k["low"].rolling(72).min()
    raw["range_pos"] = (c - lo) / (hi - lo)
    delta = k["taker_buy_quote_volume"] - k["taker_sell_quote_volume"]
    for h in (6, 24):
        raw[f"flow{h}"] = delta.rolling(h).sum() / k["quote_volume"].rolling(h).sum()
    raw["volume_ratio"] = k["quote_volume"].rolling(24).sum() / k["quote_volume"].rolling(720).mean() / 24
    m = pd.read_parquet(SNAP / f"futures_context/{symbol}USDT_metrics_5m.parquet")
    m.index = pd.to_datetime(m["create_time"], utc=True) + pd.Timedelta(minutes=5)
    m = m.sort_index()
    closes = k.index + pd.Timedelta(hours=1)
    cols = ["sum_open_interest", "sum_toptrader_long_short_ratio", "sum_taker_long_short_vol_ratio"]
    aligned = m[cols].astype(float).reindex(closes, method="ffill", tolerance=pd.Timedelta(minutes=30))
    aligned.index = k.index
    raw["oi24"] = aligned["sum_open_interest"].pct_change(24)
    raw["oi72"] = aligned["sum_open_interest"].pct_change(72)
    raw["toptrader"] = aligned["sum_toptrader_long_short_ratio"]
    raw["toptrader24"] = aligned["sum_toptrader_long_short_ratio"].diff(24)
    raw["taker_ls24"] = aligned["sum_taker_long_short_vol_ratio"].rolling(24).mean()
    frame = pd.DataFrame(raw).replace([np.inf, -np.inf], np.nan)
    mean = frame.rolling(NORM, min_periods=NORM // 2).mean().shift(1)
    std = frame.rolling(NORM, min_periods=NORM // 2).std().shift(1)
    z = ((frame - mean) / std).clip(-5, 5)
    target = (o.shift(-1 - HORIZON) / o.shift(-1) - 1) * 1e4
    z["target"] = target
    z["label_complete_at"] = k.index + pd.Timedelta(hours=HORIZON + 1)
    z["symbol"] = symbol
    return z[z.index >= pd.Timestamp(DATA_START, tz="UTC")]


def fit(X, y, ridge):
    Xc = np.column_stack([np.ones(len(X)), X])
    penalty = np.diag([0.0] + [ridge] * X.shape[1])
    return np.linalg.solve(Xc.T @ Xc + penalty, Xc.T @ y)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    data = pd.concat([features(s) for s in SYMBOLS]).sort_index()
    names = [c for c in data.columns if c not in {"target", "label_complete_at", "symbol"}]
    data = data.dropna(subset=names)
    months = pd.date_range(OOS_START, END, freq="MS", tz="UTC")
    predictions, coefficients = [], []
    for start, stop in zip(months, list(months[1:]) + [pd.Timestamp(END, tz="UTC")]):
        train = data[(data["label_complete_at"] < start) & data["target"].notna()]
        beta = fit(train[names].to_numpy(), train["target"].to_numpy(), RIDGE)
        coefficients.append(dict(month=start.strftime("%Y-%m"), train_rows=len(train), **dict(zip(["intercept", *names], beta.tolist()))))
        test = data[(data.index >= start) & (data.index < stop)]
        predictions.append(test.assign(prediction=beta[0] + test[names].to_numpy() @ beta[1:]))
    oos = pd.concat(predictions)
    scored = oos.dropna(subset=["target"])
    ic = scored.groupby(scored.index.to_period("M")).apply(lambda g: g["prediction"].rank().corr(g["target"].rank()))
    ic_t = float(ic.mean() / (ic.std(ddof=1) / math.sqrt(len(ic))))

    def daily(frame, lag_hours):
        rows = []
        for s in SYMBOLS:
            f = frame[frame["symbol"] == s]
            decision = f[f.index.hour == 23]  # the 23:00 bar closes at 00:00 UTC
            pred = f["prediction"].shift(lag_hours).reindex(decision.index)
            side = np.where(pred.abs() > COST_BPS, np.sign(pred), 0.0)
            gross = side * decision["target"]
            rows.append(pd.DataFrame(dict(gross=gross, net=gross - np.abs(side) * COST_BPS, traded=side != 0, bh=decision["target"]),
                                     index=decision.index))
        book = pd.concat(rows).dropna().groupby(level=0).mean()  # equal weight across the three coins
        def summary(x):
            x = x / 1e4
            return dict(annual_pct=float(x.mean() * 365 * 100), sharpe=float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if x.std() > 0 else None,
                        max_dd_pct=float((((1 + x).cumprod() / (1 + x).cumprod().cummax()) - 1).min() * 100))
        traded = pd.concat(rows)["traded"].mean()
        by_year = {str(y): float(g["net"].sum() / 1e4 * 100) for y, g in book.groupby(book.index.year)}
        return dict(net=summary(book["net"]), gross=summary(book["gross"]), buy_and_hold=summary(book["bh"]),
                    trade_share=float(traded), net_by_year_pct=by_year)
    result = dict(schema_version="ridge_walkforward_screen_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                  window=dict(data_start=DATA_START, oos_start=OOS_START, end_exclusive=END), features=names,
                  ridge=RIDGE, horizon_hours=HORIZON, cost_bps_roundtrip=COST_BPS,
                  monthly_rank_ic=dict(mean=float(ic.mean()), t=ic_t, months=int(len(ic)), positive_share=float((ic > 0).mean())),
                  daily_trade=daily(oos, 0), daily_trade_prediction_24h_late=daily(oos, 24),
                  last_coefficients=coefficients[-1])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ridge_walkforward_screen.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"features", "last_coefficients"}}, indent=1))
    print("largest |coef|:", sorted(((abs(v), k, round(v, 2)) for k, v in coefficients[-1].items() if k in names), reverse=True)[:6])


if __name__ == "__main__":
    main()
