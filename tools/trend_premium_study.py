"""DESCRIPTIVE: is crypto trend a beta-aware risk premium on BTC/ETH/SOL? (not a registered run, not evidence)

Specification fixed from the time-series-momentum literature before running, not searched:
* signal at a UTC day close: mean of sign(past return) over 7/14/28/56 days (an ensemble in [-1, 1]);
* per-coin weight = signal x TARGET_VOL / ex-ante vol (EWMA of daily returns, span 30, annualized x sqrt(365)),
  capped at MAX_LEVERAGE notional; the portfolio holds the three coins with equal risk budgets (1/3 each);
* the weight decided at day d's close is held over day d+1 (close-to-close; a 1-day-late variant tests timing);
* costs: COST_BPS_PER_SIDE on |turnover|; funding: daily settled funding paid by longs / received by shorts
  where it exists (BTC/ETH funding is only available locally from 2023-08-31; before that it is 0 and flagged).

Variants: long/short TSMOM, long-only TSMOM, vol-targeted buy-and-hold (signal = 1). Reported per variant:
annual return/vol, Sharpe, max drawdown, beta and alpha against the equal-weight 3-coin market, by year,
and the average return in the market's down vs up months (trend as "crisis convexity").
Window: data from 2022-01-01 (indicator warm-up inside 2022), evaluation 2022-03-01 .. 2026-10-08.

Usage: python tools/trend_premium_study.py OUT_DIR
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
DATA_START, EVAL_START, END = "2022-01-01", "2022-03-01", "2026-10-08"
LOOKBACKS = (7, 14, 28, 56)
TARGET_VOL, MAX_LEVERAGE, VOL_SPAN = 0.15, 2.0, 30
COST_BPS_PER_SIDE = 10.0
FUNDING_FROM = {"BTC": "2023-08-31", "ETH": "2023-08-31", "SOL": "2020-09-13"}


def load():
    closes, funding = {}, {}
    for s in SYMBOLS:
        h = pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet")
        h.index = pd.to_datetime(h["timestamp"], utc=True)
        h = h.sort_index()
        h = h[(h.index >= pd.Timestamp(DATA_START, tz="UTC")) & (h.index < pd.Timestamp(END, tz="UTC"))]
        # daily close = close of the 23:00 bar, labelled by its UTC date
        daily = h["close"].astype(float).resample("1D").last()
        closes[s] = daily
        f = pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet")
        f.index = pd.to_datetime(f["timestamp"], utc=True)
        rates = f["funding_rate"].astype(float).sort_index()
        # funding settled during day d+1 (UTC) belongs to the position held over day d+1
        funding[s] = rates.groupby(rates.index.floor("D")).sum()
    index = closes["BTC"].index
    for s in SYMBOLS:
        index = index.intersection(closes[s].index)
    return {s: c.loc[index] for s, c in closes.items()}, funding


def weights(close, variant):
    returns = close.pct_change()
    signal = sum(np.sign(close / close.shift(L) - 1) for L in LOOKBACKS) / len(LOOKBACKS)
    if variant == "long_only":
        signal = signal.clip(lower=0)
    elif variant == "buy_and_hold":
        signal = signal * 0 + 1
    vol = returns.ewm(span=VOL_SPAN, min_periods=VOL_SPAN).std() * math.sqrt(365)
    return (signal * TARGET_VOL / vol).clip(-MAX_LEVERAGE, MAX_LEVERAGE)


def portfolio(closes, funding, variant, lag=1):
    legs = []
    for s in SYMBOLS:
        close = closes[s]
        r = close.pct_change()
        w = weights(close, variant).shift(lag)  # decided at a close, held over the next day(s)
        turnover = w.diff().abs()
        cash = funding[s].reindex(close.index).fillna(0.0)
        legs.append(pd.DataFrame(dict(price=w * r, cost=-turnover * COST_BPS_PER_SIDE / 1e4, funding=-w * cash, weight=w)))
    total = sum(leg[["price", "cost", "funding"]] for leg in legs) / len(SYMBOLS)
    gross_weight = sum(leg["weight"].abs() for leg in legs) / len(SYMBOLS)
    net_weight = sum(leg["weight"] for leg in legs) / len(SYMBOLS)
    frame = total.assign(net=total.sum(axis=1), gross_exposure=gross_weight, net_exposure=net_weight)
    return frame[frame.index >= pd.Timestamp(EVAL_START, tz="UTC")].dropna()


def newey_west_t(y, x, lags=5):
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    XtX = np.linalg.inv(X.T @ X)
    cov = XtX @ S @ XtX
    return beta, beta / np.sqrt(np.diag(cov))


def stats(daily, market):
    r = daily["net"]
    equity = (1 + r).cumprod()
    drawdown = float((equity / equity.cummax() - 1).min())
    ann = float(r.mean() * 365)
    vol = float(r.std(ddof=1) * math.sqrt(365))
    aligned = pd.concat([r, market], axis=1, join="inner").dropna()
    beta, t = newey_west_t(aligned.iloc[:, 0].to_numpy(), aligned.iloc[:, 1].to_numpy())
    months = aligned.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    down, up = months[months.iloc[:, 1] < 0], months[months.iloc[:, 1] >= 0]
    years = {str(y): dict(return_pct=float(((1 + g).prod() - 1) * 100), market_pct=float(((1 + market.loc[g.index]).prod() - 1) * 100))
             for y, g in r.groupby(r.index.year)}
    return dict(annual_return_pct=100 * ann, annual_vol_pct=100 * vol, sharpe=ann / vol if vol else None,
                max_drawdown_pct=100 * drawdown, total_return_pct=float((equity.iloc[-1] - 1) * 100),
                beta_to_market=float(beta[1]), alpha_annual_pct=float(beta[0] * 365 * 100), alpha_t_newey_west=float(t[0]),
                market_down_months=int(len(down)), avg_return_in_down_months_pct=float(down.iloc[:, 0].mean() * 100),
                avg_market_in_down_months_pct=float(down.iloc[:, 1].mean() * 100),
                avg_return_in_up_months_pct=float(up.iloc[:, 0].mean() * 100),
                cost_drag_annual_pct=float(daily["cost"].mean() * 365 * 100), funding_annual_pct=float(daily["funding"].mean() * 365 * 100),
                avg_gross_exposure=float(daily["gross_exposure"].mean()), avg_net_exposure=float(daily["net_exposure"].mean()),
                by_year=years)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    closes, funding = load()
    market = sum(closes[s].pct_change() for s in SYMBOLS) / len(SYMBOLS)
    market = market[market.index >= pd.Timestamp(EVAL_START, tz="UTC")]
    variants = {"tsmom_long_short": ("long_short", 1), "tsmom_long_short_1day_late": ("long_short", 2),
                "tsmom_long_only": ("long_only", 1), "vol_target_buy_and_hold": ("buy_and_hold", 1)}
    results = {name: stats(portfolio(closes, funding, variant, lag), market) for name, (variant, lag) in variants.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema_version="trend_premium_study_v1", status="DESCRIPTIVE_NOT_EVIDENCE",
                   window=dict(data_start=DATA_START, evaluation_start=EVAL_START, end_exclusive=END),
                   specification=dict(lookbacks_days=LOOKBACKS, target_vol=TARGET_VOL, max_leverage=MAX_LEVERAGE, vol_span_days=VOL_SPAN,
                                      cost_bps_per_side=COST_BPS_PER_SIDE, funding_available_from=FUNDING_FROM),
                   market="equal-weight daily return of BTC/ETH/SOL", results=results)
    (out / "trend_premium_study.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    keys = [("annual_return_pct", "yıllık getiri %"), ("annual_vol_pct", "yıllık vol %"), ("sharpe", "Sharpe"),
            ("max_drawdown_pct", "maks. DD %"), ("beta_to_market", "beta"), ("alpha_annual_pct", "alpha %/yıl"),
            ("alpha_t_newey_west", "alpha t (NW)"), ("avg_return_in_down_months_pct", "düşen aylarda ort. %"),
            ("avg_return_in_up_months_pct", "yükselen aylarda ort. %"), ("cost_drag_annual_pct", "maliyet %/yıl"),
            ("funding_annual_pct", "funding %/yıl"), ("avg_gross_exposure", "ort. brüt maruziyet"), ("avg_net_exposure", "ort. net maruziyet")]
    names = list(results)
    lines = [f"# Trend risk primi — betimsel ({EVAL_START} → {END})", "",
             "| ölçü | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for key, label in keys:
        lines.append(f"| {label} | " + " | ".join(f"{results[n][key]:.2f}" for n in names) + " |")
    years = sorted(results[names[0]]["by_year"])
    lines += ["", "| yıl | piyasa % | " + " | ".join(names) + " |", "|---|---:|" + "---:|" * len(names)]
    for y in years:
        lines.append(f"| {y} | {results[names[0]]['by_year'][y]['market_pct']:.1f} | "
                     + " | ".join(f"{results[n]['by_year'][y]['return_pct']:.1f}" for n in names) + " |")
    (out / "trend_premium_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("market down months:", results[names[0]]["market_down_months"], "avg market in them %:", round(results[names[0]]["avg_market_in_down_months_pct"], 2))


if __name__ == "__main__":
    main()
