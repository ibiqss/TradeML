"""Relative pricing: R1 volatility risk premium (Deribit DVOL vs realized), R2 quarterly basis vs perp funding (BTC coin-M).

Plan: analysis/strategy_factory/ideas/relative_pricing_20261014/PLAN.md (commit 0f6c39d0), written before results.
Previously inspected history; descriptive / discovery only. Option fees, delta hedging, margin and fills are NOT modelled.
Usage: python tools/relative_pricing.py OUT_DIR
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.validation.staged_gates import newey_west_se  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261011"
NEW = ROOT / "data/snapshots/newdata_20261012"
H = pd.Timedelta(hours=1)
RF_USD = 4.5  # % per year, assumption for comparison only


def utc(x):
    t = pd.to_datetime(x)
    return t.dt.tz_localize("UTC") if getattr(t.dt, "tz", None) is None else t.dt.tz_convert("UTC")


def spot(s):
    d = pd.read_parquet(SNAP / f"spot_historical/{s}USDT_1h.parquet", columns=["timestamp", "close"])
    return pd.Series(d["close"].astype(float).to_numpy(), index=utc(d["timestamp"]) + H).sort_index()


# ---------------------------------------------------------------- R1
def r1(s):
    px = spot(s)
    dv = pd.read_parquet(NEW / f"deribit/{s}_dvol_1h.parquet", columns=["timestamp", "close"])
    iv = pd.Series(dv["close"].astype(float).to_numpy(), index=utc(dv["timestamp"]) + H).sort_index()
    idx = px.index
    r = np.log(px).diff()
    r2 = (r ** 2).fillna(0.0)
    fwd = r2[::-1].rolling(720, min_periods=700).sum()[::-1].shift(-1)
    rv_f = np.sqrt(fwd * 365 / 30) * 100
    rv_p = np.sqrt(r2.rolling(720, min_periods=700).sum() * 365 / 30) * 100
    df = pd.DataFrame(dict(iv=iv.reindex(idx, method="ffill", limit=2), rv_f=rv_f, rv_p=rv_p, px=px))
    df["iv_pct"] = df["iv"].rolling(365 * 24, min_periods=90 * 24).rank(pct=True)
    df["ret30"] = np.log(df["px"] / df["px"].shift(720))
    df["payoff"] = (df["iv"] ** 2 - df["rv_f"] ** 2) / (2 * df["iv"])
    df["spread"] = df["iv"] - df["rv_f"]
    d = df[df.index.hour == 0].dropna(subset=["iv", "rv_f", "rv_p", "payoff"])
    # non-overlapping 30-day periods (consecutive 30-day steps from the first valid 00:00 UTC day; not calendar-month starts)
    starts, last = [], None
    for t in d.index:
        if last is None or t >= last + pd.Timedelta(days=30):
            starts.append(t)
            last = t
    m = d.loc[starts]

    def stats(x, overlap=None):
        if len(x) < 3:
            return dict(n=int(len(x)))
        out = dict(n=int(len(x)), mean_payoff_volpts=round(float(x["payoff"].mean()), 2), median_payoff_volpts=round(float(x["payoff"].median()), 2),
                   mean_iv_minus_rv=round(float(x["spread"].mean()), 2), positive_share=round(float((x["payoff"] > 0).mean()), 3),
                   payoff_over_iv_mean=round(float((x["payoff"] / x["iv"]).mean()), 3))
        if overlap is None:
            out["sharpe_per_year"] = round(float(x["payoff"].mean() / x["payoff"].std() * math.sqrt(12)), 2)
        return out
    se = newey_west_se(d["payoff"].to_numpy(), lags=30)
    res = dict(window=[str(d.index.min()), str(d.index.max())],
               non_overlapping_monthly=stats(m), daily_overlapping=dict(stats(d, overlap=True), nw_t=round(float(d["payoff"].mean() / se), 2) if se else None),
               worst5=[dict(start=str(t.date()), iv=round(float(v.iv), 1), rv=round(float(v.rv_f), 1), payoff=round(float(v.payoff), 1))
                       for t, v in m.nsmallest(5, "payoff").iterrows()],
               by_year={str(y): stats(g) for y, g in m.groupby(m.index.year)})
    cond = {}
    for name, mask in (("iv_pct_low", m["iv_pct"] < 1 / 3), ("iv_pct_mid", (m["iv_pct"] >= 1 / 3) & (m["iv_pct"] < 2 / 3)), ("iv_pct_high", m["iv_pct"] >= 2 / 3),
                       ("iv_above_past_rv", m["iv"] > m["rv_p"]), ("iv_below_past_rv", m["iv"] <= m["rv_p"]),
                       ("after_up_month", m["ret30"] > 0), ("after_down_month", m["ret30"] <= 0)):
        cond[name] = stats(m[mask.fillna(False)])
    res["conditional_monthly"] = cond
    res["rule_sell_only_if_iv_above_past_rv"] = dict(rule=stats(m[m["iv"] > m["rv_p"]]), unconditional=stats(m))
    daily_rule = d[d["iv"] > d["rv_p"]]
    se2 = newey_west_se(daily_rule["payoff"].to_numpy(), lags=30)
    res["rule_daily_overlapping"] = dict(stats(daily_rule, overlap=True), nw_t=round(float(daily_rule["payoff"].mean() / se2), 2) if se2 else None)
    return res


# ---------------------------------------------------------------- R2
def r2_basis():
    s = spot("BTC")
    fr = pd.read_parquet(SNAP / "futures_context/BTCUSDT_funding.parquet", columns=["timestamp", "funding_rate"])
    fund = pd.Series(fr["funding_rate"].astype(float).to_numpy(), index=utc(fr["timestamp"]).dt.floor("h")).groupby(level=0).sum().sort_index()
    fcum = fund.cumsum()
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data/delivery_futures/BTCUSD_*_1h.parquet"))):
        code = re.search(r"BTCUSD_(\d{6})_", f).group(1)
        expiry = pd.Timestamp(f"20{code[:2]}-{code[2:4]}-{code[4:6]} 08:00", tz="UTC")
        d = pd.read_parquet(f, columns=["timestamp", "close"])
        F = pd.Series(d["close"].astype(float).to_numpy(), index=utc(d["timestamp"]) + H).sort_index()
        F = F[F.index < expiry]
        F = F[F.index.hour == 8]
        S = s.reindex(F.index)
        days = (expiry - F.index).total_seconds() / 86400
        ok = (days >= 7) & S.notna()
        F, S, days = F[ok], S[ok], days[ok]
        def fsum(lo, hi):
            a = fcum.asof(lo) if lo >= fcum.index[0] else 0.0
            b = fcum.asof(hi)
            return float(b - a)
        for t, fv, sv, dl in zip(F.index, F.to_numpy(), S.to_numpy(), days):
            realized = fsum(t, expiry) * 365 / dl * 100
            trail = fsum(t - pd.Timedelta(days=30), t) * 365 / 30 * 100
            rows.append(dict(contract=code, t=t, days_left=float(dl), basis_ann=(fv / sv - 1) * 365 / dl * 100, basis_raw=(fv / sv - 1) * 100,
                             realized_funding_ann=realized, trailing30_funding_ann=trail))
    p = pd.DataFrame(rows)
    # S1: is the basis an unbiased predictor of realised funding? OLS with contract-clustered SE
    X = np.column_stack([np.ones(len(p)), p["basis_ann"]])
    y = p["realized_funding_ann"].to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    inv = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[g.index].T @ e[g.index], X[g.index].T @ e[g.index]) for _, g in p.groupby("contract"))
    G = p["contract"].nunique()
    V = inv @ meat @ inv * G / (G - 1)
    se = np.sqrt(np.diag(V))
    res = dict(contracts=int(G), daily_obs=int(len(p)),
               S1_realized_on_basis=dict(intercept=round(float(b[0]), 2), slope=round(float(b[1]), 3), se=[round(float(x), 3) for x in se],
                                         mean_basis_ann=round(float(p["basis_ann"].mean()), 2), mean_realized_funding_ann=round(float(p["realized_funding_ann"].mean()), 2),
                                         mean_basis_minus_realized=round(float((p["basis_ann"] - p["realized_funding_ann"]).mean()), 2)))
    # S2 / S3 at ~60 days to expiry, one entry per contract
    entries = p.loc[p.groupby("contract")["days_left"].apply(lambda x: (x - 60).abs().idxmin())]
    out = []
    for _, e_ in entries.iterrows():
        dl = e_["days_left"]
        s2 = e_["basis_ann"] - e_["realized_funding_ann"]
        out.append(dict(contract=e_["contract"], entry=str(e_["t"].date()), days_left=round(dl, 1), basis_ann=round(e_["basis_ann"], 2),
                        realized_funding_ann=round(e_["realized_funding_ann"], 2), trailing30_funding_ann=round(e_["trailing30_funding_ann"], 2),
                        S2_spread_pnl_ann_gross=round(s2, 2), S2_ann_net_30bps=round(s2 - 0.30 * 365 / dl, 2), S2_ann_net_60bps=round(s2 - 0.60 * 365 / dl, 2),
                        S3_carry_ann_net_30bps=round(e_["basis_ann"] - 0.30 * 365 / dl, 2), S3_carry_ann_net_60bps=round(e_["basis_ann"] - 0.60 * 365 / dl, 2),
                        rule_enter_S2=bool(e_["basis_ann"] - e_["trailing30_funding_ann"] >= 2.0)))
    tab = pd.DataFrame(out)
    res["entries_60d"] = out
    res["S2_summary"] = dict(all=dict(n=int(len(tab)), mean_ann_net_30bps=round(float(tab["S2_ann_net_30bps"].mean()), 2), positive=int((tab["S2_ann_net_30bps"] > 0).sum())),
                             rule=dict(n=int(tab["rule_enter_S2"].sum()), mean_ann_net_30bps=round(float(tab.loc[tab["rule_enter_S2"], "S2_ann_net_30bps"].mean()), 2) if tab["rule_enter_S2"].any() else None,
                                       positive=int((tab.loc[tab["rule_enter_S2"], "S2_ann_net_30bps"] > 0).sum())))
    res["S3_summary"] = dict(mean_ann_net_30bps=round(float(tab["S3_carry_ann_net_30bps"].mean()), 2), min=round(float(tab["S3_carry_ann_net_30bps"].min()), 2),
                             max=round(float(tab["S3_carry_ann_net_30bps"].max()), 2), usd_risk_free_assumption=RF_USD,
                             excess_over_rf_mean=round(float(tab["S3_carry_ann_net_30bps"].mean() - RF_USD), 2))
    res["basis_by_year_ann"] = {str(y): round(float(g["basis_ann"].mean()), 2) for y, g in p.groupby(p["t"].dt.year)}
    res["realized_funding_by_year_ann"] = {str(y): round(float(g["realized_funding_ann"].mean()), 2) for y, g in p.groupby(p["t"].dt.year)}
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    res = dict(schema_version="relative_pricing_v1", plan_commit="0f6c39d0", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY",
               R1_volatility_risk_premium={s: r1(s) for s in ("BTC", "ETH")}, R2_quarterly_basis=r2_basis())
    out.mkdir(parents=True, exist_ok=True)
    (out / "relative_pricing.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()
