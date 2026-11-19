"""CROWD-F1 funding + open-interest confirmation overlay (plan analysis/reports/f1_fund_oi_confirm_20261119/PLAN_f1_fund_oi_confirm.md).

Per coin and 00:00 UTC decision t: full F1 target when the crowd side pays funding (last realised payment at or before t - 1h, at most 12h old)
and/or open interest rose (OI known at t - 1h > OI known at t - 25h, each at most 2h old); half otherwise; missing / stale / zero / tied data keep
the full target. The variant runs through the same book as the base (research_core.crowd: crowd_economics.coin_book, maker model).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

FAMILY = "f1_fund_oi_v1"
PLAN = "analysis/reports/f1_fund_oi_confirm_20261119/PLAN_f1_fund_oi_confirm.md"
COINS = ("BTC", "ETH", "SOL")
SNAP = ROOT / "data/snapshots/refresh_20261014/futures_context"
H = pd.Timedelta(hours=1)
FUND_MAX_AGE, OI_MAX_AGE = pd.Timedelta(hours=12), pd.Timedelta(hours=2)
VARIANTS = {"FUND_OI": ("fund", "oi"), "FUND_ONLY": ("fund",), "OI_ONLY": ("oi",)}


def _utc(x):
    t = pd.to_datetime(x)
    return t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")


def last_known(times, values, at, max_age):
    """Value of the last observation with times <= at and at - time <= max_age, else nan. times sorted ascending (UTC)."""
    tt = pd.DatetimeIndex(times).tz_convert("UTC").tz_convert(None).to_numpy().astype("datetime64[ns]")
    aa = pd.DatetimeIndex(at).tz_convert("UTC").tz_convert(None).to_numpy().astype("datetime64[ns]")
    i = np.searchsorted(tt, aa, side="right") - 1
    out = np.full(len(aa), np.nan)
    ok = i >= 0
    ii = i[ok]
    age = aa[ok] - tt[ii]
    v = values[ii].astype(float)
    v[age > np.timedelta64(max_age)] = np.nan
    out[ok] = v
    return out


def status(w, days, fund, oi, use):
    """Per day: ZERO (no F target), INDET (an input this rule uses is missing / stale / zero / tied), CONF, UNCONF."""
    at = pd.DatetimeIndex(days) - H
    fr = last_known(fund["t"], fund["rate"].to_numpy(), at, FUND_MAX_AGE)
    o1 = last_known(oi["t"], oi["oi"].to_numpy(), at, OI_MAX_AGE)
    o0 = last_known(oi["t"], oi["oi"].to_numpy(), at - pd.Timedelta(hours=24), OI_MAX_AGE)
    side = np.sign(np.asarray(w, float))
    out = []
    for k in range(len(days)):
        if side[k] == 0 or not np.isfinite(side[k]):
            out.append("ZERO")
            continue
        conf = True
        if "fund" in use:
            if not np.isfinite(fr[k]) or fr[k] == 0:
                out.append("INDET")
                continue
            conf &= (fr[k] > 0) if side[k] < 0 else (fr[k] < 0)  # short: the crowd is long and pays positive funding
        if "oi" in use:
            if not (np.isfinite(o1[k]) and np.isfinite(o0[k]) and o1[k] > 0 and o0[k] > 0) or o1[k] == o0[k]:
                out.append("INDET")
                continue
            conf &= o1[k] > o0[k]
        out.append("CONF" if conf else "UNCONF")
    return pd.Series(out, index=days)


def mult(st):
    return st.map(lambda x: 0.5 if x == "UNCONF" else 1.0)


def load_inputs(s):
    f = pd.read_parquet(SNAP / f"{s}USDT_funding.parquet", columns=["timestamp", "funding_rate"])
    fund = pd.DataFrame(dict(t=_utc(f["timestamp"]), rate=f["funding_rate"].astype(float))).dropna().sort_values("t").reset_index(drop=True)
    m = pd.read_parquet(SNAP / f"{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest"])
    oi = pd.DataFrame(dict(t=_utc(m["create_time"]) + pd.Timedelta(minutes=5), oi=pd.to_numeric(m["sum_open_interest"], errors="coerce")))
    return fund, oi.sort_values("t").reset_index(drop=True)


def book(weights):
    """F1-style daily book for per-coin daily targets {coin: Series} (same path as research_core._crowd)."""
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    L = rc.lab()
    parts, per = [], {}
    for s in COINS:
        n, _, _ = ce.coin_book(L.fr[s], weights[s], pd.Series(1 / 3, index=L.days), "maker", L.wins.get(s))
        per[s] = s20.win(n, sr.START, sr.END)
        parts.append(per[s])
    return pd.concat(parts, axis=1).fillna(0).sum(axis=1), per


def run(out_dir, ledger=True):
    from research_eval import _git, append_ledger, LEDGER, overlay_paired_gain
    import f1_lock_add as fl

    out_dir.mkdir(parents=True, exist_ok=True)
    rc.use_costs()
    L = rc.lab()
    F1 = rc.crowd(0.75)
    W = {s: rc.crowd_targets(s, 0.75).reindex(L.days).fillna(0.0) for s in COINS}
    base, base_per = book(W)
    res = dict(schema_version=FAMILY, plan=PLAN, base_matches_research_core=bool(np.allclose(base.reindex(F1.index).fillna(0), F1, atol=1e-12)),
               variants={})
    inputs = {s: load_inputs(s) for s in COINS}
    series = {"F1": F1}
    sel = (L.days >= rc.SEL0) & (L.days < rc.END)
    for name, use in VARIANTS.items():
        sts = {s: status(W[s], L.days, *inputs[s], use) for s in COINS}
        x, _ = book({s: W[s] * mult(sts[s]) for s in COINS})
        x = x.reindex(F1.index).fillna(0.0)
        series[name] = x
        counts, unit = {}, {}
        for s in COINS:
            st = sts[s][sel]
            counts[s] = {k: int((st == k).sum()) for k in ("CONF", "UNCONF", "INDET")}
            n = base_per[s].reindex(st.index)
            unit[s] = {k: round(float(n[st == k].mean() * 1e4), 1) for k in ("CONF", "UNCONF", "INDET") if (st == k).any()}  # bps/day at 1/3
        res["variants"][name] = dict(use=list(use), counts=counts, base_bps_by_status=unit, periods=rc.periods(x),
                                     sharpe_gain=fl.gains_by_period(F1, x), paired=overlay_paired_gain(F1, x))
    names = list(VARIANTS)
    q = fl.bh([res["variants"][n]["paired"]["sharpe"]["p_gain_le_0"] for n in names])
    commit, dirty = _git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    X = rc.sleeves()
    mask, tmask = X.index < rc.SEL1, (X.index >= rc.SEL1) & (X.index < rc.END)
    trio = rc.combine(X, tuple(X.columns), mask)
    res["F1"] = dict(periods=rc.periods(F1), trio=(round(rc.sharpe(trio[mask]), 2), round(rc.sharpe(trio[tmask]), 2)))
    for n, qq in zip(names, q):
        r = res["variants"][n]
        r["q"] = round(float(qq), 4)
        r["status"], r["gates"] = fl.decide(r["paired"]["sharpe"]["p_gain_le_0"], qq, r["sharpe_gain"])
        Y = X.assign(CROWD_F1=series[n].reindex(X.index).fillna(0.0))
        t2 = rc.combine(Y, tuple(Y.columns), mask, scale_to=trio)
        r["trio_with_variant"] = (round(rc.sharpe(t2[mask]), 2), round(rc.sharpe(t2[tmask]), 2))
        if ledger:
            append_ledger(LEDGER, dict(at=at, name=n, family=FAMILY, source="crowd_positioning", plan=PLAN,
                                       code_sha=hashlib.sha256((inspect.getsource(status) + repr(VARIANTS[n])).encode()).hexdigest()[:16],
                                       commit=commit, tool_dirty=dirty, hold=1, posthoc=False, trades=sum(sum(v.values()) for v in r["counts"].values()),
                                       sharpe=r["periods"]["selection"]["sharpe"], p=r["paired"]["sharpe"]["p_gain_le_0"], q=r["q"], dsr=None,
                                       status=r["status"], flags=["OVERLAY_OF_F1"]))
    pd.DataFrame(series).to_parquet(out_dir / "f1_fund_oi_series.parquet")
    (out_dir / "f1_fund_oi.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "analysis/reports/f1_fund_oi_confirm_20261119/raw"))
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    res = run(Path(a.out), ledger=not a.no_ledger)
    print("base matches research_core:", res["base_matches_research_core"])
    for n, r in res["variants"].items():
        print(n, r["status"], r["sharpe_gain"], r["paired"]["sharpe"]["p_gain_le_0"], r["q"], r["counts"], r["base_bps_by_status"])


if __name__ == "__main__":
    main()
