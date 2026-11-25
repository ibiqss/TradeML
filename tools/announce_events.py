"""Exchange announcement events: Upbit KRW listing fade, Upbit caution short, Binance delist short (coin short + BTC long, 1h data).

Plan: analysis/reports/announce_events_20261125/PLAN_announce_events.md (commits 1330b7d9, 9f8a4104; before any price data).
Announcements: data/snapshots/announcements_20261125. Prices: Binance Vision monthly 1h USD-M klines -> data/snapshots/announce_events_20261125.
Usage: py tools/announce_events.py [--download]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

ANN = ROOT / "data/snapshots/announcements_20261125"
UM = ROOT / "data/snapshots/binance_um_1d_20261122"
BTC_FUND = ROOT / "data/snapshots/listings_20261122/BTCUSDT_funding.parquet"
OUT = ROOT / "data/snapshots/announce_events_20261125"
REP = ROOT / "analysis/reports/announce_events_20261125"
PLAN = "analysis/reports/announce_events_20261125/PLAN_announce_events.md"
START, STOP = rc.SEL0, rc.END
H = pd.Timedelta(hours=1)
HOLD = {"KRW_LIST_FADE": 72, "CAUTION_SHORT": 168, "DELIST_SHORT": 168}
SRC = {"KRW_LIST_FADE": "KRW_LIST", "CAUTION_SHORT": "UPBIT_CAUTION", "DELIST_SHORT": "BINANCE_DELIST"}
BTC_COST = 5e-4
DELIST_PENALTY = 0.01
SKIP = {"KRW", "BTC", "USDT", "ETH"}
FAMILY = 3


# ------------------------------------------------------------------ events (pure)
def coin_cost(med_qv):
    """Measured per-side cost incl. taker (gaps_20261123) by the previous 30 days' median daily quote volume."""
    if not np.isfinite(med_qv) or med_qv < 10e6:
        return 11.3e-4
    if med_qv < 30e6:
        return 8.5e-4
    if med_qv < 100e6:
        return 8.0e-4
    return 6.7e-4


def paren_tickers(title):
    out = []
    for grp in re.findall(r"\(([^()]*)\)", title):
        for part in grp.split(","):
            w = part.strip().split(" ")[0] if part.strip() else ""
            if re.fullmatch(r"[A-Z0-9]{2,15}", w) and w not in SKIP:
                out.append(w)
    return out


def is_krw_list(title):
    return "KRW" in title and ("디지털 자산 추가" in title or "신규 거래지원" in title)


def is_caution(title):
    return "유의 종목 지정" in title and "해제" not in title


def delist_tickers(title):
    if not title.startswith("Binance Will Delist ") or re.search(r"Futures|Margin|Alpha|[Pp]airs?\b", title):
        return []
    body = title[len("Binance Will Delist "):]
    body = re.split(r"\s+on\s+\d{4}-\d{2}-\d{2}|\s+on\s+[A-Z]", body)[0]
    parts = re.split(r",\s*|\s+and\s+|\s*&\s*", body)
    return [p.strip() for p in parts if re.fullmatch(r"[A-Z0-9]{2,15}", p.strip())]


def dedupe(rows, days=30):
    rows = sorted(rows, key=lambda r: r["t"])
    last, out = {}, []
    for r in rows:
        k = (r["src"], r["ticker"])
        if k in last and r["t"] - last[k] < pd.Timedelta(days=days):
            continue
        last[k] = r["t"]
        out.append(r)
    return out


def raw_events():
    up = json.loads((ANN / "upbit_trade.json").read_text(encoding="utf-8"))
    rows = []
    for a in up:
        t = pd.Timestamp(a["first_listed_at"]).tz_convert("UTC")
        if is_krw_list(a["title"]):
            rows += [dict(src="KRW_LIST", ticker=k, t=t, title=a["title"]) for k in paren_tickers(a["title"])]
        elif is_caution(a["title"]):
            rows += [dict(src="UPBIT_CAUTION", ticker=k, t=t, title=a["title"]) for k in paren_tickers(a["title"])]
    seen = set()
    for cat in (161, 48, 49):
        for a in json.loads((ANN / f"binance_{cat}.json").read_text(encoding="utf-8")):
            if a["id"] in seen:
                continue
            seen.add(a["id"])
            t = pd.Timestamp(int(a["releaseDate"]), unit="ms", tz="UTC")
            rows += [dict(src="BINANCE_DELIST", ticker=k, t=t, title=a["title"]) for k in delist_tickers(a["title"])]
    krw = dedupe([r for r in rows if r["src"] == "KRW_LIST"])
    return krw + [r for r in rows if r["src"] != "KRW_LIST"]


def perp_symbol(ticker, t, daily):
    """First of X, 1000X, 1000000X whose USDT perp has a daily bar on T's day (and the previous day)."""
    d = t.floor("D")
    for s in (f"{ticker}USDT", f"1000{ticker}USDT", f"1000000{ticker}USDT"):
        f = daily.get(s)
        if f is not None and d in f.index and (d - pd.Timedelta(days=1)) in f.index:
            return s
    return None


# ------------------------------------------------------------------ trade (pure)
def trade(c, b, cf, bf, entry, hours, cost_side, delist=False, penalty=DELIST_PENALTY):
    """Coin short + BTC long from the open of `entry` to the open of entry + hours (hourly frames indexed by open time, UTC).
    If the coin's last bar ends earlier: DELIST_SHORT exits one hour before the last bar's open; others exit at the last close with a penalty.
    Returns dict or None if the entry bar is missing."""
    if entry not in c.index or entry not in b.index:
        return None
    exit_ = entry + hours * H
    last = c.index[-1]
    pen = 0.0
    if delist:
        exit_ = min(exit_, last - H)
        if exit_ <= entry:
            return None
        cx = float(c.loc[exit_, "open"]) if exit_ in c.index else float(c.loc[:exit_, "close"].iloc[-1])
    elif exit_ > last + H:
        cx, pen = float(c["close"].iloc[-1]), penalty
    else:
        cx = float(c.loc[exit_, "open"]) if exit_ in c.index else float(c.loc[:exit_, "close"].iloc[-1])
    bx = float(b.loc[exit_, "open"]) if exit_ in b.index else float(b.loc[:exit_, "close"].iloc[-1])
    c0, b0 = float(c.loc[entry, "open"]), float(b.loc[entry, "open"])
    coin = -(cx / c0 - 1.0)
    btc = bx / b0 - 1.0
    fc = float(cf[(cf.index > entry) & (cf.index <= exit_)].sum()) if cf is not None else 0.0
    fb = float(bf[(bf.index > entry) & (bf.index <= exit_)].sum())
    cost = 2 * cost_side + 2 * BTC_COST
    gross = coin + btc
    return dict(entry=entry, exit=exit_, coin=coin, btc=btc, gross=gross, fund=fc - fb, cost=cost, pen=pen,
                net=gross + fc - fb - cost - pen)


def entry_hour(t):
    return (t + H).ceil("h")


# ------------------------------------------------------------------ stats (pure)
def week_t(values, times):
    v = pd.Series(np.asarray(values, float), index=pd.DatetimeIndex(times))
    n = len(v)
    if n < 3:
        return float("nan")
    e = (v - v.mean()).groupby(v.index.tz_convert(None).to_period("W")).sum()
    se = math.sqrt(float((e ** 2).sum())) / n
    return float(v.mean() / se) if se > 0 else float("nan")


def p_one(t):
    return float(0.5 * math.erfc(t / math.sqrt(2))) if np.isfinite(t) else float("nan")


def bh(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    m, prev = len(p), 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, p[i] * m / rank)
        q[i] = prev
    return q.tolist()


# ------------------------------------------------------------------ data
def load_daily():
    out = {}
    for p in UM.glob("*_1d.parquet"):
        out[p.name[:-len("_1d.parquet")]] = pd.read_parquet(p)
    return out


def load_fund(sym):
    p = UM / f"{sym}_funding.parquet"
    if not p.exists():
        return None
    f = pd.read_parquet(p)["rate"]
    f.index = f.index.floor("h")
    return f.groupby(level=0).sum()


def months(t):
    a, b = (t - pd.Timedelta(days=50)).tz_convert(None), (t + pd.Timedelta(days=55)).tz_convert(None)
    return [str(p) for p in pd.period_range(a.to_period("M"), b.to_period("M"), freq="M")]


def download(needs):
    from hourly_klines_download import S3, month_rows

    OUT.mkdir(parents=True, exist_ok=True)
    have, missing = {}, set()
    man_p = OUT / "manifest.json"
    if man_p.exists():
        missing = {tuple(x) for x in json.loads(man_p.read_text())["missing"]}
    by_sym = {}
    for s, m in needs:
        by_sym.setdefault(s, set()).add(m)
    todo = []
    for s, ms in by_sym.items():
        p = OUT / f"{s}_1h.parquet"
        got = set(pd.read_parquet(p).index.tz_convert(None).to_period("M").astype(str)) if p.exists() else set()
        have[s] = got
        todo += [(s, m) for m in ms if m not in got and (s, m) not in missing]
    print(f"download: {len(todo)} symbol-months", flush=True)
    res = {}
    with ThreadPoolExecutor(64) as ex:
        for k, (s, m, rows) in enumerate(ex.map(lambda x: month_rows(S3, *x), todo)):
            if rows is None:
                missing.add((s, m))
            else:
                res.setdefault(s, []).extend(rows)
            if k % 200 == 0:
                print(k, flush=True)
    for s, rows in res.items():
        df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"])
        df = df.astype(float)
        df["time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
        df = df.set_index("time")[["open", "high", "low", "close", "volume", "quote_volume"]]
        p = OUT / f"{s}_1h.parquet"
        if p.exists():
            df = pd.concat([pd.read_parquet(p), df])
        df[~df.index.duplicated(keep="last")].sort_index().to_parquet(p)
    man = dict(created_unix=int(time.time()), missing=sorted(missing),
               sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*_1h.parquet"))})
    man_p.write_text(json.dumps(man, indent=0), encoding="utf-8")


def load_1h(sym):
    p = OUT / f"{sym}_1h.parquet"
    return pd.read_parquet(p) if p.exists() else None


# ------------------------------------------------------------------ study
def build_events(daily):
    evs = []
    for r in raw_events():
        if not (START <= r["t"] < STOP):
            continue
        s = perp_symbol(r["ticker"], r["t"], daily)
        if s is None:
            continue
        for rule, src in SRC.items():
            if src == r["src"]:
                d = daily[s]
                prev = d[(d.index < r["t"].floor("D")) & (d.index >= r["t"].floor("D") - pd.Timedelta(days=30))]["quote_volume"]
                evs.append(dict(rule=rule, sym=s, t=r["t"], title=r["title"], med_qv=float(prev.median()) if len(prev) else float("nan")))
    # one event per rule, symbol and announcement time (a title can list a ticker once)
    seen, out = set(), []
    for e in evs:
        k = (e["rule"], e["sym"], e["t"])
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def run_rule(rule, evs, b, bf, rng, draws=200):
    rows, ctrl = [], []
    for e in evs:
        c = load_1h(e["sym"])
        if c is None:
            continue
        cf = load_fund(e["sym"])
        en = entry_hour(e["t"])
        cs = coin_cost(e["med_qv"])
        tr = trade(c, b, cf, bf, en, HOLD[rule], cs, delist=rule == "DELIST_SHORT")
        if tr is None:
            continue
        t0 = e["t"].floor("h")
        pre = (float(c.loc[en, "open"]) / float(c.loc[t0, "open"]) - 1.0) if t0 in c.index else float("nan")
        rows.append(dict(rule=rule, sym=e["sym"], t=e["t"], cost_side=cs, pre_move=pre, title=e["title"], **tr))
        # control: same coin, entry 7-45 days before or after the event entry, same hold / cost / direction, no delist truncation
        cand = [en + pd.Timedelta(hours=h) for h in list(range(-45 * 24, -7 * 24)) + list(range(7 * 24, 45 * 24))]
        cand = [x for x in cand if x in c.index and x in b.index and x + HOLD[rule] * H <= c.index[-1]]
        if cand:
            pick = rng.choice(len(cand), size=draws, replace=True)
            ctrl.append([trade(c, b, cf, bf, cand[i], HOLD[rule], cs)["net"] for i in pick])
        else:
            ctrl.append([np.nan] * draws)
    return pd.DataFrame(rows), np.array(ctrl, float)


def summarize(df, ctrl):
    if df.empty:
        return dict(n=0)
    t = week_t(df["net"], df["t"])
    ev_mean = float(df["net"].mean())
    ok = ~np.isnan(ctrl).all(axis=1)
    cmeans = np.nanmean(ctrl[ok], axis=0) if ok.any() else np.array([np.nan])
    ev_ok = float(df.loc[ok, "net"].mean()) if ok.any() else float("nan")
    p_ctrl = float((1 + np.sum(cmeans >= ev_ok)) / (1 + len(cmeans)))
    net2 = df["net"] - df["cost"]
    top5 = df["net"].nlargest(5).index
    late = df[df["t"] >= rc.HALF]
    yr = df.groupby(df["t"].dt.year)["net"].agg(["count", "mean", "median"]).round(4)
    return dict(n=int(len(df)), coins=int(df["sym"].nunique()), mean=ev_mean, median=float(df["net"].median()),
                hit=float((df["net"] > 0).mean()), t_week=t, p=p_one(t), gross=float(df["gross"].mean()),
                fund=float(df["fund"].mean()), cost=float(df["cost"].mean()), pen=float(df["pen"].mean()),
                ctrl_n=int(ok.sum()), ctrl_mean=float(np.nanmean(cmeans)), ev_mean_ctrl_rows=ev_ok, p_ctrl=p_ctrl,
                mean_2x_cost=float(net2.mean()), mean_ex_top5=float(df["net"].drop(top5).mean()),
                n_2024=int(len(late)), mean_2024=float(late["net"].mean()) if len(late) else float("nan"),
                pre_move=float(df["pre_move"].mean()), pre_move_median=float(df["pre_move"].median()),
                worst=float(df["net"].min()), best=float(df["net"].max()),
                years={int(k): dict(n=int(v["count"]), mean=float(v["mean"]), median=float(v["median"])) for k, v in yr.iterrows()})


def gates(s, q):
    g = dict(n30=s["n"] >= 30, mean_p=s["n"] >= 3 and s["mean"] > 0 and s["p"] <= 0.10, bh=q <= 0.20,
             control=s["n"] >= 3 and s["ev_mean_ctrl_rows"] > s["ctrl_mean"] and s["p_ctrl"] <= 0.10,
             cost2x_extop5=s["n"] >= 6 and s["mean_2x_cost"] > 0 and s["mean_ex_top5"] > 0,
             y2024=s.get("n_2024", 0) > 0 and s["mean_2024"] > 0)
    return g


def daily_mtm(df, b):
    """Daily MTM of the rule book: each open event's hourly short-coin + long-BTC return, equal weight min(0.25, 1/active); costs on entry/exit days."""
    if df.empty:
        return pd.Series(dtype=float)
    parts = []
    for _, r in df.iterrows():
        c = load_1h(r["sym"])
        idx = c.index[(c.index >= r["entry"]) & (c.index < r["exit"])]
        cr = -(c["open"].shift(-1).reindex(idx) / c["open"].reindex(idx) - 1.0).fillna(0.0)
        br = (b["open"].shift(-1).reindex(idx) / b["open"].reindex(idx) - 1.0).fillna(0.0)
        x = (cr + br).groupby(idx.floor("D")).sum()
        x.iloc[0] -= r["cost"] / 2 + r["pen"]
        x.iloc[-1] -= r["cost"] / 2
        x.iloc[-1] += r["fund"]
        parts.append(x)
    M = pd.concat(parts, axis=1).fillna(np.nan)
    active = M.notna().sum(axis=1)
    w = np.minimum(0.25, 1.0 / active.replace(0, np.nan))
    return (M.sum(axis=1) * w).fillna(0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    daily = load_daily()
    evs = build_events(daily)
    print({r: sum(e["rule"] == r for e in evs) for r in HOLD}, flush=True)
    if a.download:
        needs = {("BTCUSDT", m) for e in evs for m in months(e["t"])} | {(e["sym"], m) for e in evs for m in months(e["t"])}
        download(sorted(needs))
    b = load_1h("BTCUSDT")
    bf = pd.read_parquet(BTC_FUND)["rate"]
    bf.index = bf.index.floor("h")
    bf = bf.groupby(level=0).sum()
    rng = np.random.default_rng(20261125)
    res, frames, mtm = {}, [], {}
    for rule in HOLD:
        df, ctrl = run_rule(rule, [e for e in evs if e["rule"] == rule], b, bf, rng)
        res[rule] = summarize(df, ctrl)
        frames.append(df)
        mtm[rule] = daily_mtm(df, b)
    q = bh([res[r]["p"] if res[r]["n"] else 1.0 for r in HOLD])
    X = rc.sleeves()
    for r, qq in zip(HOLD, q):
        if res[r]["n"] == 0:
            continue
        res[r]["q_bh"] = qq
        res[r]["gates"] = gates(res[r], qq)
        res[r]["pass"] = all(res[r]["gates"].values())
        m = mtm[r].reindex(X.index).fillna(0.0)
        res[r]["corr_f1"] = float(m[X.index < rc.SEL1].corr(X.loc[X.index < rc.SEL1, "CROWD_F1"]))
        res[r]["contribution"] = rc.contribution(m, X)
        res[r]["mtm_sharpe"] = rc.periods(m)
    (REP / "raw").mkdir(parents=True, exist_ok=True)
    ev = pd.concat(frames, ignore_index=True)
    ev.to_csv(REP / "raw/events.csv", index=False)
    pd.DataFrame(mtm).to_csv(REP / "raw/announce_mtm.csv")
    (REP / "raw/announce_events.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for r in HOLD:
        s = res[r]
        if s["n"]:
            print(r, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
                      if k not in ("years", "contribution", "mtm_sharpe")}, flush=True)
    if not a.no_ledger:
        from datetime import datetime, timezone

        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        for r in HOLD:
            s = res[r]
            if not s["n"]:
                continue
            append_ledger(LEDGER, dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name=f"ANN_{r}", family="announce_events_v1",
                                       source="exchange_announcements", plan=PLAN, code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                                       commit=commit, tool_dirty=dirty, hold=HOLD[r], posthoc=False, trades=s["n"],
                                       sharpe=s["mtm_sharpe"]["selection"].get("sharpe") if isinstance(s["mtm_sharpe"]["selection"], dict) else None,
                                       p=s["p"], q=s["q_bh"], dsr=None, status="PAPER_WATCH" if s["pass"] else "RED", flags=[]))


if __name__ == "__main__":
    main()
