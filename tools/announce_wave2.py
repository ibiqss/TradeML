"""Announcement events wave 2: KRW listing fade with a funding rule (skip / exit at -0.1 %/h), delist short with a 1m stop plateau (30/50/100 %).

Plan: analysis/reports/announce_events_20261125/PLAN_announce_wave2.md (commit 63fabb26, before variant results; data seen -> posthoc).
Reuses tools/announce_events.py (events, trade, control window, statistics). 1m data -> data/snapshots/announce_wave2_20261125.
Usage: py tools/announce_wave2.py [--download] [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import announce_events as ae  # noqa: E402
import research_core as rc  # noqa: E402

OUT1M = ROOT / "data/snapshots/announce_wave2_20261125"
REP = ae.REP
PLAN = "analysis/reports/announce_events_20261125/PLAN_announce_wave2.md"
H = ae.H
F_LIMIT = -0.001  # hourly-equivalent funding paid by the short
STOPS = {"D_STOP30": 0.30, "D_STOP50": 0.50, "D_STOP100": 1.00}
KVARS = ("K1_SKIP", "K2_FEXIT", "K3_BOTH")
SLIP = 0.005
DRAWS = 200


# ------------------------------------------------------------------ funding rule (pure)
def funding_hourly(raw):
    """Settled funding with its hourly equivalent: rate / hours since the previous settlement (first interval assumed 8 h)."""
    raw = raw.sort_index()
    gap = raw.index.to_series().diff().dt.total_seconds().div(3600).round().fillna(8.0).clip(lower=1.0)
    return pd.DataFrame(dict(rate=raw.to_numpy(), per_hour=(raw / gap.to_numpy()).to_numpy()), index=raw.index)


def k_skip(fh, entry):
    if fh is None:
        return False
    prev = fh[fh.index <= entry]
    return bool(len(prev)) and float(prev["per_hour"].iloc[-1]) <= F_LIMIT


def k_exit_hours(fh, entry, hours):
    """Hold in hours after the funding exit: the first settlement in (entry, entry + hours] at or below the limit closes the trade at the next
    hour open (that settlement is paid)."""
    if fh is None:
        return hours
    w = fh[(fh.index > entry) & (fh.index <= entry + hours * H)]
    hit = w[w["per_hour"] <= F_LIMIT]
    if hit.empty:
        return hours
    ex = hit.index[0].floor("h") + H
    return max(1, min(hours, int((ex - entry) / H)))


def k_trade(variant, c, b, cf, bf, fh, entry, cs):
    hours = ae.HOLD["KRW_LIST_FADE"]
    if variant in ("K1_SKIP", "K3_BOTH") and k_skip(fh, entry):
        return "skip"
    if variant in ("K2_FEXIT", "K3_BOTH"):
        hours = k_exit_hours(fh, entry, hours)
    return ae.trade(c, b, cf, bf, entry, hours, cs)


# ------------------------------------------------------------------ stop (pure)
def stop_fill(m1, entry, exit_, c0, level):
    """First 1m bar in [entry, exit_) whose high reaches c0 * (1 + level). Fill: the bar's open if it gapped above the level, else the worse of
    the level and the bar's close; plus SLIP. Returns (fill time = bar open + 1 min, fill price) or None."""
    thr = c0 * (1 + level)
    lo, hi = m1.index.searchsorted(entry), m1.index.searchsorted(exit_)
    h = m1["high"].to_numpy()[lo:hi]
    k = np.flatnonzero(h >= thr)
    if not len(k):
        return None
    i = lo + int(k[0])
    o, cl = float(m1["open"].iat[i]), float(m1["close"].iat[i])
    px = o if o >= thr else max(thr, cl)
    return m1.index[i] + pd.Timedelta(minutes=1), px * (1 + SLIP)


def stop_trade(c, m1, b, cf, bf, entry, hours, cs, level, delist):
    base = ae.trade(c, b, cf, bf, entry, hours, cs, delist=delist)
    if base is None or m1 is None:
        return base
    c0 = float(c.loc[entry, "open"])
    s = stop_fill(m1, entry, base["exit"], c0, level)
    if s is None:
        return dict(base, stopped=False)
    t_fill, px = s
    bx_t = t_fill.ceil("h")
    bx = float(b.loc[bx_t, "open"]) if bx_t in b.index else float(b.loc[:bx_t, "close"].iloc[-1])
    coin = -(px / c0 - 1.0)
    btc = bx / float(b.loc[entry, "open"]) - 1.0
    fc = float(cf[(cf.index > entry) & (cf.index <= t_fill)].sum()) if cf is not None else 0.0
    fb = float(bf[(bf.index > entry) & (bf.index <= t_fill)].sum())
    cost = 2 * cs + 2 * ae.BTC_COST
    return dict(entry=entry, exit=bx_t, coin=coin, btc=btc, gross=coin + btc, fund=fc - fb, cost=cost, pen=0.0,
                net=coin + btc + fc - fb - cost, stopped=True)


# ------------------------------------------------------------------ 1m data
def month_1m_full(sym, m):
    from hourly_klines_download import S3, get

    b = get(f"{S3}/data/futures/um/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip")
    if b is None:
        return sym, m, None
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1, 2, 4], names=["t", "open", "high", "close"],
                         dtype={"t": "string"})
    df = df[df["t"].str[:1].str.isdigit()]
    df.index = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    return sym, m, df[["open", "high", "close"]].astype("float32")


def download_1m(needs):
    OUT1M.mkdir(parents=True, exist_ok=True)
    todo = []
    for s, ms in needs.items():
        p = OUT1M / f"{s}_1m.parquet"
        got = set(pd.read_parquet(p).index.tz_convert(None).to_period("M").astype(str)) if p.exists() else set()
        todo += [(s, m) for m in sorted(ms) if m not in got]
    print(f"1m download: {len(todo)} symbol-months", flush=True)
    res, missing = {}, []
    with ThreadPoolExecutor(32) as ex:
        for k, (s, m, df) in enumerate(ex.map(lambda x: month_1m_full(*x), todo)):
            if df is None:
                missing.append([s, m])
            else:
                res.setdefault(s, []).append(df)
            if k % 50 == 0:
                print(k, flush=True)
    for s, parts in res.items():
        p = OUT1M / f"{s}_1m.parquet"
        df = pd.concat(([pd.read_parquet(p)] if p.exists() else []) + parts)
        df[~df.index.duplicated(keep="last")].sort_index().to_parquet(p)
    man = dict(created_unix=int(time.time()), missing=missing,
               sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT1M.glob("*_1m.parquet"))})
    (OUT1M / "manifest.json").write_text(json.dumps(man, indent=0), encoding="utf-8")


def load_1m(sym):
    p = OUT1M / f"{sym}_1m.parquet"
    return pd.read_parquet(p) if p.exists() else None


def control_hours(en, c, b, hold):
    cand = [en + pd.Timedelta(hours=h) for h in list(range(-45 * 24, -7 * 24)) + list(range(7 * 24, 45 * 24))]
    return [x for x in cand if x in c.index and x in b.index and x + hold * H <= c.index[-1]]


# ------------------------------------------------------------------ study
def run_k(evs, b, bf, rng):
    out = {v: ([], []) for v in KVARS}
    base_rows = []
    for e in evs:
        c = ae.load_1h(e["sym"])
        if c is None:
            continue
        raw = ae.load_fund(e["sym"])
        p = ae.UM / f"{e['sym']}_funding.parquet"
        fh = funding_hourly(pd.read_parquet(p)["rate"]) if p.exists() else None
        en = ae.entry_hour(e["t"])
        cs = ae.coin_cost(e["med_qv"])
        base = ae.trade(c, b, raw, bf, en, ae.HOLD["KRW_LIST_FADE"], cs)
        if base is None:
            continue
        base_rows.append(base["net"])
        cand = control_hours(en, c, b, ae.HOLD["KRW_LIST_FADE"])
        pick = rng.choice(len(cand), size=DRAWS, replace=True) if cand else []
        t0 = e["t"].floor("h")
        pre = (float(c.loc[en, "open"]) / float(c.loc[t0, "open"]) - 1.0) if t0 in c.index else float("nan")
        for v in KVARS:
            tr = k_trade(v, c, b, raw, bf, fh, en, cs)
            rows, ctrl = out[v]
            rows.append(dict(rule=v, sym=e["sym"], t=e["t"], cost_side=cs, pre_move=pre, base_net=base["net"],
                             skipped=tr == "skip", **({} if tr == "skip" else tr)))
            vals = []
            for i in pick:
                x = k_trade(v, c, b, raw, bf, fh, cand[i], cs)
                vals.append(np.nan if x == "skip" else x["net"])
            ctrl.append(vals if cand else [np.nan] * DRAWS)
    return out


def run_d(evs, b, bf, rng):
    out = {v: ([], []) for v in STOPS}
    for e in evs:
        c, m1 = ae.load_1h(e["sym"]), load_1m(e["sym"])
        if c is None:
            continue
        cf = ae.load_fund(e["sym"])
        en = ae.entry_hour(e["t"])
        cs = ae.coin_cost(e["med_qv"])
        base = ae.trade(c, b, cf, bf, en, ae.HOLD["DELIST_SHORT"], cs, delist=True)
        if base is None:
            continue
        cand = control_hours(en, c, b, ae.HOLD["DELIST_SHORT"])
        pick = rng.choice(len(cand), size=DRAWS, replace=True) if cand else []
        for v, lvl in STOPS.items():
            tr = stop_trade(c, m1, b, cf, bf, en, ae.HOLD["DELIST_SHORT"], cs, lvl, delist=True)
            rows, ctrl = out[v]
            rows.append(dict(rule=v, sym=e["sym"], t=e["t"], cost_side=cs, pre_move=np.nan, base_net=base["net"], skipped=False,
                             has_1m=m1 is not None and len(m1.loc[en:base["exit"]]) > 0, **tr))
            ctrl.append([stop_trade(c, m1, b, cf, bf, cand[i], ae.HOLD["DELIST_SHORT"], cs, lvl, delist=False)["net"] for i in pick]
                        if cand else [np.nan] * DRAWS)
    return out


def daily_mtm(df, b):
    """Daily MTM, weight min(0.25, 1/active); each event's hourly path, with the residual to its exact net (fill, costs, funding) on the last day."""
    parts = []
    for _, r in df.iterrows():
        c = ae.load_1h(r["sym"])
        idx = c.index[(c.index >= r["entry"]) & (c.index < r["exit"])]
        if len(idx) == 0:
            continue
        cr = -(c["open"].shift(-1).reindex(idx) / c["open"].reindex(idx) - 1.0).fillna(0.0)
        br = (b["open"].shift(-1).reindex(idx) / b["open"].reindex(idx) - 1.0).fillna(0.0)
        x = (cr + br).groupby(idx.floor("D")).sum()
        x.iloc[-1] += r["net"] - float(x.sum())
        parts.append(x)
    if not parts:
        return pd.Series(dtype=float)
    M = pd.concat(parts, axis=1)
    w = np.minimum(0.25, 1.0 / M.notna().sum(axis=1).replace(0, np.nan))
    return (M.sum(axis=1) * w).fillna(0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    daily = ae.load_daily()
    evs = ae.build_events(daily)
    k_evs = [e for e in evs if e["rule"] == "KRW_LIST_FADE"]
    d_evs = [e for e in evs if e["rule"] == "DELIST_SHORT"]
    if a.download:
        needs = {}
        for e in d_evs:
            en = ae.entry_hour(e["t"])
            lo, hi = (en - pd.Timedelta(days=46)).tz_convert(None), (en + pd.Timedelta(days=53)).tz_convert(None)
            needs.setdefault(e["sym"], set()).update(str(p) for p in pd.period_range(lo.to_period("M"), hi.to_period("M"), freq="M"))
        download_1m(needs)
    b = ae.load_1h("BTCUSDT")
    bf = pd.read_parquet(ae.BTC_FUND)["rate"]
    bf.index = bf.index.floor("h")
    bf = bf.groupby(level=0).sum()
    rng = np.random.default_rng(20261125)
    raw = {**run_k(k_evs, b, bf, rng), **run_d(d_evs, b, bf, rng)}
    X = rc.sleeves()
    res, frames, mtm = {}, [], {}
    for v, (rows, ctrl) in raw.items():
        df_all = pd.DataFrame(rows)
        traded = ~df_all["skipped"]
        df = df_all[traded].reset_index(drop=True)
        s = ae.summarize(df, np.array(ctrl, float)[traded.to_numpy()])
        paired = (df_all["net"].where(traded, 0.0).fillna(0.0) - df_all["base_net"])
        s.update(skipped=int((~traded).sum()), paired_gain=float(paired.mean()), paired_t=ae.week_t(paired, df_all["t"]))
        if "stopped" in df:
            s.update(stopped=int(df["stopped"].fillna(False).sum()), no_1m=int((~df["has_1m"]).sum()),
                     stop_net_mean=float(df.loc[df["stopped"].fillna(False).astype(bool), "net"].mean()) if df["stopped"].any() else None)
        if "exit" in df:
            s["hold_h_mean"] = float(((pd.to_datetime(df["exit"]) - pd.to_datetime(df["entry"])) / H).mean())
        res[v] = s
        frames.append(df_all)
        mtm[v] = daily_mtm(df, b)
    q = ae.bh([res[v]["p"] for v in res])
    for (v, s), qq in zip(res.items(), q):
        s["q_bh"] = qq
        s["gates"] = ae.gates(s, qq)
        m = mtm[v].reindex(X.index).fillna(0.0)
        s["corr_f1"] = float(m[X.index < rc.SEL1].corr(X.loc[X.index < rc.SEL1, "CROWD_F1"]))
        s["contribution"] = rc.contribution(m, X)
        s["mtm"] = rc.periods(m)
        f1 = s["contribution"]["add"]["CROWD_F1"]
        if v in KVARS:
            s["gates"]["paired_gain"] = s["paired_gain"] > 0
            s["gates"]["f1_test"] = f1["with_candidate"][1] >= f1["base"][1]
        else:
            s["gates"]["worst_fill"] = s["worst"] >= -(STOPS[v] + 0.15)
        s["pass"] = all(s["gates"].values())
    plateau = all(res[v]["pass"] for v in STOPS)
    decision = {v: ("PAPER_WATCH" if res[v]["pass"] else "RED") for v in KVARS}
    decision.update({v: ("PAPER_WATCH" if plateau and v == "D_STOP50" else "PLATEAU_SHADOW" if plateau else "RED") for v in STOPS})
    res["decision"] = decision
    (REP / "raw").mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(REP / "raw/wave2_events.csv", index=False)
    pd.DataFrame(mtm).to_csv(REP / "raw/wave2_mtm.csv")
    (REP / "raw/announce_wave2.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for v in raw:
        s = res[v]
        print(v, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in s.items() if k not in ("years", "contribution", "mtm")}, flush=True)
        print("   F1 add", s["contribution"]["add"]["CROWD_F1"], "mtm sel/test", s["mtm"]["selection"].get("sharpe"), s["mtm"]["test"].get("sharpe"))
    print(decision)
    if not a.no_ledger:
        from datetime import datetime, timezone

        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        for v in raw:
            s = res[v]
            append_ledger(LEDGER, dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name=f"ANN2_{v}", family="announce_wave2_v1",
                                       source="exchange_announcements", plan=PLAN, code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                                       commit=commit, tool_dirty=dirty, hold=None, posthoc=True, trades=s["n"], sharpe=s["mtm"]["selection"].get("sharpe"),
                                       p=s["p"], q=s["q_bh"], dsr=None, status=decision[v], flags=["DATA_SEEN"]))


if __name__ == "__main__":
    main()
