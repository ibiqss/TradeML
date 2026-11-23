"""New perp listing short vs BTC long, with a seasoned-alt control.

Plan: analysis/reports/new_listing_20261122/PLAN_new_listing.md (commit e56b7e8a, before data and results).
Data: data/snapshots/listings_20261122 (tools/new_listing_data.py). Gate: research_eval.Ctx.evaluate_series + the plan's control gate.
Usage: py tools/new_listing_study.py [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/new_listing_20261122/PLAN_new_listing.md"
SNAP = ROOT / "data/snapshots/listings_20261122"
OUT = ROOT / "analysis/reports/new_listing_20261122"
VARIANTS = {"NL_D3_H14": (3, 14), "NL_D3_H28": (3, 28), "NL_D10_H28": (10, 28)}
STOP, MIN_QV, SLOT = 1.5, 10e6, 0.10
COIN_SIDE, BTC_SIDE, DELIST_PEN = 0.0015, 0.0005, 0.01
SEASONED_DAYS, CTRL_DRAWS, BOOT, SEED = 365, 200, 2000, 20261122
RENAMED = {"POL", "S", "RENDER", "BTTC", "VIC", "T", "G", "A", "LUNA2", "LUNC"}  # normalized bases (plan list)
DAY = pd.Timedelta(days=1)


def norm(sym):
    return re.sub(r"^(1000000|1000|1M)", "", sym[:-4] if sym.endswith("USDT") else sym)


def load(snap=SNAP):
    k, f = {}, {}
    for p in sorted(snap.glob("*_1d.parquet")):
        s = p.name[:-len("_1d.parquet")]
        k[s] = pd.read_parquet(p)
        fp = snap / f"{s}_funding.parquet"
        if fp.exists():
            f[s] = pd.read_parquet(fp)["rate"]
    return k, f


def daily_funding(rate):
    """Settlements in (t, t+1] are attributed to day t (held from t 00:00 to t+1 00:00)."""
    day = (rate.index - pd.Timedelta(seconds=1)).floor("D")
    return rate.groupby(day).sum()


def listing_events(K):
    first = {s: d.index[0] for s, d in K.items() if s != "BTCUSDT" and len(d)}
    out = {}
    for s, L in first.items():
        b = norm(s)
        dup = any(norm(o) == b and first[o] < L for o in first if o != s)
        out[s] = dict(L=L, excluded="renamed" if b in RENAMED else ("relisted" if dup else None))
    return out


def position(coin, btc, fc, fb, E, H, stop=STOP):
    """Unit short coin / long BTC from E 00:00. Returns per-day gross pnl (before trading costs) and how it ended."""
    entry = coin["open"].get(E)
    if entry is None or not np.isfinite(entry) or E not in btc.index:
        return None
    pc, pb, rows, how = entry, btc.at[E, "open"], {}, "time"
    for i in range(H):
        t = E + i * DAY
        if t not in coin.index:  # data ended: delisted, exit at the last close already booked
            how = "delist"
            break
        o, h, c = coin.at[t, "open"], coin.at[t, "high"], coin.at[t, "close"]
        cb = btc.at[t, "close"] if t in btc.index else pb
        lvl = entry * stop
        hit = (i > 0 and o >= lvl) or h >= lvl
        px = (o if (i > 0 and o >= lvl) else lvl) if hit else c
        rows[t] = -(px / pc - 1) + (cb / pb - 1) + fc.get(t, 0.0) - fb.get(t, 0.0)
        pc, pb = px, cb
        if hit:
            how = "stop"
            break
    if not rows:
        return None
    return dict(pnl=pd.Series(rows), how=how)


def book(positions, days):
    """Daily portfolio net: slot weight min(SLOT, 1/n_open), costs on entry, exit and weight changes."""
    W = pd.DataFrame({i: pd.Series(1.0, index=p["pnl"].index) for i, p in enumerate(positions)}).reindex(days)
    n = W.notna().sum(axis=1)
    w = W.mul(np.minimum(SLOT, 1.0 / n.replace(0, np.nan)), axis=0)
    P = pd.DataFrame({i: p["pnl"] for i, p in enumerate(positions)}).reindex(days)
    gross = (w * P).sum(axis=1)
    side = COIN_SIDE + BTC_SIDE
    wf = w.fillna(0.0)
    # entries, weight changes and exits (the exit shows as w -> 0 the day after the last held day; charged on the last held day)
    trade = wf.diff().abs().fillna(wf.abs())
    trade = trade.where(~((wf == 0) & (wf.shift(1).fillna(0.0) != 0)), 0.0)  # drop the w -> 0 step ...
    trade = trade + wf.where(wf.shift(-1).fillna(0.0) == 0, 0.0)  # ... and charge the exit on the last held day
    cost = trade.sum(axis=1) * side
    pen_s = pd.Series(0.0, index=days)
    for i, p in enumerate(positions):
        if p["how"] == "delist" and wf[i].any():
            pen_s[wf[i][wf[i] != 0].index[-1]] += wf[i][wf[i] != 0].iloc[-1] * DELIST_PEN
    return (gross - cost - pen_s).fillna(0.0), n


def unit_net(p):
    return float(p["pnl"].sum()) - 2 * (COIN_SIDE + BTC_SIDE) - (DELIST_PEN if p["how"] == "delist" else 0.0)


def run_variant(K, F, ev, D, H, rng):
    btc, fb = K["BTCUSDT"], F.get("BTCUSDT", pd.Series(dtype=float))
    FD = {s: daily_funding(r) for s, r in F.items()}
    first = {s: d.index[0] for s, d in K.items() if len(d)}
    rows, positions, skipped = [], [], dict(window=0, renamed=0, relisted=0, liquidity=0, no_funding=0, no_entry=0)
    cache = {}

    def pos(s, E):
        if (s, E) not in cache:
            cache[s, E] = position(K[s], btc, FD.get(s, {}), FD["BTCUSDT"], E, H)
        return cache[s, E]

    for s, e in sorted(ev.items(), key=lambda x: x[1]["L"]):
        E = e["L"] + D * DAY
        if E < rc.SEL0 or E + H * DAY > rc.END:
            skipped["window"] += 1
            continue
        if e["excluded"]:
            skipped[e["excluded"]] += 1
            continue
        prev = E - DAY
        if K[s]["quote_volume"].get(prev, 0.0) < MIN_QV:
            skipped["liquidity"] += 1
            continue
        if s not in F or F[s].index[0] > E + DAY:
            skipped["no_funding"] += 1
            continue
        p = pos(s, E)
        if p is None:
            skipped["no_entry"] += 1
            continue
        # control: seasoned liquid alts on the same entry day, same rule
        pool = [o for o in K if o not in ("BTCUSDT", s) and first[o] <= E - SEASONED_DAYS * DAY and K[o]["quote_volume"].get(prev, 0.0) >= MIN_QV
                and o in F and K[o].index[-1] >= E + (H - 1) * DAY]
        ctrl = None
        if pool:
            draws = rng.choice(pool, size=CTRL_DRAWS, replace=True)
            vals = [unit_net(q) for q in (pos(o, E) for o in draws) if q is not None]
            ctrl = float(np.mean(vals)) if vals else None
        positions.append(p)
        fund = float(sum(FD[s].get(E + i * DAY, 0.0) for i in range(len(p["pnl"]))))
        rows.append(dict(symbol=s, listed=str(e["L"].date()), entry=str(E.date()), days=len(p["pnl"]), how=p["how"], net_bps=round(unit_net(p) * 1e4, 1),
                         coin_funding_bps=round(fund * 1e4, 1), control_bps=None if ctrl is None else round(ctrl * 1e4, 1), control_pool=len(pool)))
    return rows, positions, skipped


def month_block_p(diff, months, reps=BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    g = pd.Series(diff).groupby(np.asarray(months))
    sums, cnts = g.sum().to_numpy(), g.count().to_numpy()
    k = len(sums)
    stats = []
    for _ in range(reps):
        i = rng.integers(0, k, k)
        stats.append(sums[i].sum() / cnts[i].sum())
    return float(np.mean(np.asarray(stats) <= 0))


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def raw_stats(x):
    eq = (1 + x).cumprod()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1), sharpe=round(rc.sharpe(x), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    K, F = load()
    ev = listing_events(K)
    days = pd.date_range(rc.SEL0, rc.END - DAY, freq="D")
    rng = np.random.default_rng(SEED)
    from research_eval import LEDGER, Ctx, _git, append_ledger
    ctx = Ctx()
    res, nets, all_rows = {}, {}, []
    for name, (D, H) in VARIANTS.items():
        rows, positions, skipped = run_variant(K, F, ev, D, H, rng)
        net, n_open = book(positions, days)
        nets[name] = net
        r = pd.DataFrame(rows)
        c = r.dropna(subset=["control_bps"])
        diff = (c["net_bps"] - c["control_bps"]).to_numpy()
        ctrl_p = month_block_p(diff, c["entry"].str[:7].to_numpy()) if len(c) else 1.0
        ev_res = ctx.evaluate_series(name, net, trades=len(rows), trial_times=[pd.Timestamp(x, tz="UTC") for x in r["entry"]])
        r["year"] = r["entry"].str[:4]
        res[name] = dict(D=D, H=H, events=len(rows), skipped=skipped, eval=ev_res, control=dict(events=len(c), mean_event_bps=round(float(c["net_bps"].mean()), 1),
                         mean_control_bps=round(float(c["control_bps"].mean()), 1), mean_diff_bps=round(float(diff.mean()), 1), p_diff_le_0=ctrl_p),
                         by_year=r.groupby("year").agg(n=("net_bps", "size"), mean_bps=("net_bps", "mean"), ctrl_bps=("control_bps", "mean")).round(1).to_dict("index"),
                         exits=r["how"].value_counts().to_dict(), mean_coin_funding_bps=round(float(r["coin_funding_bps"].mean()), 1),
                         hit=round(float((r["net_bps"] > 0).mean()), 3), median_bps=round(float(r["net_bps"].median()), 1),
                         open_positions=dict(mean=round(float(n_open[n_open > 0].mean()), 1), max=int(n_open.max()), share_days_capped=round(float((n_open > 10).mean()), 3)),
                         best=r.nlargest(15, "net_bps")[["symbol", "entry", "net_bps", "how"]].to_dict("records"),
                         worst=r.nsmallest(15, "net_bps")[["symbol", "entry", "net_bps", "how"]].to_dict("records"),
                         stats=raw_stats(net))
        all_rows += [dict(variant=name, **x) for x in rows]
    q = dict(zip(VARIANTS, bh([res[n]["eval"]["p"] for n in VARIANTS])))
    for n in VARIANTS:
        x = res[n]
        g = dict(x["eval"]["gates"], family_q=q[n] <= 0.20, random_control=x["control"]["p_diff_le_0"] <= 0.10)
        x.update(q=round(float(q[n]), 4), gates=g, status=("VARYANT" if x["eval"]["status"] == "VARYANT" and all(g.values()) else ("PAPER-IZLEME" if all(g.values()) else "RED")))
    # descriptives: correlations and G vs G + NL (full size)
    F1 = rc.crowd(0.75)
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    G = F1 * (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).fillna(1.0)
    xsm = pd.read_csv(ROOT / "analysis/reports/binance_single_venue_20261122/raw/daily_returns.csv", index_col=0, parse_dates=True)
    refs = dict(F1=F1, G=G, XSM_7D_K4=xsm["XSM_7D_K4"], XSM_7_21_K4=xsm["XSM_7_21_K4"])
    for n in VARIANTS:
        y = nets[n]
        res[n]["corr"] = {k: round(float(y.corr(v.reindex(days).fillna(0.0))), 2) for k, v in refs.items()}
        g = G.reindex(days).fillna(0.0)
        res[n]["g_plus"] = dict(G=raw_stats(g), G_plus=raw_stats(g + y))
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/new_listing.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(OUT / "raw/new_listing_events.csv", index=False)
    pd.DataFrame(nets).to_csv(OUT / "raw/new_listing_daily.csv")
    if not a.no_ledger:
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        for n in VARIANTS:
            x = res[n]
            append_ledger(LEDGER, dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name=n, family="new_listing_v1", source="new_perp_listing",
                                       plan=PLAN, code_sha=sha + n, commit=commit, tool_dirty=dirty, hold=x["H"], posthoc=False, trades=x["events"],
                                       sharpe=x["stats"]["sharpe"], p=x["eval"]["p"], q=x["q"], dsr=x["eval"].get("dsr"), status=x["status"],
                                       flags=["BINANCE_ONLY", "BTC_HEDGED", "CONTROL_P=%.3f" % x["control"]["p_diff_le_0"]]))
    for n in VARIANTS:
        x = res[n]
        print(n, x["status"], "events", x["events"], "stats", x["stats"], "p", x["eval"]["p"], "q", x["q"], "periods", x["eval"]["periods"],
              "control", x["control"], "gates", x["gates"])


if __name__ == "__main__":
    main()
