"""Measurements A1-A4, B1-B3, C of analysis/reports/gaps_20261123/PLAN_gaps.md (commit 1bd80738). Called by tools/gaps_study.py run."""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import binance_alts_study as bas
import gaps_study as gs
import new_listing_fixedqty as nfq
import research_core as rc
import xsm_full_universe as xfu

nl = gs.nl
DAY = nl.DAY
HOUR = pd.Timedelta(hours=1)
MIN_ALT, MIN_BTC = 5.0, 100.0
CAPITALS = (300, 1_000, 3_000, 10_000)
MM = 0.02
OB_EDGES = (10e6, 30e6, 100e6)  # prior-day quote volume buckets for the measured cost (fixed before measuring)


# ------------------------------------------------------------------ inputs
def hourly(sym, cache={}):  # noqa: B006
    if sym not in cache:
        p = gs.H1 / f"{sym}_1h.parquet"
        if p.exists():
            cache[sym] = pd.read_parquet(p)
        else:
            q = gs.ROOT / f"data/snapshots/refresh_20261014/historical/{sym}_1h.parquet"
            if q.exists():
                d = pd.read_parquet(q)
                d.index = pd.to_datetime(d.pop("timestamp")).dt.tz_localize("UTC") if d["timestamp"].dt.tz is None else pd.to_datetime(d.pop("timestamp"))
                cache[sym] = d[["open", "high", "low", "close"]]
            else:
                cache[sym] = None
    return cache[sym]


def g_daily_weights(days):
    import f1_fund_oi  # noqa: F401  (same import path as xfu.g_and_h)
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2)
    return {s: (rc.crowd_targets(s, 0.75) / 3 * dvt.reindex(rc.crowd_targets(s, 0.75).index).fillna(1.0)).reindex(days).fillna(0.0)
            for s in ("BTC", "ETH", "SOL")}


def stats(x):
    x = x.fillna(0.0)
    eq = (1 + x).cumprod()
    per = {k: round(float(x[(x.index >= a) & (x.index < b)].sum() * 100), 2) for k, a, b in
           (("half1", rc.SEL0, rc.HALF), ("half2", rc.HALF, rc.SEL1), ("test", rc.SEL1, rc.END))}
    return dict(sharpe=round(rc.sharpe(x), 2), total_pct=round(float((eq.iloc[-1] - 1) * 100), 1),
                dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1), **per)


# ------------------------------------------------------------------ A
def a1_overlap(w, rows, positions):
    opp = same = 0
    ev_opp = set()
    for i, (r, p) in enumerate(zip(rows, positions)):
        s = r["symbol"][:-4]
        if s not in w.columns:
            continue
        x = w[s].reindex(p["pnl"].index).fillna(0.0)
        opp += int((x > 0).sum())
        same += int((x < 0).sum())
        if (x > 0).any():
            ev_opp.add(i)
    nl_days = sum(len(p["pnl"]) for p in positions)
    return dict(nl_coin_days=nl_days, xsm_long_while_nl_short=opp, xsm_short_while_nl_short=same, events_with_opposite=len(ev_opp),
                share_opposite=round(opp / nl_days, 4), share_same=round(same / nl_days, 4))


def nl_book_with_costs(positions, days, coin_cost, btc_side=nl.BTC_SIDE, keep=None):
    """Fixed-quantity NL book with a per-position coin-leg cost per side (coin_cost[i]); keep = optional mask of positions."""
    idx = [i for i in range(len(positions)) if keep is None or keep[i]]
    W = pd.DataFrame({i: pd.Series(1.0, index=positions[i]["pnl"].index) for i in idx}).reindex(days)
    n = W.notna().sum(axis=1)
    w = W.mul(np.minimum(nl.SLOT, 1.0 / n.replace(0, np.nan)), axis=0).fillna(0.0)
    P = pd.DataFrame({i: positions[i]["pnl"] for i in idx}).reindex(days).fillna(0.0)
    trade = w.diff().abs().fillna(w.abs())
    trade = trade.where(~((w == 0) & (w.shift(1).fillna(0.0) != 0)), 0.0) + w.where(w.shift(-1).fillna(0.0) == 0, 0.0)
    side = pd.Series({i: coin_cost[i] + btc_side for i in idx})
    cost = (trade * side).sum(axis=1)
    pen = pd.Series(0.0, index=days)
    for i in idx:
        if positions[i]["how"] == "delist" and (w[i] != 0).any():
            pen[w[i][w[i] != 0].index[-1]] += w[i][w[i] != 0].iloc[-1] * nl.DELIST_PEN
    return (w * P).sum(axis=1) - cost - pen, w


def a2_lots(w_x, panel, positions, days, G):
    out = {}
    base_n, wn = nl_book_with_costs(positions, days, [nl.COIN_SIDE] * len(positions))
    for C in CAPITALS:
        wx = w_x.where((w_x.abs() * C * gs.W_X >= MIN_ALT) | (w_x == 0), 0.0)
        xn = bas.simulate_xs_weights(panel["close"], panel["fund_sum"], wx)[0]
        xn = xfu.to_hold_day(xn).reindex(days).fillna(0.0)
        first_w = [float(wn[i][wn[i] != 0].iloc[0]) if (wn[i] != 0).any() else 0.0 for i in range(len(positions))]
        keep = [fw * C * gs.W_N >= max(MIN_ALT, MIN_BTC) for fw in first_w]
        nn, _ = nl_book_with_costs(positions, days, [nl.COIN_SIDE] * len(positions), keep=keep)
        held = (w_x != 0).sum().sum()
        out[str(C)] = dict(xsm_legs_open_share=round(float((wx != 0).sum().sum() / held), 3), nl_events_open_share=round(float(np.mean(keep)), 3),
                           xsm=stats(xn), nl=stats(nn), trio=stats(G + gs.W_X * xn + gs.W_N * nn))
    return out


def a4_control(K, F, rows, positions):
    """Control pool without the survive-to-exit requirement (delisted control coins pay the same delist penalty)."""
    nl.position = nfq.position_fixed
    rng = np.random.default_rng(nl.SEED)
    FD = {s: nl.daily_funding(r) for s, r in F.items()}
    btc = K["BTCUSDT"]
    first = {s: d.index[0] for s, d in K.items() if len(d)}
    cache, diffs, months = {}, [], []
    for r, p in zip(rows, positions):
        E = pd.Timestamp(r["entry"], tz="UTC")
        prev = E - DAY
        pool = [o for o in K if o not in ("BTCUSDT", r["symbol"]) and first[o] <= E - nl.SEASONED_DAYS * DAY
                and K[o]["quote_volume"].get(prev, 0.0) >= nl.MIN_QV and o in F]
        if not pool:
            continue
        vals = []
        for o in rng.choice(pool, size=nl.CTRL_DRAWS, replace=True):
            if (o, E) not in cache:
                cache[o, E] = nfq.position_fixed(K[o], btc, FD.get(o, {}), FD["BTCUSDT"], E, 28)
            if cache[o, E] is not None:
                vals.append(nl.unit_net(cache[o, E]))
        if vals:
            diffs.append(r["net_bps"] - np.mean(vals) * 1e4)
            months.append(r["entry"][:7])
    return dict(events=len(diffs), mean_diff_bps=round(float(np.mean(diffs)), 1), p_diff_le_0=nl.month_block_p(np.asarray(diffs), np.asarray(months)))


# ------------------------------------------------------------------ B
MINUTE = gs.ROOT / "data/snapshots/minute_stops_20261123"


def minute(sym, t):
    p = MINUTE / f"{sym}_{t.date()}_1m.parquet"
    return pd.read_parquet(p) if p.exists() else None


def b1_pessimistic_stops(K, F, rows, positions, source="hour", fill_mode="high"):
    """Stop day: the first bar (hour or minute) whose high reaches the stop; coin leg filled at that bar's open if it opens beyond the stop,
    otherwise at its high (fill_mode 'high', the plan's bound) or at the stop level (fill_mode 'level', minute stop-market model).
    BTC leg closed at that bar's close. Control draws unchanged (conservative for the events)."""
    FD = {s: nl.daily_funding(r) for s, r in F.items()}
    btc_h = hourly("BTCUSDT")
    new, n_stop, n_missing, extra = [], 0, 0, []
    for r, p in zip(rows, positions):
        if p["how"] != "stop":
            new.append(p)
            continue
        n_stop += 1
        coin, btc = K[r["symbol"]], K["BTCUSDT"]
        E = pd.Timestamp(r["entry"], tz="UTC")
        entry, b0 = coin.at[E, "open"], btc.at[E, "open"]
        t = p["pnl"].index[-1]
        lvl = entry * nl.STOP
        if source == "hour":
            h, bsrc = hourly(r["symbol"]), btc_h
            day_h = h[(h.index >= t) & (h.index < t + DAY)] if h is not None else None
        else:
            day_h, bsrc = minute(r["symbol"], t), minute("BTCUSDT", t)
        if day_h is None or day_h.empty or bsrc is None:
            n_missing += 1
            new.append(p)
            continue
        hit = day_h[day_h["high"] >= lvl]
        if hit.empty:  # daily high reached the stop but the intraday file disagrees: keep the daily fill
            n_missing += 1
            new.append(p)
            continue
        hh = hit.index[0]
        fill = hit.at[hh, "open"] if hit.at[hh, "open"] >= lvl else (hit.at[hh, "high"] if fill_mode == "high" else lvl)
        bt = bsrc["close"].get(hh)
        if bt is None or not np.isfinite(bt):
            n_missing += 1
            new.append(p)
            continue
        prev_c = coin.at[t - DAY, "close"] if len(p["pnl"]) > 1 else entry
        prev_b = btc.at[t - DAY, "close"] if len(p["pnl"]) > 1 else b0
        fc, fb = FD.get(r["symbol"], {}), FD["BTCUSDT"]
        last = -(fill - prev_c) / entry + (bt - prev_b) / b0 + fc.get(t, 0.0) * prev_c / entry - fb.get(t, 0.0) * prev_b / b0
        pn = p["pnl"].copy()
        extra.append((pn.iloc[-1] - last) * 1e4)
        pn.iloc[-1] = last
        new.append(dict(pnl=pn, how=p["how"]))
    return new, dict(stops=n_stop, hourly_missing=n_missing, mean_extra_loss_bps=round(float(np.mean(extra)), 1) if extra else None,
                     p90_extra_loss_bps=round(float(np.percentile(extra, 90)), 1) if extra else None)


def intraday_paths(days, w_x, rows, positions, wn, Gw):
    """Per day: hourly return of the trio book relative to start-of-day equity, and gross exposure. Fixed quantities within the day."""
    out_min, out_gross = {}, {}
    nl_by_day = {}
    for i, (r, p) in enumerate(zip(rows, positions)):
        for t in p["pnl"].index:
            ww = float(wn[i].get(t, 0.0))
            if ww:
                nl_by_day.setdefault(t, []).append((r["symbol"], ww, pd.Timestamp(r["entry"], tz="UTC")))
    for d in days:
        legs = []  # (symbol, signed weight)
        for s, x in Gw.items():
            v = float(x.get(d, 0.0)) * gs.W_G
            if v:
                legs.append((f"{s}USDT", v))
        if d in w_x.index:
            row = w_x.loc[d]
            legs += [(f"{s}USDT", float(v) * gs.W_X) for s, v in row[row != 0].items()]
        for sym, ww, _ in nl_by_day.get(d, []):
            legs += [(sym, -ww * gs.W_N), ("BTCUSDT", ww * gs.W_N)]
        if not legs:
            continue
        path = np.zeros(24)
        gross = sum(abs(v) for _, v in legs)
        for sym, v in legs:
            h = hourly(sym)
            if h is None:
                continue
            x = h[(h.index >= d) & (h.index < d + DAY)]
            if len(x) == 0:
                continue
            o = x["open"].iloc[0]
            worst = (x["low"] if v > 0 else x["high"]).to_numpy() / o - 1
            r = np.full(24, np.nan)
            r[:len(worst)] = v * worst
            path += np.nan_to_num(r, nan=float(v * (x["close"].iloc[-1] / o - 1)))
        out_min[d], out_gross[d] = float(path.min()), gross
    return pd.Series(out_min), pd.Series(out_gross)


def b2_account(trio, imin, gross):
    eq = (1 + trio.fillna(0.0)).cumprod()
    start = eq.shift(1).fillna(1.0)
    low = start * (1 + imin.reindex(eq.index).fillna(0.0))
    peak = eq.cummax().shift(1).fillna(1.0)
    res = dict(daily_close_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
               intraday_dd_pct=round(float((np.minimum(low, eq) / np.maximum(peak, 1.0) - 1).min() * 100), 1),
               worst_intraday_day_pct=round(float(imin.min() * 100), 1), gross_mean=round(float(gross.mean()), 2), gross_max=round(float(gross.max()), 2))
    for L in (1, 2, 3):
        ratio = (1 + L * imin) / (MM * L * gross.reindex(imin.index))
        res[f"min_equity_over_maint_{L}x"] = round(float(ratio.min()), 1)
    return res


def b3_xsm(w_x):
    adv_h, adv_d = [], []
    held = w_x.stack()
    held = held[(held != 0)]
    for (d, s), v in held.items():
        if not (rc.SEL0 <= d < rc.END):
            continue
        h = hourly(f"{s}USDT")
        if h is None:
            continue
        x = h[(h.index >= d) & (h.index < d + DAY)]
        if x.empty:
            continue
        if v > 0:
            adv_h.append(float((x["low"] / x["open"] - 1).min()))
            adv_d.append(float(x["low"].min() / x["open"].iloc[0] - 1))
        else:
            adv_h.append(float(-(x["high"] / x["open"] - 1).max()))
            adv_d.append(float(-(x["high"].max() / x["open"].iloc[0] - 1)))
    q = lambda a, p: round(float(np.percentile(a, p) * 100), 1)  # noqa: E731
    return dict(coin_days=len(adv_d), worst_hour_pct=round(min(adv_h) * 100, 1), worst_day_intraday_pct=round(min(adv_d) * 100, 1),
                p1_day_pct=q(adv_d, 1), p5_day_pct=q(adv_d, 5), days_worse_than_minus30=int(sum(a < -0.30 for a in adv_d)))


# ------------------------------------------------------------------ C
def read_ob(path):
    import pyarrow as pa
    cols = ["event_time", "side", "price", "quantity"]
    try:
        return pd.read_parquet(io.BytesIO(pa.input_stream(str(path), compression="zstd").read()), columns=cols)
    except OSError:  # some objects are stored uncompressed
        return pd.read_parquet(path, columns=cols)


def book_at(path, seconds=60):
    d = read_ob(path)
    if d.empty:
        return None
    day, hour = path.parent.parent.name, int(path.parent.name)  # .../<YYYY-MM-DD>/<HH>/<SYM>_orderbook.parquet
    t0 = int(pd.Timestamp(day, tz="UTC").value // 1_000_000) + hour * 3_600_000  # the file's hour (first rows may be stamped 23:59:59.9)
    d = d[d["event_time"] < t0 + seconds * 1000]
    bids, asks = {}, {}
    for side, px, q in zip(d["side"].to_numpy(), d["price"].astype(float).to_numpy(), d["quantity"].astype(float).to_numpy()):
        b = bids if side == "bid" else asks
        if q == 0:
            b.pop(px, None)
        else:
            b[px] = q
    if not bids or not asks:
        return None
    bb, ba = max(bids), min(asks)
    if bb >= ba:
        return None
    return dict(bids=sorted(bids.items(), reverse=True), asks=sorted(asks.items()), mid=(bb + ba) / 2, half_spread_bps=(ba - bb) / 2 / ((bb + ba) / 2) * 1e4)


def impact_bps(book, side, usd):
    lv = book["asks"] if side == "BUY" else book["bids"]
    left, cost_q, qty = usd, 0.0, 0.0
    for px, q in lv:
        take = min(q, left / px)
        qty += take
        cost_q += take * px
        left -= take * px
        if left <= 1e-9:
            break
    if qty == 0:
        return None, False
    vwap = cost_q / qty
    return ((vwap / book["mid"] - 1) if side == "BUY" else (1 - vwap / book["mid"])) * 1e4, left <= 1e-9


def c_orderbook(panel_qv):
    sp = gs.RAW / "orderbook_sample.json"
    if not sp.exists():
        return None, None
    items = json.loads(sp.read_text(encoding="utf-8"))
    rows = []
    for it in items:
        p = gs.ROOT / "data/snapshots/cryptohftdata_gaps_20261123" / f"binance_futures/{it['day']}/00/{it['symbol']}_orderbook.parquet"
        if not p.exists():
            rows.append(dict(it, status="missing"))
            continue
        try:
            b = book_at(p)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(it, status=f"error {type(e).__name__}"))
            continue
        if b is None:
            rows.append(dict(it, status="no_book"))
            continue
        i100, f100 = impact_bps(b, it["side"], 100)
        i1k, f1k = impact_bps(b, it["side"], 1000)
        d = pd.Timestamp(it["day"], tz="UTC")
        qv = panel_qv[it["symbol"][:-4]].get(d, np.nan) if it["symbol"][:-4] in panel_qv else np.nan
        rows.append(dict(it, status="ok", half_spread_bps=round(b["half_spread_bps"], 2), impact100_bps=i100, impact1k_bps=i1k, full1k=f1k, prior_qv=qv))
    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"].copy()
    ok["bucket"] = np.digitize(ok["prior_qv"].fillna(0.0), OB_EDGES)
    ok["side_cost_bps"] = ok["impact1k_bps"].clip(lower=0) + bas.TAKER_SIDE * 1e4
    summ = dict(n=len(df), ok=len(ok), status=df["status"].value_counts().to_dict(),
                by_kind={k: dict(n=len(g), half_spread_med=round(float(g["half_spread_bps"].median()), 1),
                                 impact1k_med=round(float(g["impact1k_bps"].median()), 1), impact1k_p90=round(float(g["impact1k_bps"].quantile(0.9)), 1),
                                 impact100_med=round(float(g["impact100_bps"].median()), 1), full_depth_seen_1k=round(float(g["full1k"].astype(bool).mean()), 3))
                         for k, g in ok.groupby("kind")},
                bucket_cost_bps={int(k): round(float(g["side_cost_bps"].median()), 1) for k, g in ok.groupby("bucket")},
                bucket_n={int(k): int(len(g)) for k, g in ok.groupby("bucket")})
    return summ, df


def bucket_cost(qv, table):
    b = int(np.digitize([qv if np.isfinite(qv) else 0.0], OB_EDGES)[0])
    keys = sorted(table)
    return table.get(b, table[min(keys, key=lambda k: abs(k - b))]) / 1e4


def c_rerun_xsm(panel, table):
    p = xfu.xsm(xfu.load_panel())
    w = p["w"]
    qv = panel["qvol"].shift(1)
    cost_side = qv.apply(lambda col: col.map(lambda v: bucket_cost(v, table)))
    ret = panel["close"].pct_change(fill_method=None)
    held = w.shift(1).fillna(0.0)
    miss = (held != 0) & ret.isna()
    px = (held * ret.fillna(0.0)).sum(axis=1) - (held.abs() * miss * bas.DELIST_PENALTY).sum(axis=1)
    fu = (-held * panel["fund_sum"].reindex_like(held).fillna(0.0)).sum(axis=1)
    cost = (w.diff().abs().fillna(w.abs()) * cost_side.reindex_like(w).fillna(0.0)).sum(axis=1).shift(1).fillna(0.0)
    return xfu.to_hold_day(px + fu - cost)


def c_rerun_nl(positions, rows, K, table, days):
    costs = []
    for r in rows:
        E = pd.Timestamp(r["entry"], tz="UTC")
        costs.append(bucket_cost(K[r["symbol"]]["quote_volume"].get(E - DAY, np.nan), table))
    return nl_book_with_costs(positions, days, costs)[0]


# ------------------------------------------------------------------ main
def run(ledger=True):
    from research_eval import LEDGER, Ctx, _git, append_ledger
    gs.RAW.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(rc.SEL0, rc.END - DAY, freq="D")
    res = dict(plan=gs.PLAN, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    panel = xfu.load_panel()
    xp = xfu.xsm(panel)
    w_x, xnet = xp["w"], xfu.to_hold_day(xp["net"]).reindex(days).fillna(0.0)
    K, F, ev, rows, positions, _ = gs.nl_positions()
    nnet, wn = nl_book_with_costs(positions, days, [nl.COIN_SIDE] * len(positions))
    G = pd.read_csv(gs.ROOT / "analysis/reports/xsm_full_universe_20261122/raw/stack_daily.csv", index_col=0, parse_dates=True)["G"].reindex(days).fillna(0.0)
    trio = G + gs.W_X * xnet + gs.W_N * nnet
    res["baseline"] = dict(xsm=stats(xnet), nl=stats(nnet), trio=stats(trio))
    res["A1_overlap"] = a1_overlap(w_x, rows, positions)
    res["A2_lots"] = a2_lots(w_x, panel, positions, days, G)
    res["A4_control_no_survival"] = a4_control(K, F, rows, positions)
    ctx = Ctx()

    def stop_variant(key, **kw):
        newpos, res[key] = b1_pessimistic_stops(K, F, rows, positions, **kw)
        net, _ = nl_book_with_costs(newpos, days, [nl.COIN_SIDE] * len(newpos))
        e = ctx.evaluate_series("NL_D10_H28_" + key, net, trades=len(rows))
        d = np.asarray([r["net_bps"] + (nl.unit_net(p1) - nl.unit_net(p0)) * 1e4 - (r["control_bps"] if r["control_bps"] == r["control_bps"] else np.nan)
                        for r, p0, p1 in zip(rows, positions, newpos)])
        ok = np.isfinite(d)
        res[key].update(stats=stats(net), p=e["p"], periods=e["periods"], control_mean_diff_bps=round(float(d[ok].mean()), 1),
                        control_p=nl.month_block_p(d[ok], np.asarray([r["entry"][:7] for r in rows])[ok]))

    stop_variant("B1_stops", source="hour", fill_mode="high")  # plan B1 (pessimistic bound; the kill criterion uses this)
    stop_variant("B1_minute_level", source="minute", fill_mode="level")  # posthoc refinement: stop-market at the level, gap fills at the open
    stop_variant("B1_minute_high", source="minute", fill_mode="high")  # posthoc refinement: trigger minute's high
    Gw = g_daily_weights(days)
    imin, gross = intraday_paths(days, w_x, rows, positions, wn, Gw)
    res["B2_account"] = b2_account(trio, imin, gross)
    res["B3_xsm"] = b3_xsm(w_x)
    summ, obdf = c_orderbook(panel["qvol"])
    res["C_orderbook"] = summ
    if summ and summ["ok"]:
        obdf.to_csv(gs.RAW / "orderbook_measured.csv", index=False)
        tab = summ["bucket_cost_bps"]
        xc = c_rerun_xsm(panel, tab).reindex(days).fillna(0.0)
        nc = c_rerun_nl(positions, rows, K, tab, days)
        res["C_rerun"] = dict(xsm=stats(xc), nl=stats(nc), trio=stats(G + gs.W_X * xc + gs.W_N * nc))
        ex = ctx.evaluate_series("XSM_GAPS_C", xc, trades=int(round(xp["turn"].sum())))
        en = ctx.evaluate_series("NL_GAPS_C", nc, trades=len(rows))
        res["C_rerun"].update(xsm_p=ex["p"], nl_p=en["p"])
    # kill criteria (plan)
    nl_ok = (res["A4_control_no_survival"]["p_diff_le_0"] <= 0.10 and res["B1_stops"]["control_p"] <= 0.10 and res["B1_stops"]["p"] <= 0.10
             and min(res["B1_stops"]["periods"].values()) >= 0)
    if "C_rerun" in res:
        nl_ok = nl_ok and res["C_rerun"]["nl"]["sharpe"] >= 0.5
        xsm_ok = res["C_rerun"]["xsm"]["sharpe"] >= 0.75 and res["C_rerun"]["xsm"]["test"] >= 0
    else:
        xsm_ok = None
    res["verdict"] = dict(nl_to_paper=nl_ok, xsm_to_paper=xsm_ok,
                          start_leverage="1x" if res["B2_account"]["min_equity_over_maint_2x"] < 3 else "2x allowed")
    (gs.RAW / "gaps.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if ledger:
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        recs = [("NL_D10_H28_GAPS_B1", res["B1_stops"]["stats"]["sharpe"], res["B1_stops"]["p"], "OK" if nl_ok else "DROP")]
        if "C_rerun" in res:
            recs += [("XSM_GAPS_C", res["C_rerun"]["xsm"]["sharpe"], res["C_rerun"]["xsm_p"], "OK" if xsm_ok else "DROP"),
                     ("NL_GAPS_C", res["C_rerun"]["nl"]["sharpe"], res["C_rerun"]["nl_p"], "OK" if nl_ok else "DROP")]
        for n, sh, p, st in recs:
            append_ledger(LEDGER, dict(at=at, name=n, family="gaps_v1", source="re-measure", plan=gs.PLAN, code_sha=sha + n, commit=commit,
                                       tool_dirty=dirty, hold=None, posthoc=True, trades=None, sharpe=sh, p=p, q=None, dsr=None, status=st,
                                       flags=["REMEASURE_FROZEN_RULE"]))
    print(json.dumps(res, indent=1, default=str))
    return res
