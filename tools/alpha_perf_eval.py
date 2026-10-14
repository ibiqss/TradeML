"""Economic performance of the pre-registered hypotheses H1-H3 (analysis/strategy_factory/ideas/alpha_research_20261014/
HYPOTHESES.md, commit 22e4dd86). Historical, previously inspected data only: nothing here is OOS or confirmation.

H1 = K3 (train-selected grid point) + forced_selling_rebound_long_72h (fixed rule); H2 = K5 + K6 (train-selected points);
H3 = K4 (train-selected point). Rules, grids and executions are the existing ones (tools/playbook_param_wf.py,
tools/playbook_study.simulate, tools/delay_profile_screen.py); no new parameters or filters.
Selection (train 2022-03-01 -> 2024-07-01 only): grid point maximising the plateau median (point + its +-1 neighbours) of the
lower bound mean - 1 x cluster-robust SE (overlapping holding windows across coins = one cluster); no trade-count gate.
Accounting: trades marked to market on hourly closes, booked daily; one open position per coin per strategy (later overlapping
trade skipped); standalone notional 1/3 equity per trade (max gross 1.0); portfolio = 3 equal sub-accounts (1/9 per trade).
Costs: 20 bps round trip (10 bps/side assumed: 5 bps exchange fee + 5 bps assumed slippage) and a 40 bps stress; actual funding.

Usage: python tools/alpha_perf_eval.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402
import playbook_param_wf as pw  # noqa: E402
import playbook_study as ps  # noqa: E402
from research.validation import staged_gates as sg  # noqa: E402

TRAIN = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC"))
TEST = (pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
FULL = (TRAIN[0], TEST[1])
WINDOWS = dict(train=TRAIN, historical_test_seen=TEST, full=FULL)
WF_YEARS = (2023, 2024, 2025, 2026)
COSTS = {"rt20": 0.0, "rt40": 0.002}  # extra cost on top of the 20 bps already inside every trade's net
STRATS = {"H1_forced_flow": ["K3", "FS72"], "H2_failed_breakout": ["K5", "K6"], "H3_spot_led": ["K4"]}


# ---------------------------------------------------------------- trades
def rich_simulate(a, index, pb):
    """tools/playbook_study.simulate with entry/exit indices kept (net is asserted identical)."""
    side, H, W = pb["side"], pb["H"], pb["W"]
    o, h, l, c, fund = a["open"], a["high"], a["low"], a["close"], a["fund_hourly"]
    setup, conf = np.nan_to_num(pb["setup"]).astype(bool), np.nan_to_num(pb["conf"]).astype(bool)
    n, first, trades, free = len(c), int(np.searchsorted(index, ps.START)), [], 0
    for i in np.flatnonzero(setup):
        if i < first or i < free:
            continue
        window = range(i, i + 1) if pb["same_bar"] else range(i + 1, min(i + W + 1, n))
        j = next((j for j in window if j >= free and conf[j] and bool(pb["trig"](i, j))), None)
        if j is None:
            continue
        e = j
        stop = float(pb["stop"](i, j))
        if e + H >= n or not (np.isfinite(stop) and np.isfinite(c[e])):
            continue
        entry = c[e]
        exit_price, k = None, e
        if (side == 1 and entry <= stop) or (side == -1 and entry >= stop):
            exit_price = entry
        else:
            for k in range(e + 1, e + H + 1):
                if side == 1 and l[k] <= stop:
                    exit_price = min(o[k], stop)
                    break
                if side == -1 and h[k] >= stop:
                    exit_price = max(o[k], stop)
                    break
            else:
                k, exit_price = e + H, c[e + H]
        paid = float(np.nansum(fund[e + 1:k + 1]))
        gross = side * (exit_price / entry - 1)
        trades.append(dict(entry_time=index[e], exit_time=index[k], side=int(side), entry_px=float(entry), exit_px=float(exit_price),
                           gross=float(gross), funding=float(-side * paid), net=float(gross - ps.COST - side * paid), hours=int(k - e)))
        free = k + 1
    return trades


def playbook_points(data, code):
    grid = pw.GRIDS[code]
    pts = {}
    for idx in itertools.product(range(3), repeat=4):
        params = tuple(grid[k][idx[k]] for k in range(4))
        tr = []
        for s, (a, index) in data.items():
            pb = pw.build(code, params, a, s)
            if pb is None:
                continue
            got = rich_simulate(a, index, pb)
            ref = ps.simulate(a, index, pb)
            assert [round(x["net"], 12) for x in got] == [round(x["net"], 12) for x in ref], (code, params, s)
            tr += [dict(x, symbol=s) for x in got]
        pts[idx] = dict(params=params, trades=pd.DataFrame(tr))
    return pts


def forced_selling_trades():
    import rare_event_extension as rx
    ev, _, _ = rx.forced_selling(np.random.default_rng(0))
    ev = ev.copy()
    ev["entry_time"] = pd.to_datetime(ev["entry_time"], utc=True)
    ev["exit_time"] = pd.to_datetime(ev["exit_time"], utc=True)
    ev["funding"] = 0.0  # delay_profile gross already contains funding cash
    ev["hours"] = 72
    ev["entry_px"] = np.nan
    return ev[["symbol", "side", "entry_time", "exit_time", "gross", "funding", "net", "hours", "entry_px"]]


def cluster_stats(tr):
    if len(tr) < 2:
        return dict(n=len(tr), mean=float(tr["net"].mean() * 1e4) if len(tr) else None, se=None, G=len(tr))
    cid = sg.interval_clusters(tr["entry_time"].to_numpy(), tr["exit_time"].to_numpy())
    se, G = sg.cluster_se(tr["net"].to_numpy() * 1e4, cid)
    return dict(n=len(tr), mean=float(tr["net"].mean() * 1e4), se=se, G=G)


def lb(tr):
    s = cluster_stats(tr)
    return s["mean"] - s["se"] if s["se"] else -1e9


def select(pts, lo, hi):
    def win(df):
        return df[(df["entry_time"] >= lo) & (df["entry_time"] < hi)] if len(df) else df
    lbs = {ix: lb(win(p["trades"])) if len(p["trades"]) else -1e9 for ix, p in pts.items()}
    def plateau(ix):
        vals = [lbs[ix]]
        for k in range(4):
            for st in (-1, 1):
                nb = list(ix)
                nb[k] += st
                if 0 <= nb[k] <= 2:
                    vals.append(lbs[tuple(nb)])
        return float(np.median(vals))
    best = max(pts, key=plateau)
    return best, plateau(best), lbs


def one_per_coin(tr):
    tr = tr.sort_values("entry_time").reset_index(drop=True)
    keep, busy = [], {}
    for i, r in tr.iterrows():
        if r.symbol in busy and r.entry_time <= busy[r.symbol]:
            continue
        keep.append(i)
        busy[r.symbol] = r.exit_time
    return tr.loc[keep].reset_index(drop=True), len(tr) - len(keep)


# ---------------------------------------------------------------- accounting
def daily_book(tr, frames, notional, extra_cost):
    """Mark-to-market on hourly closes; final value forced to the realised trade gross; costs at entry/exit; funding at exit."""
    days = pd.date_range(FULL[0], FULL[1], freq="D", tz="UTC")
    pnl = pd.Series(0.0, index=days)
    gross_exp = pd.Series(0.0, index=days)
    for r in tr.itertuples():
        c = frames[r.symbol]["close"]
        path = c[(c.index > r.entry_time) & (c.index < r.exit_time)]
        ep = r.entry_px if np.isfinite(r.entry_px) else float(c.asof(r.entry_time))
        vals = r.side * (path / ep - 1)
        vals = pd.concat([pd.Series([0.0], index=[r.entry_time]), vals, pd.Series([r.gross + r.funding], index=[r.exit_time])])
        inc = vals.diff().fillna(0.0)
        inc.iloc[0] -= (ps.COST + extra_cost) / 2
        inc.iloc[-1] -= (ps.COST + extra_cost) / 2
        d = inc.groupby(inc.index.floor("D")).sum() * notional
        pnl = pnl.add(d, fill_value=0.0)
        held = pd.date_range(r.entry_time.floor("D"), r.exit_time.floor("D"), freq="D", tz="UTC")
        gross_exp = gross_exp.add(pd.Series(notional, index=held), fill_value=0.0)
    return pnl.reindex(days).fillna(0.0), gross_exp.reindex(days).fillna(0.0)


def nw_ols(y, x, lags=5):
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += (1 - L / (lags + 1)) * (G + G.T)
    inv = np.linalg.inv(X.T @ X)
    V = inv @ S @ inv
    return b, b / np.sqrt(np.diag(V))


def trade_metrics(tr, extra_cost):
    if len(tr) == 0:
        return dict(trades=0)
    net = (tr["net"] - extra_cost).to_numpy() * 1e4
    wins, losses = net[net > 0], net[net <= 0]
    streak = cur = 0
    for v in net[np.argsort(tr["entry_time"].to_numpy())]:
        cur = cur + 1 if v <= 0 else 0
        streak = max(streak, cur)
    order = np.sort(net)[::-1]
    cs = cluster_stats(tr.assign(net=tr["net"] - extra_cost))
    return dict(trades=int(len(net)), win_rate=round(float((net > 0).mean()), 3), avg_net_bps=round(float(net.mean()), 1),
                median_net_bps=round(float(np.median(net)), 1), profit_factor=round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else None,
                avg_holding_hours=round(float(tr["hours"].mean()), 1), longest_losing_streak=int(streak),
                top5_trades_share_of_net_sum=round(float(order[:5].sum() / net.sum()), 2) if net.sum() != 0 else None,
                independent_clusters=cs["G"], cluster_t=round(cs["mean"] / cs["se"], 2) if cs["se"] else None,
                by_coin={s: dict(trades=int((tr.symbol == s).sum()), avg_net_bps=round(float(net[(tr.symbol == s).to_numpy()].mean()), 1) if (tr.symbol == s).any() else None,
                                 win_rate=round(float((net[(tr.symbol == s).to_numpy()] > 0).mean()), 3) if (tr.symbol == s).any() else None)
                         for s in cc.SYMBOLS})


def book_metrics(d, exp, mkt, crowd):
    if len(d) == 0 or d.std() == 0:
        return dict(total_net_pct=0.0)
    eq = (1 + d).cumprod()
    yrs = len(d) / 365
    downside = d[d < 0].std() * math.sqrt(365) if (d < 0).any() else None
    b, t = nw_ols(d.to_numpy(), mkt.reindex(d.index).fillna(0).to_numpy())
    turnover = None
    return dict(total_net_pct=round(float((eq.iloc[-1] - 1) * 100), 1), annualized_net_pct=round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 1),
                sharpe=round(float(d.mean() / d.std() * math.sqrt(365)), 2), sortino=round(float(d.mean() * 365 / downside), 2) if downside else None,
                max_drawdown_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                capital_utilization_mean_gross=round(float(exp.reindex(d.index).mean()), 3), capital_utilization_max_gross=round(float(exp.reindex(d.index).max()), 3),
                exposure_adjusted_alpha_ann_pct=round(float(b[0] * 365 * 100), 1), alpha_nw_t=round(float(t[0]), 2), market_beta=round(float(b[1]), 3),
                corr_with_crowd_ma200=round(float(d.corr(crowd.reindex(d.index).fillna(0))), 3),
                yearly_net_pct={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in d.groupby(d.index.year)},
                yearly_max_dd_pct={str(y): round(float(((1 + g).cumprod() / (1 + g).cumprod().cummax() - 1).min() * 100), 1) for y, g in d.groupby(d.index.year)})


def cut(x, w, col="entry_time"):
    if isinstance(x, pd.DataFrame):
        return x[(x[col] >= w[0]) & (x[col] < w[1])]
    return x[(x.index >= w[0]) & (x.index < w[1])]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    data = {}
    for s in cc.SYMBOLS:
        f = frames[s]
        data[s] = (pw.extend(ps.arrays(f), f), f.index)
    mkt = pd.concat([frames[s]["close"].pct_change() for s in cc.SYMBOLS], axis=1).mean(axis=1)
    mkt = mkt.groupby(mkt.index.floor("D")).sum()
    crowd = cb.daily_book(frames, cb.crowd_ma200)
    res = dict(schema_version="alpha_perf_eval_v1", hypotheses_commit="22e4dd86", status="HISTORICAL_PREVIOUSLY_INSPECTED_NOT_OOS_NOT_CONFIRMATION",
               cost_assumptions=dict(base_rt_bps=20, base_split="10 bps/side = 5 bps exchange taker fee (Binance USDⓈ-M VIP0, external) + 5 bps assumed slippage",
                                     stress_rt_bps=40, funding="actual Binance funding", spread_measured=False),
               windows={k: [str(v[0].date()), str(v[1].date())] for k, v in WINDOWS.items()}, components={}, strategies={}, portfolio={})
    comp_trades, comp_wf = {}, {}
    for code in ("K3", "K4", "K5", "K6"):
        pts = playbook_points(data, code)
        ix, score, lbs = select(pts, *TRAIN)
        chosen = pts[ix]
        tr = chosen["trades"]
        # parameter stability: rank correlation of grid point net bps between train and the seen test window
        def wnet(df, w):
            x = cut(df, w) if len(df) else df
            return float(x["net"].mean() * 1e4) if len(x) else np.nan
        tr_net = pd.Series({k: wnet(p["trades"], TRAIN) for k, p in pts.items()})
        te_net = pd.Series({k: wnet(p["trades"], TEST) for k, p in pts.items()})
        ok = tr_net.notna() & te_net.notna()
        rank_corr = float(tr_net[ok].rank().corr(te_net[ok].rank())) if ok.sum() > 3 else None
        chosen_test_rank = float((te_net[ok] < te_net[ix]).mean()) if ok[ix] else None
        # walk-forward: re-select each year on all data before it, trade that year
        wf = []
        for y in WF_YEARS:
            lo, hi = pd.Timestamp(f"{y}-01-01", tz="UTC"), pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
            wix, _, _ = select(pts, TRAIN[0], lo)
            seg = cut(pts[wix]["trades"], (lo, min(hi, FULL[1]))) if len(pts[wix]["trades"]) else pts[wix]["trades"]
            wf.append(seg.assign(wf_year=y, wf_params=str(pts[wix]["params"])))
        comp_wf[code] = pd.concat(wf, ignore_index=True) if wf else pd.DataFrame()
        trs, tes = cluster_stats(cut(tr, TRAIN)), cluster_stats(cut(tr, TEST))
        disc = sg.discovery_status(mean_net_bps=trs["mean"], cost_bps=20.0, n_obs=trs["n"], se_bps=trs["se"], effective_n=trs["G"], se_method="interval_cluster")
        folds = []
        for lo, hi in ((TEST[0], pd.Timestamp("2025-01-01", tz="UTC")), (pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC")),
                       (pd.Timestamp("2026-01-01", tz="UTC"), TEST[1])):
            fs = cluster_stats(cut(tr, (lo, hi)))
            folds.append((fs["mean"], fs["se"]))
        nb_means = []
        for k in range(4):
            for st in (-1, 1):
                nb = list(ix)
                nb[k] += st
                if 0 <= nb[k] <= 2 and len(pts[tuple(nb)]["trades"]):
                    nb_means.append(wnet(pts[tuple(nb)]["trades"], TEST))
        val = sg.validation_status(fold_means_bps=[f[0] for f in folds if f[0] is not None], fold_ses_bps=[f[1] for f in folds if f[0] is not None],
                                   neighbor_means_bps=[v for v in nb_means if np.isfinite(v)], cost_stress_mean_bps=(tes["mean"] - 10) if tes["mean"] is not None else None)
        res["components"][code] = dict(selected_params=chosen["params"], plateau_lower_bound_bps=round(score, 1),
                                       grid_points_with_trades=int(sum(len(p["trades"]) > 0 for p in pts.values())),
                                       train=dict(n=trs["n"], clusters=trs["G"], mean_net_bps=round(trs["mean"], 1) if trs["mean"] is not None else None,
                                                  se_bps=round(trs["se"], 1) if trs["se"] else None),
                                       historical_test_seen=dict(n=tes["n"], clusters=tes["G"], mean_net_bps=round(tes["mean"], 1) if tes["mean"] is not None else None,
                                                                 se_bps=round(tes["se"], 1) if tes["se"] else None),
                                       parameter_stability=dict(grid_rank_corr_train_vs_test=round(rank_corr, 3) if rank_corr is not None else None,
                                                                chosen_point_test_percentile=round(chosen_test_rank, 2) if chosen_test_rank is not None else None,
                                                                grid_test_positive_share=round(float((te_net[ok] > 0).mean()), 2) if ok.any() else None),
                                       walk_forward_selected_params={str(y): str(g["wf_params"].iloc[0]) if len(g) else None for y, g in comp_wf[code].groupby("wf_year")} if len(comp_wf[code]) else {},
                                       staged_discovery_train=dict(status=disc["status"], z=round(disc["z"], 2) if disc["z"] is not None else None, se_quality=disc["se_quality"]),
                                       staged_validation_seen_test=dict(status=val["status"], z=round(val.get("z", float("nan")), 2) if "z" in val else None))
        comp_trades[code] = tr
        print(code, json.dumps(res["components"][code], default=str), flush=True)
    fs = forced_selling_trades()
    comp_trades["FS72"] = fs
    comp_wf["FS72"] = cut(fs, (pd.Timestamp("2023-01-01", tz="UTC"), FULL[1]))
    fst = cluster_stats(cut(fs, TRAIN))
    disc = sg.discovery_status(mean_net_bps=fst["mean"], cost_bps=20.0, n_obs=fst["n"], se_bps=fst["se"], effective_n=fst["G"], se_method="interval_cluster")
    res["components"]["FS72"] = dict(selected_params="fixed rule (no parameters)", train=dict(n=fst["n"], clusters=fst["G"], mean_net_bps=round(fst["mean"], 1)),
                                     historical_test_seen={k: (round(v, 1) if isinstance(v, float) else v) for k, v in cluster_stats(cut(fs, TEST)).items()},
                                     staged_discovery_train=dict(status=disc["status"], z=round(disc["z"], 2) if disc["z"] is not None else None),
                                     note="window 2022-03-01 -> 2026-10-08; BTC/ETH funding before 2023-08 unavailable in this source (counted 0)")
    # overlap between the two H1 definitions
    k3 = comp_trades["K3"]
    ov = sum(((fs.symbol == r.symbol) & (fs.entry_time <= r.exit_time) & (fs.exit_time >= r.entry_time)).any() for r in k3.itertuples()) if len(k3) else 0
    res["components"]["H1_overlap"] = dict(k3_trades=int(len(k3)), k3_trades_overlapping_a_forced_selling_event=int(ov))

    all_trades, books = [], {}
    for name, comps in STRATS.items():
        tr = pd.concat([comp_trades[c].assign(component=c) for c in comps], ignore_index=True)
        tr, skipped = one_per_coin(tr)
        wf = pd.concat([comp_wf[c].assign(component=c) for c in comps], ignore_index=True)
        wf, _ = one_per_coin(wf)
        entry = dict(components=comps, overlap_skipped_trades=int(skipped), windows={}, walk_forward={})
        for cost_name, extra in COSTS.items():
            d, exp = daily_book(tr, frames, 1 / 3, extra)
            books[(name, cost_name)] = (d, exp)
            for wname, w in WINDOWS.items():
                entry["windows"].setdefault(wname, {})[cost_name] = dict(trades=trade_metrics(cut(tr, w), extra), book=book_metrics(cut(d, w), cut(exp, w), mkt, crowd))
            dwf, ewf = daily_book(wf, frames, 1 / 3, extra)
            entry["walk_forward"][cost_name] = dict(trades=trade_metrics(wf, extra), book=book_metrics(cut(dwf, (pd.Timestamp("2023-01-01", tz="UTC"), FULL[1])),
                                                                                                    cut(ewf, (pd.Timestamp("2023-01-01", tz="UTC"), FULL[1])), mkt, crowd))
        d20 = books[(name, "rt20")][0]
        entry["monthly_net_pct_rt20"] = {str(k)[:7]: round(float(((1 + g).prod() - 1) * 100), 2) for k, g in d20.groupby(d20.index.to_period("M"))}
        net_full = trade_metrics(cut(tr, FULL), 0.0).get("avg_net_bps")
        entry["net_negative_after_costs"] = {c: bool((trade_metrics(cut(tr, FULL), x).get("avg_net_bps") or 0) <= 0) for c, x in COSTS.items()}
        res["strategies"][name] = entry
        all_trades.append(tr.assign(strategy=name))
        print(name, json.dumps({w: {c: (v["trades"].get("avg_net_bps"), v["book"].get("total_net_pct"), v["book"].get("sharpe")) for c, v in entry["windows"][w].items()} for w in entry["windows"]}), flush=True)
    for cost_name, extra in COSTS.items():
        parts = [books[(n, cost_name)] for n in STRATS]
        d = sum(p[0] for p in parts) / 3
        exp = sum(p[1] for p in parts) / 3
        res["portfolio"][cost_name] = {w: book_metrics(cut(d, wv), cut(exp, wv), mkt, crowd) for w, wv in WINDOWS.items()}
        res["portfolio"][cost_name]["strategy_daily_corr_full"] = {f"{a}~{b}": round(float(books[(a, cost_name)][0].corr(books[(b, cost_name)][0])), 3)
                                                                   for a, b in itertools.combinations(STRATS, 2)}
    out.mkdir(parents=True, exist_ok=True)
    ledger = pd.concat(all_trades, ignore_index=True)
    ledger["net_rt40"] = ledger["net"] - 0.002
    ledger["window"] = np.where(ledger["entry_time"] < TRAIN[1], "train", "historical_test_seen")
    ledger.to_csv(out / "trade_ledger.csv", index=False)
    (out / "alpha_perf_eval.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("portfolio", json.dumps(res["portfolio"]["rt20"]["full"], default=str))


if __name__ == "__main__":
    main()
