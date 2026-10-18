"""Loss post-mortem of CROWD (P3 base positions) and K2C4: where and why we lose. Descriptive only (any fix it suggests is post-hoc and must be
pre-registered before testing). Real fee profile USDT + BNB (analysis/reports/real_cost_20261018).

A. CROWD trades (per coin, contiguous same-side position; equity terms, 1/3 per coin): context at entry, what happened during the trade, loss types.
B. K2C4 losing trades: stop vs time, gap beyond the stop, context.
C. Portfolio (CROWD + K2C4, equal risk) drawdown episodes: depth, length, sleeve contributions, market move.
Usage: python tools/loss_postmortem.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402


def crowd_trades(lab):
    days = lab.days
    rows, books = [], {}
    for s in ca.REF:
        f = lab.fr[s]
        w = lab.w[s].fillna(0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        n = s20.win(n, sr.START, sr.END)
        books[s] = n
        c = f["close"]
        cd = c.reindex(days)
        dvol = cd.pct_change(fill_method=None).rolling(30, min_periods=20).std()
        sma = cd.rolling(200, min_periods=150).mean()
        side = np.sign(w.reindex(n.index).fillna(0.0))
        run = (side != side.shift()).cumsum()
        for _, g in side.groupby(run):
            sd = g.iloc[0]
            if sd == 0:
                continue
            d0, d1 = g.index[0], g.index[-1]
            pnl = n.loc[d0:d1]
            px = c.loc[d0:d1 + pd.Timedelta(days=1)]
            if len(px) < 2:
                continue
            path = sd * (px / px.iloc[0] - 1)
            move = float(path.iloc[-1])
            sig = float(dvol.get(d0, np.nan))
            z0 = float(f["z24"].get(d0, np.nan))
            z1 = float(f["z24"].get(d0 + pd.Timedelta(days=1), np.nan))  # 24h after entry (at exit z has shrunk by construction)
            crowd_dir = -sd  # the crowd sits on the other side
            day_moves = sd * cd.pct_change(fill_method=None).shift(-1).loc[d0:d1]
            rows.append(dict(
                coin=s, side=int(sd), start=d0, end=d1, days=len(g), pnl=float(pnl.sum()), worst_day_pnl=float(pnl.min()),
                worst_day_share=float(pnl.min() / pnl.sum()) if pnl.sum() < 0 else np.nan,
                move=move, mae=float(path.min()), sigma_d=sig, move_in_sigma=move / (sig * math.sqrt(len(g))) if sig > 0 else np.nan,
                worst_day_move_sigma=float(day_moves.min() / sig) if sig > 0 and len(day_moves.dropna()) else np.nan,
                with_ma200=bool((cd.get(d0, np.nan) > sma.get(d0, np.nan)) == (sd > 0)) if np.isfinite(sma.get(d0, np.nan)) else None,
                z_entry=z0 * crowd_dir if np.isfinite(z0) else np.nan,  # crowd extremity at entry (positive)
                crowd_grew=bool((z1 - z0) * np.sign(z0) > 0) if np.isfinite(z0) and np.isfinite(z1) else None,
                prior72h_in_our_dir=float(sd * f["ret_72h"].get(d0, np.nan)) if "ret_72h" in f else np.nan,
                trend_agrees=float(np.sign(f["tsmom"].get(d0, np.nan)) * sd), vol_regime=float(f["rv7_rv90"].get(d0, np.nan)),
                funding_z=float(f["funding_z"].get(d0, np.nan) * sd), oi72_z=float(f["oi_72h_z"].get(d0, np.nan)), year=d0.year))
    return pd.DataFrame(rows), books


def classify(t):
    if t.pnl >= 0:
        return "WIN"
    if np.isfinite(t.worst_day_share) and t.worst_day_share >= 0.6 and np.isfinite(t.worst_day_move_sigma) and t.worst_day_move_sigma <= -3:
        return "SHOCK"
    if np.isfinite(t.move_in_sigma) and t.move_in_sigma <= -1 and t.crowd_grew:
        return "CROWD_RIGHT_TREND"
    if np.isfinite(t.move_in_sigma) and t.move_in_sigma <= -1:
        return "TREND_AGAINST"
    return "CHOP_COSTS"


def buckets(T, col, bins=None, labels=None):
    x = T[col] if bins is None else pd.cut(T[col], bins, labels=labels)
    g = T.groupby(x, observed=True)
    return {str(k): dict(n=int(len(v)), win=round(float((v.pnl > 0).mean()), 2), pnl_pct=round(float(v.pnl.sum() * 100), 1),
                         loss_pct=round(float(v.pnl[v.pnl < 0].sum() * 100), 1), avg_bps=round(float(v.pnl.mean() * 1e4), 1)) for k, v in g}


def dd_episodes(x, k=6):
    eq = (1 + x).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1
    eps, i = [], 0
    idx = dd.index
    while i < len(dd):
        if dd.iloc[i] < 0:
            j = i
            while j < len(dd) and dd.iloc[j] < 0:
                j += 1
            seg = dd.iloc[i:j]
            eps.append(dict(start=idx[i - 1] if i > 0 else idx[i], trough=seg.idxmin(), end=idx[j] if j < len(dd) else None, depth=float(seg.min()),
                            days=int(j - i)))
            i = j
        else:
            i += 1
    return sorted(eps, key=lambda e: e["depth"])[:k]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    res = dict(schema_version="loss_postmortem_v1", status="DESCRIPTIVE")
    # A — CROWD
    T, books = crowd_trades(lab)
    T["type"] = [classify(t) for t in T.itertuples()]
    L, W = T[T.pnl < 0], T[T.pnl >= 0]
    tot_loss = float(L.pnl.sum())
    res["crowd_summary"] = dict(trades=len(T), win_rate=round(float((T.pnl > 0).mean()), 3), avg_win_bps=round(float(W.pnl.mean() * 1e4), 1),
                                avg_loss_bps=round(float(L.pnl.mean() * 1e4), 1), total_pnl_pct=round(float(T.pnl.sum() * 100), 1),
                                total_loss_pct=round(tot_loss * 100, 1))
    res["crowd_loss_types"] = {k: dict(n=int(len(v)), loss_pct=round(float(v.pnl.sum() * 100), 1), share_of_losses=round(float(v.pnl.sum() / tot_loss), 2),
                                       avg_days=round(float(v.days.mean()), 1), avg_move_sigma=round(float(v.move_in_sigma.mean()), 2))
                               for k, v in L.groupby("type")}
    feats = ["days", "move_in_sigma", "mae", "z_entry", "prior72h_in_our_dir", "trend_agrees", "vol_regime", "funding_z", "oi72_z"]
    res["crowd_winners_vs_losers_median"] = {c: dict(win=round(float(W[c].median()), 3), loss=round(float(L[c].median()), 3)) for c in feats}
    res["crowd_crowd_grew_share"] = dict(win=round(float(W.crowd_grew.mean()), 2), loss=round(float(L.crowd_grew.mean()), 2))
    res["crowd_by"] = dict(side=buckets(T, "side"), with_ma200=buckets(T, "with_ma200"), coin=buckets(T, "coin"), year=buckets(T, "year"),
                           trend_agrees=buckets(T, "trend_agrees"),
                           vol_regime=buckets(T, "vol_regime", [0, 0.7, 1.0, 1.4, 99], ["calm<0.7", "0.7-1", "1-1.4", "hot>1.4"]),
                           z_entry=buckets(T, "z_entry", [-9, 0.75, 1.0, 1.5, 99], ["0.5-0.75", "0.75-1", "1-1.5", ">1.5"]),
                           days=buckets(T, "days", [0, 1, 3, 7, 14, 999], ["1", "2-3", "4-7", "8-14", ">14"]))
    worst = T.nsmallest(12, "pnl")
    res["crowd_worst_trades"] = [dict(coin=r.coin, side=r.side, start=str(r.start.date()), days=r.days, pnl_pct=round(r.pnl * 100, 2), move_pct=round(r.move * 100, 1),
                                      move_sigma=round(r.move_in_sigma, 2), type=r.type, with_ma200=r.with_ma200, crowd_grew=r.crowd_grew) for r in worst.itertuples()]
    # B — K2C4
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    tr = [t for t in tr if t["status"] != "PENDING"]
    K = pd.DataFrame(tr)
    K["stop_dist"] = (K["stop"] / K["entry"] - 1) * K["side"]
    K["gap_beyond_stop"] = np.where(K["status"] == "STOP", -K["side"] * (K["exit"] - K["stop"]) / K["entry"], 0.0)
    for c in ("ret_72h_z", "oi_72h_z", "funding_z", "tsmom", "rv7_rv90", "global_ls_z"):
        K[c] = [float(data[t["symbol"]][c][t["j"]]) for t in tr]
    KL = K[K["net"] < 0]
    res["k2c4_summary"] = dict(trades=len(K), win_rate=round(float((K.net > 0).mean()), 3), avg_win_pct=round(float(K[K.net > 0].net.mean() * 100), 2),
                               avg_loss_pct=round(float(KL.net.mean() * 100), 2),
                               by_exit={k: dict(n=int(len(v)), avg_pct=round(float(v.net.mean() * 100), 2)) for k, v in K.groupby("status")},
                               by_playbook={k: dict(n=int(len(v)), win=round(float((v.net > 0).mean()), 2), avg_pct=round(float(v.net.mean() * 100), 2)) for k, v in K.groupby("playbook")},
                               by_side={str(int(k)): dict(n=int(len(v)), avg_pct=round(float(v.net.mean() * 100), 2)) for k, v in K.groupby("side")},
                               stop_dist_median_pct=round(float(K.stop_dist.abs().median() * 100), 1),
                               gap_beyond_stop_pct=dict(median=round(float(K.loc[K.status == "STOP", "gap_beyond_stop"].median() * 100), 2),
                                                        worst=round(float(K.loc[K.status == "STOP", "gap_beyond_stop"].max() * 100), 2)))
    res["k2c4_winners_vs_losers_median"] = {c: dict(win=round(float(K[K.net > 0][c].median()), 2), loss=round(float(KL[c].median()), 2))
                                            for c in ("ret_72h_z", "oi_72h_z", "funding_z", "tsmom", "rv7_rv90", "global_ls_z", "stop_dist")}
    res["k2c4_worst"] = [dict(symbol=r.symbol, playbook=r.playbook, side=int(r.side), entry=str(r.entry_time), status=r.status, net_pct=round(r.net * 100, 2),
                              stop_dist_pct=round(r.stop_dist * 100, 1), gap_beyond_stop_pct=round(r.gap_beyond_stop * 100, 2)) for r in K.nsmallest(8, "net").itertuples()]
    # C — portfolio drawdowns
    M = lab.p3(1, 0, 0, 0)
    Kd = kr.daily_mtm(tr, data).reindex(M.index).fillna(0.0)
    X = pd.DataFrame(dict(CROWD=M, K2C4=Kd))
    sel = X[X.index < s20.SEL1]
    w = {k: 1 / sel[k].std() for k in X}
    tot = sum(w.values())
    P = sum(X[k] * w[k] / tot for k in X)
    P = P * (0.20 / (P.std() * math.sqrt(365)))  # shown at 20 % annual vol
    sc = 0.20 / (sum(X[k] * w[k] / tot for k in X).std() * math.sqrt(365))
    btc = lab.fr["BTC"]["close"].reindex(lab.days)
    eps = []
    for e in dd_episodes(P):
        a, b = e["start"], e["trough"]
        seg = X.loc[(X.index > a) & (X.index <= b)]
        crowd_coin = {s: round(float(books[s].loc[(books[s].index > a) & (books[s].index <= b)].sum() * w["CROWD"] / tot * sc * 100), 1) for s in ca.REF}
        eps.append(dict(start=str(a.date()), trough=str(b.date()), recovered=str(e["end"].date()) if e["end"] is not None else None, depth_pct=round(e["depth"] * 100, 1),
                        days_underwater=e["days"], crowd_part_pct=round(float(seg.CROWD.sum() * w["CROWD"] / tot * sc * 100), 1),
                        k2c4_part_pct=round(float(seg.K2C4.sum() * w["K2C4"] / tot * sc * 100), 1), crowd_by_coin_pct=crowd_coin,
                        btc_move_pct=round(float((btc.asof(b) / btc.asof(a) - 1) * 100), 1)))
    res["portfolio_dd_episodes_at_20pct_vol"] = eps
    # K2C4 concurrency on its worst days: how many positions were open, on which side
    worst_days = Kd.nsmallest(6)
    conc = []
    for d, v in worst_days.items():
        open_ = [t for t in tr if t["entry_time"].floor("D") <= d and data[t["symbol"]]["_index"][t["exit_j"]].floor("D") >= d]
        conc.append(dict(day=str(d.date()), k2c4_day_pct=round(float(v * 100), 2), open_positions=len(open_),
                         detail=[f"{t['symbol']} {t['playbook']} {'L' if t['side'] > 0 else 'S'} {t['status']} {t['net']*100:+.1f}%" for t in open_]))
    res["k2c4_worst_days_concurrency"] = conc
    allc = pd.Series(0, index=Kd.index)
    for t in tr:
        a, b = t["entry_time"].floor("D"), data[t["symbol"]]["_index"][t["exit_j"]].floor("D")
        allc.loc[(allc.index >= a) & (allc.index <= b)] += 1
    res["k2c4_open_positions_share"] = {str(k): round(float(v), 3) for k, v in allc[allc.index >= sr.START].value_counts(normalize=True).sort_index().items()}
    (out / "loss_postmortem.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    T.to_csv(out / "crowd_trades.csv", index=False)
    K.to_csv(out / "k2c4_trades.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "crowd_by"}, indent=1, default=str), flush=True)
    for k, v in res["crowd_by"].items():
        print(f"\nCROWD by {k}:", flush=True)
        for kk, vv in v.items():
            print(f"   {kk:10s} {vv}", flush=True)


if __name__ == "__main__":
    main()
