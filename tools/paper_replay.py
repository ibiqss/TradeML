"""Paper vs backtest replay (2026-11-11): does the research engine, fed the refreshed archive, reproduce every paper decision and day, and were the paper days seen in history?

1. Decisions: z24, side and weight per coin and day, research (Vision archive) vs paper (decisions.jsonl, live API).
2. Days: per coin and decision day, the paper leg's net (legs/legs.json) vs the research book over the same 24 h, once with the paper's cost constants (mechanics must match)
   and once with the research profile REAL_USDT_BNB (the cost assumption difference).
3. History: where the paper period sits in the backtest distribution (day returns, 28-day windows, crowd levels such as all three |z24| > 2).
Usage: python tools/paper_replay.py STATE_DIR OUT_DIR --snapshot data/snapshots/refresh_20261111 --end 2026-11-11
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_variants as cv  # noqa: E402  (sets cc.SNAP / cc.END on import; overridden below)
import combo_context_study as cc  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import intraday_engine as ie  # noqa: E402
import research_core as rc  # noqa: E402
from crowd_signal_variants import weights  # noqa: E402

H = pd.Timedelta(hours=1)
PAPER_COSTS = dict(maker=0.0002, fallback=0.0006)  # tools/crowd_paper_legs.py MAKER / FALLBACK


def hourly_book(f, w, win, maker, fallback):
    """crowd_economics.coin_book (maker mode, coefficient 1/3) as an hourly series, so it can be grouped by decision day."""
    pos_d = (w / 3).fillna(0.0)
    held = pos_d.reindex(f.index).ffill().fillna(0.0).shift(1).fillna(0.0)
    r = held * f["close"].pct_change(fill_method=None).fillna(0.0) - held * f["fund_hourly"]
    d = (pos_d - pos_d.shift(1).fillna(0.0)).to_numpy()
    P = f["close"].reindex(pos_d.index).to_numpy()
    ent = win.reindex(pos_d.index)
    filled = np.where(d > 0, ent["fmin"].to_numpy() < P * (1 - ce.THROUGH), ent["fmax"].to_numpy() > P * (1 + ce.THROUGH))
    slip = np.where(np.isfinite(ent["c60"].to_numpy()), d * (ent["c60"].to_numpy() / P - 1), 0.0)
    c = pd.Series(np.where(d == 0, 0.0, np.where(filled, np.abs(d) * maker, np.abs(d) * fallback + slip)), index=pos_d.index)
    c.index = c.index + H
    return r - c.reindex(f.index).fillna(0.0)


def by_decision_day(hourly):
    """Sum of the hours D+1h .. D+24h, labelled D (the position decided at D's 00:00)."""
    x = hourly.copy()
    x.index = x.index - H
    return x.groupby(x.index.floor("D")).sum()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("out")
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    state, out = Path(a.state), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    snap = (ROOT / a.snapshot).resolve()
    end = pd.Timestamp(a.end, tz="UTC")
    cc.SNAP = ca.REFSNAP = ie.SNAP = snap
    cc.END = end
    sr.END = s20.END = rc.END = end
    rc.use_costs("REAL_USDT_BNB")
    lab = sr.Lab()
    days = lab.days
    res = dict(schema_version="paper_replay_v1", snapshot=str(snap.relative_to(ROOT)), end=str(end), data_last_hour={}, decisions={}, days={}, history={})
    for s in ca.REF:
        res["data_last_hour"][s] = str(lab.fr[s]["close"].dropna().index.max())

    dec = [json.loads(x) for x in (state / "decisions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    legs = json.loads((state / "legs/legs.json").read_text(encoding="utf-8"))
    W = {}
    for s in ca.REF:
        f = lab.fr[s]
        z = f["z24"].reindex(days)
        reg = pd.Series(cv.regime(f), index=f.index).reindex(days)
        side = pd.Series(np.where(z > 0.5, -1.0, np.where(z < -0.5, 1.0, 0.0)), index=days)  # leg A = the official CROWD_MA200 rule (threshold 0.5)
        W[(s, "A")] = side * np.where(side * reg > 0, 1.0, 0.5)
        W[(s, "F")] = weights(z, reg)
        rows = []
        for d in dec:
            if d["symbol"] != s:
                continue
            t = pd.Timestamp(d["time"])
            if t not in z.index or not np.isfinite(z.get(t, np.nan)):
                continue
            rows.append(dict(day=str(t.date()), z24_paper=d["z24"], z24_research=round(float(z[t]), 4), w_paper=d["CROWD_MA200"], w_research=float(W[(s, "A")][t]),
                             sma_paper=d["sma_regime"], sma_research=float(reg[t]), late=(d.get("decision_delay_min") or 0) > 60))
        D = pd.DataFrame(rows)
        res["decisions"][s] = dict(n=len(D), weight_equal=int((D.w_paper == D.w_research).sum()), sma_equal=int((D.sma_paper == D.sma_research).sum()),
                                   max_abs_z24_diff=round(float((D.z24_paper - D.z24_research).abs().max()), 4), mismatches=D[D.w_paper != D.w_research].to_dict("records"))
        print(s, {k: v for k, v in res["decisions"][s].items() if k != "mismatches"}, flush=True)

    # days: per coin and decision day
    rows = []
    for leg in ("A", "F"):
        led = pd.DataFrame(legs["ledger"][leg])
        led = led[led.status == "DONE"]
        for s in ca.REF:
            f = lab.fr[s]
            books = {name: by_decision_day(hourly_book(f, W[(s, leg)], lab.wins[s], p["maker"], p["fallback"])) for name, p in (("paper_costs", PAPER_COSTS), ("research_costs", dict(maker=ce.MAKER, fallback=ce.FALLBACK)))}
            for r in led[led.symbol == s].itertuples():
                t = pd.Timestamp(r.time)
                rows.append(dict(leg=leg, s=s, day=str(t.date()), paper=r.net_pct, late=bool(isinstance(getattr(r, "late_entry", None), str)),
                                 research_paper_costs=round(float(books["paper_costs"].get(t, np.nan)) * 100, 4), research_real_costs=round(float(books["research_costs"].get(t, np.nan)) * 100, 4)))
    R = pd.DataFrame(rows)
    R["diff_same_costs"] = (R.research_paper_costs - R.paper).round(4)
    for leg in ("A", "F"):
        x = R[(R.leg == leg) & ~R.late]
        res["days"][leg] = dict(coin_days=int(len(x)), max_abs_diff_pct=round(float(x.diff_same_costs.abs().max()), 4), share_within_0_01=round(float((x.diff_same_costs.abs() <= 0.01).mean()), 3),
                                paper_total_pct=round(float(R[R.leg == leg].paper.sum()), 3), research_same_costs_total_pct=round(float(R[R.leg == leg].research_paper_costs.sum()), 3),
                                research_real_costs_total_pct=round(float(R[R.leg == leg].research_real_costs.sum()), 3),
                                worst=x.reindex(x.diff_same_costs.abs().sort_values(ascending=False).index).head(5).to_dict("records"))
        print("days", leg, {k: v for k, v in res["days"][leg].items() if k != "worst"}, flush=True)
    R.to_csv(out / "paper_replay_days.csv", index=False)

    # history: is the paper period ordinary for the backtest?
    nets = {}
    for s in ca.REF:
        n, _, _ = ce.coin_book(lab.fr[s], W[(s, "F")], pd.Series(1 / 3, index=days), "maker", lab.wins[s])
        nets[s] = s20.win(n, sr.START, end)
    x = pd.concat(nets, axis=1).fillna(0).sum(axis=1)
    hist, live = x[x.index < pd.Timestamp("2026-10-14", tz="UTC")], x[x.index >= pd.Timestamp("2026-10-14", tz="UTC")]
    roll = (1 + hist).rolling(len(live)).apply(np.prod, raw=True).dropna() - 1
    zz = pd.DataFrame({s: lab.fr[s]["z24"].reindex(days) for s in ca.REF})
    zz = zz[(zz.index >= rc.SEL0)]
    all_long = (zz > 2).all(axis=1)
    big_day = live.idxmax()
    res["history"] = dict(live_days=int(len(live)), live_total_pct=round(float(((1 + live).prod() - 1) * 100), 2), live_sharpe=round(rc.sharpe(live), 2),
                          percentile_of_live_total_among_equal_windows=round(float((roll < (1 + live).prod() - 1).mean() * 100), 1),
                          hist_window_median_pct=round(float(roll.median() * 100), 2), hist_window_p10_pct=round(float(roll.quantile(.1) * 100), 2), hist_window_p90_pct=round(float(roll.quantile(.9) * 100), 2),
                          best_live_day=dict(day=str(big_day.date()), pct=round(float(live.max() * 100), 2), hist_share_of_days_at_least=round(float((hist >= live.max()).mean() * 100), 2)),
                          worst_live_day=dict(day=str(live.idxmin().date()), pct=round(float(live.min() * 100), 2), hist_share_of_days_at_most=round(float((hist <= live.min()).mean() * 100), 2)),
                          all_three_z24_above_2=dict(hist_days=int(all_long[all_long.index < pd.Timestamp("2026-10-14", tz="UTC")].sum()), live_days=int(all_long[all_long.index >= pd.Timestamp("2026-10-14", tz="UTC")].sum()),
                                                     hist_next_day_f1_mean_pct=round(float(x.reindex(all_long[all_long & (all_long.index < pd.Timestamp("2026-10-14", tz="UTC"))].index).mean() * 100), 3),
                                                     hist_next_day_f1_hit=round(float((x.reindex(all_long[all_long & (all_long.index < pd.Timestamp("2026-10-14", tz="UTC"))].index) > 0).mean()), 3)),
                          live_z24_max=round(float(zz[zz.index >= pd.Timestamp("2026-10-14", tz="UTC")].abs().max().max()), 2), hist_z24_abs_p99=round(float(zz[zz.index < pd.Timestamp("2026-10-14", tz="UTC")].abs().stack().quantile(.99)), 2))
    print("history", res["history"], flush=True)
    (out / "paper_replay.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
