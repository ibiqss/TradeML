"""Hypotheses drawn from recent months, tested on earlier history; plus a feature IC scan (discovery = last 6 months).

Plan: analysis/strategy_factory/ideas/lessons40_20261013/PLAN.md (commits 7786e41e, d814f15c). Exploration only.

Usage: python tools/lessons40.py OUT_DIR
"""
from __future__ import annotations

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
import cvd_oi_wf as cv  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

TEST = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2026-04-11", tz="UTC"))
DISC = (pd.Timestamp("2026-04-11", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
NORMAL = __import__("statistics").NormalDist()
FEATURES = ["crowd_z24", "top_z24", "cb_premium_z", "funding_z", "oi_72h_z", "premium_z", "basis_z", "pcvd72_z", "scvd72_z", "dvol_pct90", "tsmom", "ret_7d"]


def panel():
    frames, _ = cc.build()
    rows = []
    for s in cc.SYMBOLS:
        f = frames[s]
        a = cv.extras(f, s)
        c = f["close"]
        df = pd.DataFrame(index=f.index)
        df["crowd_z24"] = f["global_ls_z"].rolling(24, min_periods=12).mean()
        df["top_z24"] = f["toptrader_z"].rolling(24, min_periods=12).mean()
        for k in ("cb_premium_z", "funding_z", "oi_72h_z", "premium_z", "basis_z", "dvol_pct90", "tsmom", "ret_7d"):
            df[k] = f[k]
        df["pcvd72_z"], df["scvd72_z"] = a["pcvd72_z"], a["scvd72_z"]
        df["ret14"] = c / c.shift(336) - 1
        df["top_drop10"] = df["top_z24"] - df["top_z24"].shift(240)
        df["fwd3"], df["fwd7"] = c.shift(-72) / c - 1, c.shift(-168) / c - 1
        df["crowd_side"] = np.sign(pd.Series(cb.crowd_ma200(f), index=f.index))
        df["top_side"] = np.sign(pd.Series(cb.top_follow(f), index=f.index))
        df["symbol"] = s
        rows.append(df[df.index.hour == 0])
    return pd.concat(rows)


HYP = {
    "H1_smart_money_exits": (-1, lambda d: (d["top_drop10"] <= -2.0) & (d["top_z24"] < 0)),
    "H2_crowd_long_us_selling": (-1, lambda d: (d["crowd_z24"] >= 1) & (d["cb_premium_z"] <= -1)),
    "H3_post_rally_deleveraging": (-1, lambda d: (d["ret14"] >= .10) & (d["funding_z"] <= -.5) & (d["oi_72h_z"] <= -.5)),
    "H4_squeeze_setup": (1, lambda d: (d["crowd_z24"] <= -1) & (d["top_z24"] >= 1)),
    "H5_crowd_long_smart_not": (-1, lambda d: (d["crowd_z24"] >= 1) & (d["top_z24"] <= 0)),
}


def events(p, mask, side, horizon_days, window):
    sel = p[mask.fillna(False) & (p.index >= window[0]) & (p.index < window[1])]
    out = []
    for s, g in sel.groupby("symbol"):
        last = None
        for t, row in g.iterrows():
            if last is not None and t < last + pd.Timedelta(days=horizon_days):
                continue
            fwd = row[f"fwd{horizon_days}"]
            if not np.isfinite(fwd):
                continue
            out.append(dict(t=t, symbol=s, net=side * fwd - 0.002, crowd_agree=row["crowd_side"] == side, top_agree=row["top_side"] == side))
            last = t
    return pd.DataFrame(out)


def ev_stats(ev):
    if len(ev) < 3:
        return dict(n=len(ev))
    weeks = ev["t"].dt.tz_convert(None).dt.to_period("W")
    r = (ev["net"] - ev["net"].mean()).groupby(weeks.to_numpy()).sum().to_numpy()
    var = (r ** 2).sum() / len(ev) ** 2 * len(r) / (len(r) - 1) if len(r) > 2 else 0
    t = float(ev["net"].mean() / math.sqrt(var)) if var > 0 else None
    return dict(n=len(ev), net_bps=round(float(ev["net"].mean() * 1e4), 1), win=round(float((ev["net"] > 0).mean()), 2), t=None if t is None else round(t, 2),
                p=None if t is None else float(2 * (1 - NORMAL.cdf(abs(t)))), crowd_rule_agrees=round(float(ev["crowd_agree"].mean()), 2),
                top_rule_agrees=round(float(ev["top_agree"].mean()), 2))


def ic_stats(p, feat, fwd, window, sign=1.0):
    d = p[(p.index >= window[0]) & (p.index < window[1])][[feat, fwd]].dropna()
    pooled = float(d[feat].rank().corr(d[fwd].rank())) * sign
    weeks = d.index.tz_convert(None).to_period("W")
    wk = d.groupby(weeks).apply(lambda g: g[feat].rank().corr(g[fwd].rank()) if len(g) >= 6 else np.nan).dropna() * sign
    t = float(wk.mean() / wk.std(ddof=1) * math.sqrt(len(wk))) if len(wk) > 2 else None
    q = pd.qcut(d[feat], 5, labels=False, duplicates="drop")
    spread = float((d[fwd][q == q.max()].mean() - d[fwd][q == q.min()].mean()) * sign * 1e4)
    return dict(pooled_ic=round(pooled, 3), weekly_ic_mean=round(float(wk.mean()), 3), weekly_ic_t=None if t is None else round(t, 2),
                top_minus_bottom_quintile_bps=round(spread, 1), n=len(d))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    p = panel()
    res = dict(schema_version="lessons40_v1", plan_commits=["7786e41e", "d814f15c"], hypotheses={}, ic_scan={})
    pvals, staged_raw = {}, []
    for name, (side, cond) in HYP.items():
        mask = cond(p)
        for h in (3, 7):
            key = f"{name}_{h}d"
            ev_t = events(p, mask, side, h, TEST)
            staged_raw.append(staged_from_events(key, ev_t, h, side))
            res["hypotheses"][key] = dict(side="LONG" if side > 0 else "SHORT", test=ev_stats(ev_t),
                                          discovery_6m=ev_stats(events(p, mask, side, h, DISC)))
            if res["hypotheses"][key]["test"].get("p") is not None:
                pvals[key] = res["hypotheses"][key]["test"]["p"]
    q = adjusted_pvalues(pvals, method="BH") if pvals else {}
    for key, v in res["hypotheses"].items():
        tt = v["test"]
        v["q_bh"] = round(float(q[key]), 3) if key in q else None
        v["verified_in_history"] = bool(tt.get("n", 0) >= 20 and (tt.get("net_bps") or 0) > 0 and (tt.get("t") or 0) >= 2 and v["q_bh"] is not None and v["q_bh"] <= .10)
    for h in ("fwd3", "fwd7"):
        disc = {f: ic_stats(p, f, h, DISC) for f in FEATURES}
        top3 = sorted(disc, key=lambda f: -abs(disc[f]["pooled_ic"]))[:3]
        res["ic_scan"][h] = dict(discovery=disc, top3=top3,
                                 test={f: dict(ic_stats(p, f, h, TEST, sign=np.sign(disc[f]["pooled_ic"])), discovery_sign=int(np.sign(disc[f]["pooled_ic"])))
                                       for f in top3})
        for f in top3:
            tt = res["ic_scan"][h]["test"][f]
            tt["generalises"] = bool((tt["weekly_ic_t"] or 0) >= 2 and tt["pooled_ic"] > 0)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lessons.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    from research.validation.staged_gates import staged_hook
    staged_hook(out, "lessons40", staged_raw, campaign="lessons40", family="recent_month_hypotheses", window=TEST, cost_bps=20.0)
    for k, v in res["hypotheses"].items():
        print(f"{k:34s} {v['side']:5s} | geçmiş: n {v['test'].get('n')} net {v['test'].get('net_bps')} bps t {v['test'].get('t')} q {v['q_bh']} "
              f"| son 6 ay: n {v['discovery_6m'].get('n')} net {v['discovery_6m'].get('net_bps')} | kalabalık kuralı aynı yön {v['test'].get('crowd_rule_agrees')} top {v['test'].get('top_rule_agrees')} | {'DOĞRULANDI' if v['verified_in_history'] else '-'}")
    for h, v in res["ic_scan"].items():
        print(h, "son 6 ay IC:", {f: v["discovery"][f]["pooled_ic"] for f in FEATURES})
        for f in v["top3"]:
            print("   ", f, "keşif işareti", v["test"][f]["discovery_sign"], "| geçmiş:", {k: v["test"][f][k] for k in ("pooled_ic", "weekly_ic_t", "top_minus_bottom_quintile_bps", "generalises")})


def staged_from_events(key, ev, horizon_days, side):
    """Raw history-window event nets; events whose holding windows overlap (any coin) form one cluster."""
    from research.validation.staged_gates import robust_event_candidate
    if len(ev) == 0:
        return dict(id=key, mean_net_bps=None, n_obs=0, params=dict(side=side))
    return robust_event_candidate(key, ev["net"].to_numpy() * 1e4, ev["t"].to_numpy(), (ev["t"] + pd.Timedelta(days=horizon_days)).to_numpy(),
                                  params=dict(side="LONG" if side > 0 else "SHORT"))


def staged_candidates(hypotheses):
    """Fallback from saved summaries: SE derived from the rounded week-clustered t (APPROXIMATE)."""
    out = []
    for k, v in hypotheses.items():
        tt = v["test"]
        m, t = tt.get("net_bps"), tt.get("t")
        out.append(dict(id=k, params=dict(side=v["side"]), mean_net_bps=m, se_bps=abs(m / t) if m is not None and t else None, n_obs=tt.get("n", 0), se_method="derived_week_cluster_t"))
    return out


if __name__ == "__main__":
    main()
