"""Wikipedia attention surge as an F1 layer (plan analysis/reports/f1_context_audit_20261120/PLAN_f1_attention.md).

att = log(mean of the last 7 known days / mean of the last 90 known days) of the coin's article; a surge is att in the top 10 % of its own past.
P: skip F1 short (crowd long) on surge days; S1: skip both sides.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_size_side as fs  # noqa: E402
import research_core as rc  # noqa: E402

OUT = ROOT / "analysis/reports/f1_context_audit_20261120"
PLAN = "analysis/reports/f1_context_audit_20261120/PLAN_f1_attention.md"
WIKI = ROOT / "data/snapshots/macro_attention_20261016"
ARTICLE = {"BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana"}
COINS = ("BTC", "ETH", "SOL")
TOP = 0.10


def attention(days, article, wiki=WIKI, max_age=pd.Timedelta(days=4)):
    """att known at each decision time: computed per data day, indexed by known_at, carried at most max_age."""
    d = pd.read_parquet(wiki / f"wiki_{article}.parquet").sort_values("date")
    v = d["value"].astype(float).replace(0.0, np.nan)
    a = np.log(v.rolling(7, min_periods=7).mean() / v.rolling(90, min_periods=60).mean())
    s = pd.Series(a.to_numpy(), index=pd.to_datetime(d["known_at"], utc=True)).dropna()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(days, method="ffill", tolerance=max_age)


def top_share(x, q, mn=180):
    """x in the top q of its own past values (row excluded)."""
    return fs.expanding_pct_low(-x, q=q, mn=mn)


def run(out=OUT, ledger=True):
    import f1_fund_oi as fo
    import hl_alt_crowd as hc
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain

    rc.use_costs()
    L = rc.lab()
    days = L.days
    W = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) for s in COINS}
    side = {s: np.sign(W[s]) for s in COINS}
    att = {s: attention(days, ARTICLE[s]) for s in COINS}
    surge = {s: top_share(att[s], TOP) for s in COINS}
    close = {s: L.fr[s]["close"].reindex(days) for s in COINS}
    absr7 = {s: np.log(close[s] / close[s].shift(7)).abs() for s in COINS}
    base, per = fo.book(W)
    m = (base.index >= rc.SEL0) & (base.index < rc.END)
    md = pd.Series((days >= rc.SEL0) & (days < rc.END), index=days)
    masks = dict(half1=m & (base.index < rc.HALF), half2=m & (base.index >= rc.HALF) & (base.index < rc.SEL1), test=m & (base.index >= rc.SEL1))

    def raw(x):
        eq = (1 + x).cumprod()
        return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax() - 1).min() * 100), sharpe=rc.sharpe(x))

    skipP = {s: surge[s] & (side[s] < 0) for s in COINS}
    skipS1 = {s: surge[s] & (side[s] != 0) for s in COINS}
    twin = {}
    for s in COINS:
        sh_days = (side[s] < 0) & md & att[s].notna()
        share = float(skipP[s][sh_days].mean()) if sh_days.any() else 0.0
        twin[s] = (side[s] < 0) & top_share(absr7[s].where(side[s] < 0), max(share, 1e-6))
    res = dict(plan=PLAN, F1=raw(base[m]), F1_periods={k: rc.sharpe(base[v]) for k, v in masks.items()})
    st = {}
    for s in COINS:
        r = per[s].reindex(days).fillna(0.0)
        d = {}
        for lab, sd in (("f1_short", side[s] < 0), ("f1_long", side[s] > 0)):
            a = sd & md & att[s].notna()
            d[lab] = dict(days=int(a.sum()), surge_share=float(surge[s][a].mean()) if a.any() else None,
                          surge_bps=float(r[a & surge[s]].mean() * 1e4) if (a & surge[s]).any() else None,
                          other_bps=float(r[a & ~surge[s]].mean() * 1e4) if (a & ~surge[s]).any() else None)
        d["twin_overlap"] = float((twin[s] & skipP[s])[md].sum() / max(1, skipP[s][md].sum()))
        d["corr_att_absr7"] = float(att[s][md].corr(absr7[s][md], method="spearman"))
        st[s] = d
    res["states"] = st

    def evaluate(skip):
        V = {s: fs.apply_mult(W[s], skip[s], 0.0) for s in COINS}
        v, _ = fo.book(V)
        g = overlay_paired_gain(base[m], v[m])
        gb = np.mean([W[s][md].abs().mean() for s in COINS])
        gv = np.mean([V[s][md].abs().mean() for s in COINS])
        return v, dict(raw(v[m]), paired=g, gains={k: rc.sharpe(v[mk]) - rc.sharpe(base[mk]) for k, mk in masks.items()}, gross_ratio=float(gv / gb))

    series = {}
    for n, sk in (("P", skipP), ("S1", skipS1), ("TWIN", twin)):
        series[n], res[n] = evaluate(sk)
    q = dict(zip(("P", "S1"), hc.bh([res["P"]["paired"]["sharpe"]["p_gain_le_0"], res["S1"]["paired"]["sharpe"]["p_gain_le_0"]])))
    # pre-registered descriptives: information lag +1 / -1, leave one coin out (rule P)
    res["lag"] = {}
    for lag in (1, -1):
        sk = {s: top_share(att[s].shift(lag), TOP) & (side[s] < 0) for s in COINS}
        _, e = evaluate(sk)
        res["lag"][str(lag)] = dict(gain=e["paired"]["sharpe"]["gain"], p=e["paired"]["sharpe"]["p_gain_le_0"])
    res["leave_one_out"] = {}
    for drop in COINS:
        sk = {s: (skipP[s] if s != drop else pd.Series(False, index=days)) for s in COINS}
        _, e = evaluate(sk)
        res["leave_one_out"][drop] = dict(gain=e["paired"]["sharpe"]["gain"], p=e["paired"]["sharpe"]["p_gain_le_0"])
    commit, dirty = _git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for n in ("P", "S1"):
        r = res[n]
        r["q"] = q[n]
        r["status"] = "PAPER-IZLEME" if (r["paired"]["sharpe"]["p_gain_le_0"] <= 0.10 and min(r["gains"].values()) >= 0
                                         and r["paired"]["sharpe"]["gain"] > res["TWIN"]["paired"]["sharpe"]["gain"] and q[n] <= 0.20) else "RED"
        if ledger:
            append_ledger(LEDGER, dict(at=at, name=f"F1_ATTN_{n}", family="f1_attention_v1", source="attention", plan=PLAN,
                                       code_sha=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16] + n, commit=commit, tool_dirty=dirty, hold=1,
                                       posthoc=False, trades=None, sharpe=round(r["sharpe"], 2), p=r["paired"]["sharpe"]["p_gain_le_0"], q=round(q[n], 4), dsr=None,
                                       status=r["status"], flags=["OVERLAY_OF_F1", "DATA_SEEN_STANDALONE"]))
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).fillna(1.0)
    res["G"] = {"G": raw((base * dvt)[m]), **{f"G_{k}": raw((series[k] * dvt)[m]) for k in series}}
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/f1_attention.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(dict(F1=base, **series))[m].to_csv(out / "raw/f1_attention_daily.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    r = run(ledger="--no-ledger" not in sys.argv)
    print("F1", {k: round(v, 2) for k, v in r["F1"].items()}, {k: round(v, 2) for k, v in r["F1_periods"].items()})
    for s, d in r["states"].items():
        print(" ", s, json.dumps(d, default=lambda o: round(o, 2)))
    for n in ("P", "S1", "TWIN"):
        x = r[n]
        print(n, x.get("status", "-"), "total %.1f%% DD %.1f Sharpe %.2f gain %.3f P %.3f gains %s q %s gross %.3f" % (
            x["total_pct"], x["dd_pct"], x["sharpe"], x["paired"]["sharpe"]["gain"], x["paired"]["sharpe"]["p_gain_le_0"],
            {k: round(v, 3) for k, v in x["gains"].items()}, round(x.get("q", float("nan")), 3), x["gross_ratio"]))
    print("lag", json.dumps(r["lag"], default=lambda o: round(o, 3)), "loo", json.dumps(r["leave_one_out"], default=lambda o: round(o, 3)))
    print("G", json.dumps(r["G"], default=lambda o: round(o, 2)))
