"""F1 skips (or halves) coin-days when big-account average position size sides with the crowd (plan
analysis/reports/f1_context_audit_20261120/PLAN_f1_size_side.md). size_z as in tools/crowd_counterparty.load, without the liquidation inputs.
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
import research_core as rc  # noqa: E402

OUT = ROOT / "analysis/reports/f1_context_audit_20261120"
PLAN = "analysis/reports/f1_context_audit_20261120/PLAN_f1_size_side.md"
COINS = ("BTC", "ETH", "SOL")
TWIN_Q, TWIN_MIN = 0.08, 180


def size_z(L, s, ca, cc):
    m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    m = m.sort_index()
    k = lambda col: cc.known(m[col].astype(float).replace(0.0, np.nan).dropna(), L.grid)  # noqa: E731
    tc, tm = k("count_toptrader_long_short_ratio"), k("sum_toptrader_long_short_ratio")
    return cc.z(np.log(tm) - np.log(tc)).rolling(24, min_periods=12).mean().reindex(L.days)


def expanding_pct_low(x, q=TWIN_Q, mn=TWIN_MIN):
    """True where x is in the lowest q of its own past values (row excluded, at least mn past values)."""
    out = pd.Series(False, index=x.index)
    vals = []
    for i, (t, v) in enumerate(x.items()):
        if np.isfinite(v):
            if len(vals) >= mn:
                out.iloc[i] = v <= np.quantile(vals, q)
            vals.append(v)
    return out


def apply_mult(w, mask, mult):
    return w.where(~mask, w * mult)


def run(out=OUT, ledger=True):
    import combo_context_study as cc
    import crowd_context_all as ca
    import f1_fund_oi as fo
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain

    rc.use_costs()
    L = rc.lab()
    days = L.days
    W = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) for s in COINS}
    side = {s: np.sign(W[s]) for s in COINS}
    al = {s: side[s] * size_z(L, s, ca, cc) for s in COINS}
    close = {s: L.fr[s]["close"].reindex(days) for s in COINS}
    r72 = {s: side[s] * np.log(close[s] / close[s].shift(3)) for s in COINS}
    against = {s: (side[s] != 0) & (al[s] < 0) for s in COINS}
    twin = {s: (side[s] != 0) & expanding_pct_low(r72[s].where(side[s] != 0)) for s in COINS}
    base, per = fo.book(W)
    m = (base.index >= rc.SEL0) & (base.index < rc.END)
    masks = dict(half1=m & (base.index < rc.HALF), half2=m & (base.index >= rc.HALF) & (base.index < rc.SEL1), test=m & (base.index >= rc.SEL1))
    md = (days >= rc.SEL0) & (days < rc.END)

    def raw(x):
        eq = (1 + x).cumprod()
        return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax() - 1).min() * 100), sharpe=rc.sharpe(x))

    res = dict(plan=PLAN, F1=raw(base[m]), F1_periods={k: rc.sharpe(base[v]) for k, v in masks.items()})
    desc = {}
    for s in COINS:
        act = (side[s] != 0) & al[s].notna() & pd.Series(md, index=days)
        r = per[s].reindex(days).fillna(0.0)
        d = {}
        for lab, sel in (("against", act & against[s]), ("with_f1", act & ~against[s])):
            d[lab] = dict(days=int(sel.sum()), mean_bps=float(r[sel].mean() * 1e4) if sel.any() else None,
                          f1_long_bps=float(r[sel & (side[s] > 0)].mean() * 1e4) if (sel & (side[s] > 0)).any() else None,
                          f1_short_bps=float(r[sel & (side[s] < 0)].mean() * 1e4) if (sel & (side[s] < 0)).any() else None)
        d["against_share"] = float(against[s][act].mean()) if act.any() else None
        d["twin_share"] = float(twin[s][(side[s] != 0) & pd.Series(md, index=days)].mean())
        d["spearman_al_r72"] = float(al[s][act].corr(r72[s][act], method="spearman"))
        d["overlap_against_twin"] = float((against[s] & twin[s])[act].sum() / max(1, against[s][act].sum()))
        desc[s] = d
    res["states"] = desc
    variants = dict(P={s: apply_mult(W[s], against[s], 0.0) for s in COINS}, S1={s: apply_mult(W[s], against[s], 0.5) for s in COINS},
                    TWIN={s: apply_mult(W[s], twin[s], 0.0) for s in COINS})
    gross_base = np.mean([W[s][md].abs().mean() for s in COINS])
    series = {}
    for n, V in variants.items():
        v, _ = fo.book(V)
        series[n] = v
        g = overlay_paired_gain(base[m], v[m])
        gross_v = np.mean([V[s][md].abs().mean() for s in COINS])
        res[n] = dict(raw(v[m]), paired=g, gains={k: rc.sharpe(v[mk]) - rc.sharpe(base[mk]) for k, mk in masks.items()},
                      gross_ratio=float(gross_v / gross_base), equal_gross=raw(v[m] * gross_base / gross_v))
    import hl_alt_crowd as hc
    q = dict(zip(("P", "S1"), hc.bh([res["P"]["paired"]["sharpe"]["p_gain_le_0"], res["S1"]["paired"]["sharpe"]["p_gain_le_0"]])))
    commit, dirty = _git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for n in ("P", "S1"):
        r = res[n]
        r["q"] = q[n]
        r["status"] = "PAPER-IZLEME" if (r["paired"]["sharpe"]["p_gain_le_0"] <= 0.10 and min(r["gains"].values()) >= 0
                                         and r["paired"]["sharpe"]["gain"] > res["TWIN"]["paired"]["sharpe"]["gain"] and q[n] <= 0.20) else "RED"
        if ledger:
            append_ledger(LEDGER, dict(at=at, name=f"F1_SIZE_SIDE_{n}", family="f1_size_side_v1", source="crowd_positioning", plan=PLAN,
                                       code_sha=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16] + n, commit=commit, tool_dirty=dirty, hold=1,
                                       posthoc=True, trades=None, sharpe=round(r["sharpe"], 2), p=r["paired"]["sharpe"]["p_gain_le_0"], q=round(q[n], 4), dsr=None,
                                       status=r["status"], flags=["OVERLAY_OF_F1", "POSTHOC_OF_COUNTERPARTY_S1"]))
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).fillna(1.0)
    res["G"] = {"G": raw((base * dvt)[m]), **{f"G_{k}": raw((series[k] * dvt)[m]) for k in series}}
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/f1_size_side.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(dict(F1=base, **series))[m].to_csv(out / "raw/f1_size_side_daily.csv")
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
        print(n, x.get("status", "-"), "total %.1f%% DD %.1f Sharpe %.2f gain %.3f P %.3f gains %s q %s gross %.3f eq-gross %.2f" % (
            x["total_pct"], x["dd_pct"], x["sharpe"], x["paired"]["sharpe"]["gain"], x["paired"]["sharpe"]["p_gain_le_0"],
            {k: round(v, 3) for k, v in x["gains"].items()}, round(x.get("q", float("nan")), 3), x["gross_ratio"], x["equal_gross"]["sharpe"]))
    print("G", json.dumps(r["G"], default=lambda o: round(o, 2)))
