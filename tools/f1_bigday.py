"""F1 size multipliers that pick big-move days in advance (plan analysis/reports/f1_context_audit_20261120/PLAN_f1_bigday.md).
VOL (24 h mean volume_z), IMPULSE (|24 h log move| / sigma60), FUND (funding paid by the crowd), MACRO (FOMC / CPI release in the held day).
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
import f1_fees as ff  # noqa: E402
import research_core as rc  # noqa: E402

OUT = ROOT / "analysis/reports/f1_context_audit_20261120"
PLAN = "analysis/reports/f1_context_audit_20261120/PLAN_f1_bigday.md"
EVENTS = ROOT / "data/snapshots/macro_events_20261013/events.csv"
COINS = ("BTC", "ETH", "SOL")
CANDS = ("VOL", "IMPULSE", "FUND", "MACRO")


def macro_mult(days, path=EVENTS):
    """1.5 when a FOMC / CPI release falls inside [decision, decision + 24 h), else 1 (the calendar is public in advance)."""
    e = pd.to_datetime(pd.read_csv(path)["release_utc"], utc=True)
    hit = pd.Series(False, index=days)
    for t in e:
        d = t.floor("D")
        if d in hit.index:
            hit[d] = True
    return hit.map({True: 1.5, False: 1.0})


def impulse(close_hourly, days):
    """|log move over the last 24 h| at the decision / std of the last 60 daily log returns (both known at the decision)."""
    lc = np.log(close_hourly)
    r24 = (lc - lc.shift(24)).reindex(days).abs()
    daily = lc[lc.index.hour == 0]
    s60 = daily.diff().rolling(60, min_periods=30).std().reindex(days)
    return r24 / s60


def signals(L, side):
    days = L.days
    out = {}
    for s in COINS:
        f = L.fr[s]
        out.setdefault("VOL", {})[s] = f["volume_z"].rolling(24, min_periods=12).mean().reindex(days)
        out.setdefault("IMPULSE", {})[s] = impulse(f["close"], days)
        out.setdefault("FUND", {})[s] = -side[s].replace(0, np.nan) * f["funding_z"].reindex(days)
    return out


def run(out=OUT, ledger=True, n_shift=300, seed=11):
    import f1_fund_oi as fo
    import hl_alt_crowd as hc
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain

    rc.use_costs()
    L = rc.lab()
    days = L.days
    W = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) for s in COINS}
    side = {s: np.sign(W[s]) for s in COINS}
    sig = signals(L, side)
    mults = {k: {s: ff.mult(ff.pct(sig[k][s])) for s in COINS} for k in ("VOL", "IMPULSE", "FUND")}
    mm = macro_mult(days)
    mults["MACRO"] = {s: mm for s in COINS}
    fee = ff.fee_mult(days)
    base, per = fo.book(W)
    m = (base.index >= rc.SEL0) & (base.index < rc.END)
    md = pd.Series((days >= rc.SEL0) & (days < rc.END), index=days)
    masks = dict(half1=m & (base.index < rc.HALF), half2=m & (base.index >= rc.HALF) & (base.index < rc.SEL1), test=m & (base.index >= rc.SEL1))
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).fillna(1.0)

    def raw(x):
        eq = (1 + x).cumprod()
        return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax() - 1).min() * 100), sharpe=rc.sharpe(x))

    def booked(M, extra=None):
        V = {s: W[s] * M[s] * (extra if extra is not None else 1.0) for s in COINS}
        v, _ = fo.book(V)
        return V, v

    # stage 1: big-day share and F1 return by multiplier tier (F1 active coin-days)
    rows = []
    for s in COINS:
        c = L.fr[s]["close"].reindex(days)
        mv = np.log(c.shift(-1) / c).abs()
        r = per[s].reindex(days) * 3
        df = pd.DataFrame(dict(coin=s, mv=mv, r=r, FEE=fee, **{k: mults[k][s] for k in CANDS}), index=days)[md & (W[s] != 0)]
        rows.append(df.dropna(subset=["mv", "r"]))
    d = pd.concat(rows)
    d["big"] = d.mv >= d.mv.quantile(0.8)
    st1 = {}
    for k in (*CANDS, "FEE"):
        st1[k] = {str(t): dict(n=int((d[k] == t).sum()), big_share=float(d.big[d[k] == t].mean()), f1_bps=float(d.r[d[k] == t].mean() * 1e4))
                  for t in (0.5, 1.0, 1.5) if (d[k] == t).any()}
    res = dict(plan=PLAN, F1=raw(base[m]), stage1=st1, big_share_all=float(d.big.mean()))

    rng = np.random.default_rng(seed)
    ks = rng.integers(60, len(days) - 60, n_shift)
    series = {}
    for k in CANDS:
        V, v = booked(mults[k])
        series[k] = v
        g0 = rc.sharpe(v[m]) - rc.sharpe(base[m])
        gs = []
        for sh in ks:
            Ms = {s: ff.shift_mult(mults[k][s], int(sh)) for s in COINS}
            gs.append(rc.sharpe(booked(Ms)[1][m]) - rc.sharpe(base[m]))
        keep = m & ~base.index.isin((v - base)[m].sort_values().index[-5:])
        gross = sum(V[s].abs() for s in COINS)[md] * dvt.reindex(days).fillna(1.0)[md] / 3
        _, hv = booked(mults[k], extra=fee)
        res[k] = dict(raw(v[m]), paired=overlay_paired_gain(base[m], v[m]), gains={n: rc.sharpe(v[mk]) - rc.sharpe(base[mk]) for n, mk in masks.items()},
                      p_shift=float(np.mean(np.array(gs) >= g0)), gain_without_best5=float(rc.sharpe(v[keep]) - rc.sharpe(base[keep])),
                      corr_with_fee=float(pd.concat([mults[k][s][md] for s in COINS]).corr(pd.concat([fee[md]] * 3))),
                      G_x=raw((v * dvt)[m]), H_x=raw((hv * dvt)[m]), gross_G_x=dict(mean=float(gross.mean()), share_gt1=float((gross > 1).mean())))
    res["G"] = raw((base * dvt)[m])
    _, hbase = booked({s: fee for s in COINS})
    res["H"] = raw((hbase * dvt)[m])
    q = dict(zip(CANDS, hc.bh([res[k]["paired"]["sharpe"]["p_gain_le_0"] for k in CANDS])))
    commit, dirty = _git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for k in CANDS:
        r = res[k]
        r["q"] = q[k]
        r["status"] = "PAPER-IZLEME" if (r["paired"]["sharpe"]["p_gain_le_0"] <= 0.10 and min(r["gains"].values()) >= 0 and r["p_shift"] <= 0.10
                                         and q[k] <= 0.20) else "RED"
        if ledger:
            append_ledger(LEDGER, dict(at=at, name=f"F1_BIGDAY_{k}", family="f1_bigday_v1", source="market_context", plan=PLAN,
                                       code_sha=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16] + k, commit=commit, tool_dirty=dirty, hold=1,
                                       posthoc=False, trades=None, sharpe=round(r["sharpe"], 2), p=r["paired"]["sharpe"]["p_gain_le_0"], q=round(q[k], 4),
                                       dsr=None, status=r["status"], flags=["OVERLAY_OF_F1", "DATA_SEEN"]))
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "raw/f1_bigday.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(dict(F1=base, **series))[m].to_csv(out / "raw/f1_bigday_daily.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    r = run(ledger="--no-ledger" not in sys.argv)
    print("F1", {k: round(v, 2) for k, v in r["F1"].items()}, "G", {k: round(v, 2) for k, v in r["G"].items()}, "H", {k: round(v, 2) for k, v in r["H"].items()})
    print("big share all", round(r["big_share_all"], 3))
    for k, v in r["stage1"].items():
        print(" ", k, {t: (x["n"], round(x["big_share"], 3), round(x["f1_bps"], 1)) for t, x in v.items()})
    for k in CANDS:
        x = r[k]
        print(k, x["status"], "Sharpe %.2f tot %.0f DD %.1f | gain %.3f P %.3f q %.3f pshift %.3f gains %s wo5 %.3f corrfee %.2f | Gx %s | Hx %s | gross %s" % (
            x["sharpe"], x["total_pct"], x["dd_pct"], x["paired"]["sharpe"]["gain"], x["paired"]["sharpe"]["p_gain_le_0"], x["q"], x["p_shift"],
            {k2: round(v2, 3) for k2, v2 in x["gains"].items()}, x["gain_without_best5"], x["corr_with_fee"],
            {k2: round(v2, 2) for k2, v2 in x["G_x"].items()}, {k2: round(v2, 2) for k2, v2 in x["H_x"].items()},
            {k2: round(v2, 3) for k2, v2 in x["gross_G_x"].items()}))
