"""Crowd behaviour on CROWD-F1, three questions at episode level (plan analysis/reports/critique_20261109/PLAN_crowd_behavior.md).
Usage: python tools/crowd_behavior.py OUT_DIR stage1|final    (stage1 computes the selection period only; final opens the last 11 months)
"""
from __future__ import annotations

import json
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
import crowd_variants as cv  # noqa: E402
import research_core as rc  # noqa: E402
from crowd_critique_v2 import entry_stats  # noqa: E402
from crowd_signal_variants import weights  # noqa: E402
from gate_reeval import paired_gain  # noqa: E402

TH = 0.75
TRAIN, MIN_TRAIN = 365, 120
PAST = (1, 4, 24, 72, 168)


def episodes(z):
    """Episode number per day (-1 outside): consecutive days with |z| >= TH and the same sign."""
    v, out, n, prev = z.to_numpy(), np.full(len(z), -1), -1, 0.0
    for i, x in enumerate(v):
        s = np.sign(x) if np.isfinite(x) and abs(x) >= TH else 0.0
        if s != 0.0:
            n += s != prev
            out[i] = n
        prev = s
    return pd.Series(out, index=z.index)


def wait_mask(z):
    """True from the first day of an episode on which |z| fell against the previous day, to the end of the episode."""
    ep, a, out = episodes(z).to_numpy(), z.abs().to_numpy(), np.zeros(len(z), bool)
    seen = None
    for i in range(len(z)):
        if ep[i] < 0:
            continue
        if i == 0 or ep[i - 1] != ep[i]:
            seen = False
        elif a[i] < a[i - 1]:
            seen = True
        out[i] = seen
    return pd.Series(out, index=z.index)


def at_entry(label, ep):
    """Each episode day carries the label of its first day; 'none' outside episodes."""
    out, cur, lab = [], None, label.to_numpy()
    e = ep.to_numpy()
    for i in range(len(e)):
        if e[i] < 0:
            out.append("none")
            continue
        if i == 0 or e[i - 1] != e[i]:
            cur = lab[i]
        out.append(cur)
    return pd.Series(out, index=label.index)


def own_label(dz, X, z):
    """'own' when the part of dz not explained by past returns (fitted on the previous TRAIN days only) has z's sign, 'price' otherwise; 'missing' during the warm-up."""
    D, A = dz.to_numpy(), np.column_stack([np.ones(len(X)), X.to_numpy()])
    ok = np.isfinite(D) & np.isfinite(A).all(axis=1)
    sign, out = np.sign(z.to_numpy()), []
    for i in range(len(D)):
        tr = np.flatnonzero(ok[max(0, i - TRAIN):i]) + max(0, i - TRAIN)
        if not ok[i] or len(tr) < MIN_TRAIN or not np.isfinite(sign[i]):
            out.append("missing")
            continue
        beta, *_ = np.linalg.lstsq(A[tr], D[tr], rcond=None)
        out.append("own" if sign[i] * (D[i] - A[i] @ beta) > 0 else "price")
    return pd.Series(out, index=z.index)


def price_label(ret, z):
    """'with' when the last 24 h return has the crowd's sign, 'against' otherwise; 'missing' without a return."""
    return pd.Series(np.where(ret.isna() | z.isna(), "missing", np.where(np.sign(ret) == np.sign(z), "with", "against")), index=z.index)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out, stage = Path(sys.argv[1]), sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    days = lab.days
    end = rc.SEL1 if stage == "stage1" else rc.END
    mask = (days >= rc.SEL0) & (days < end)
    Z, REG, EP, WAIT, Q2, Q3, FWD = {}, {}, {}, {}, {}, {}, {}
    for s in ca.REF:
        f = lab.fr[s]
        Z[s] = f["z24"].reindex(days)
        REG[s] = pd.Series(cv.regime(f), index=f.index).reindex(days)
        EP[s], WAIT[s] = episodes(Z[s]), wait_mask(Z[s])
        lc = np.log(f["close"])
        X = pd.concat({h: (lc - lc.shift(h)).reindex(days) for h in PAST}, axis=1)
        dz = Z[s] - f["z24"].shift(24).reindex(days)
        Q2[s] = at_entry(own_label(dz, X, Z[s]), EP[s])
        Q3[s] = at_entry(price_label(X[24], Z[s]), EP[s])
        FWD[s] = (f["close"].shift(-24) / f["close"] - 1).reindex(days)
    wbase = {s: weights(Z[s], REG[s]) for s in ca.REF}

    def book(W):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], W[s], pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        return x[(x.index >= rc.SEL0) & (x.index < end)]

    MASKS = dict(half1=lambda x: x.index < rc.HALF, half2=lambda x: (x.index >= rc.HALF) & (x.index < rc.SEL1))
    if stage != "stage1":
        MASKS["test"] = lambda x: x.index >= rc.SEL1

    def stats(x):
        eq = (1 + x).cumprod()
        return dict(sharpe=round(rc.sharpe(x), 2), **{k: round(rc.sharpe(x[m(x)]), 2) for k, m in MASKS.items()}, annual_pct=round(float(eq.iloc[-1] ** (365 / len(x)) - 1) * 100, 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min()) * 100, 1))

    rows = []
    for s in ca.REF:
        m = (Z[s].abs() >= TH) & FWD[s].notna() & (days >= rc.SEL0) & (days < rc.END)
        rows.append(pd.DataFrame(dict(ret=-np.sign(Z[s][m]) * FWD[s][m] * 1e4, late=WAIT[s][m], q2=Q2[s][m], q3=Q3[s][m], ep=EP[s][m], s=s), index=Z[s][m].index))
    F = pd.concat(rows).sort_index()
    sel_rows = F.index < rc.SEL1
    pers = dict(selection=sel_rows, half1=F.index < rc.HALF, half2=(F.index >= rc.HALF) & sel_rows)
    if stage != "stage1":
        pers.update(test=~sel_rows, all=np.ones(len(F), bool))

    def table(col, groups):
        def cell(m):
            x = F.ret[m]
            return dict(n=int(len(x)), mean_bps=round(float(x.mean()), 1), t=round(rc.tstat_clustered(x, x.index), 2))
        return {p: {str(g): cell(pm & (F[col] == g).to_numpy()) for g in groups} for p, pm in pers.items()}

    res = dict(schema_version="crowd_behavior_v1", stage=stage, facts=dict(q1=table("late", (False, True)), q2=table("q2", ("own", "price")), q3=table("q3", ("with", "against"))), variants={})
    sel_q2, sel_q3 = res["facts"]["q2"]["selection"], res["facts"]["q3"]["selection"]
    keep2, keep3 = max(("own", "price"), key=lambda g: sel_q2[g]["mean_bps"]), max(("with", "against"), key=lambda g: sel_q3[g]["mean_bps"])
    res["chosen_on_selection"] = dict(q2=keep2, q3=keep3)
    gs = F[sel_rows].groupby(["s", "ep"]).size()
    res["episodes_selection"] = dict(n=int(len(gs)), one_day_share=round(float((gs == 1).mean()), 3))
    base = book(wbase)
    res["base"] = stats(base)
    res["base_trades"] = sum(entry_stats(wbase[s].where(mask, 0.0), base)[0] for s in ca.REF)
    V = dict(Q1_WAIT={s: wbase[s].where(WAIT[s], 0.0) for s in ca.REF}, Q2={s: wbase[s].where(Q2[s].isin((keep2, "missing")), 0.0) for s in ca.REF}, Q3={s: wbase[s].where(Q3[s].isin((keep3, "missing")), 0.0) for s in ca.REF})
    pv = {}
    for n, W in V.items():
        x = book(W).reindex(base.index).fillna(0.0)
        g = paired_gain(base.to_numpy(), x.to_numpy())
        pv[n] = g["p_gain_le_0"]
        res["variants"][n] = dict(**stats(x), trades=sum(entry_stats(W[s].where(mask, 0.0), x)[0] for s in ca.REF), trade_days_share=round(float(np.mean([(W[s] != 0)[mask].mean() for s in ca.REF])), 3),
                                  vs_f1=dict(**g, **{k: round(rc.sharpe(x[m(x)]) - rc.sharpe(base[m(base)]), 3) for k, m in MASKS.items()}))
    order, cut = sorted(pv, key=pv.get), 0
    for i, n in enumerate(order, 1):
        cut = i if pv[n] <= 0.20 * i / len(order) else cut
    if stage != "stage1":
        for i, n in enumerate(order, 1):
            v = res["variants"][n]["vs_f1"]
            res["variants"][n]["paper_watch"] = bool(i <= cut and pv[n] <= 0.10 and min(v["half1"], v["half2"], v["test"]) >= 0)
    print(json.dumps(res, indent=1))
    (out / f"crowd_behavior_{stage}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
