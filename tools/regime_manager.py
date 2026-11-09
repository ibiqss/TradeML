"""Regime manager: fixed risk budgets vs regime budgets for F1, BREAK_AGAINST, CROWD_COIL (plan analysis/reports/regime_manager_20261109/PLAN_regime_manager.md).
Usage: python tools/regime_manager.py OUT_DIR [--placebo 300]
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
import big_move_crowd as m  # noqa: E402
import big_move_study as b  # noqa: E402

LEGS = ("F1", "BREAK_AGAINST", "CROWD_COIL")
CELLS = tuple(f"{t}/{v}" for t in ("UP", "DOWN", "RANGE") for v in ("HIVOL", "LOVOL"))
MIN_CELL, MIN_TRAIN = 30, 365
REBAL = 0.0005
START = pd.Timestamp("2023-03-01", tz="UTC")
KINDS = ("FIXED", "REGIME", "F1_PROTECTED")


# ------------------------------------------------------------------ formulas (pure)
def regime_labels(tsmom, rv_pct):
    t = np.select([tsmom >= 0.5, tsmom <= -0.5], ["UP", "DOWN"], "RANGE")
    v = np.where(rv_pct >= 0.5, "HIVOL", "LOVOL")
    return pd.Series(np.where(np.isfinite(rv_pct.to_numpy(float)) & np.isfinite(tsmom.to_numpy(float)), pd.Series(t) + "/" + pd.Series(v), "NA"), index=tsmom.index)


def budget(train, reg_train, cell, kind):
    """Risk budget per leg in a cell, from past daily nets only."""
    n, cols = train.shape[1], list(train.columns)
    eq = pd.Series(1 / n, index=cols)
    if kind == "FIXED":
        return eq
    x = train[(reg_train == cell).to_numpy()]
    if len(x) < MIN_CELL:
        return eq
    s = (x.mean() / x.std().replace(0.0, np.nan)).fillna(0.0).clip(lower=0.0)
    if kind == "REGIME":
        return s / s.sum() if s.sum() > 0 else eq
    rest = s.drop("F1")
    out = pd.Series(1 / n, index=cols)
    out[rest.index] = (1 - 1 / n) * rest / rest.sum() if rest.sum() > 0 else (1 - 1 / n) / len(rest)
    return out


def month_weights(train, reg_train, kind):
    """{cell: leg weights} and the default (equal budget) weights."""
    sig = train.std().replace(0.0, np.nan)
    eq = pd.Series(1 / train.shape[1], index=train.columns)
    return {c: (budget(train, reg_train, c, kind) / sig).fillna(0.0) for c in CELLS}, (eq / sig).fillna(0.0)


def walk(X, reg, start, kind):
    """Daily leg weights, refit at each month start on earlier days only (first month with MIN_TRAIN days and >= start)."""
    W = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    months = pd.date_range(X.index[0].normalize().replace(day=1), X.index[-1], freq="MS", tz="UTC")
    for m0 in months:
        if m0 < start:
            continue
        tr = X.index < m0
        if tr.sum() < MIN_TRAIN:
            continue
        te = (X.index >= m0) & (X.index < m0 + pd.offsets.MonthBegin(1))
        wc, dflt = month_weights(X[tr], reg[tr], kind)
        vals = np.vstack([wc.get(r, dflt).reindex(X.columns).to_numpy() for r in reg[te]]) if te.any() else None
        if vals is not None:
            W.loc[te] = vals
    return W.dropna()


def apply(X, W, E, rebal=REBAL):
    """Net portfolio and rebalancing cost per day. E: each leg's mean gross position that day."""
    x, e = X.reindex(W.index), E.reindex(W.index).fillna(0.0)
    cost = (W.diff().abs().fillna(0.0) * e).sum(axis=1) * rebal
    return (W * x).sum(axis=1) - cost, cost


def worst_3m(x):
    idx = x.index.tz_convert(None)
    mon = pd.Series(x.to_numpy(), index=idx).groupby(idx.to_period("M")).sum()
    return float(mon.rolling(3).sum().min())


def metrics(x, rc, cost=None):
    idx = x.index.tz_convert(None)
    s = pd.Series(x.to_numpy(), index=idx)
    mon, q = s.groupby(idx.to_period("M")).sum(), s.groupby(idx.to_period("Q")).sum()
    top = np.sort(x.to_numpy())[::-1][:20].sum()
    p = rc.perf(x)
    out = dict(sharpe=p["sharpe"], total_sum_pct=round(float(x.sum()) * 100, 2), max_dd_pct=p["max_dd_pct"], pos_month=round(float((mon > 0).mean()), 3), pos_quarter=round(float((q > 0).mean()), 3), worst_3m_pct=round(worst_3m(x) * 100, 2), top20_share=round(float(top / x.sum()), 3) if x.sum() > 0 else None)
    if cost is not None:
        out["rebal_cost_pct"] = round(float(cost.sum()) * 100, 3)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--placebo", type=int, default=300)
    a = ap.parse_args()
    import crowd_context_all as ca
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    import research_core as rc
    from gate_reeval import paired_gain
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    costs = rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    days = lab.days
    rng = np.random.default_rng(20261109)
    P = m.add_crowd(b.panel(lab, ca), lab)

    def book(W):
        nets, gs = [], []
        for s in ca.REF:
            n, g, _ = ce.coin_book(lab.fr[s], W[s], pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            nets.append(s20.win(n, sr.START, sr.END))
            gs.append(g)
        return pd.concat(nets, axis=1).fillna(0).sum(axis=1), pd.concat(gs, axis=1).fillna(0).sum(axis=1)

    wf1 = {s: lab.w[s].fillna(0.0).where(lab.fr[s]["z24"].reindex(days).abs() >= 0.75, 0.0) for s in ca.REF}
    sigs = dict(BREAK_AGAINST=m.break_against, CROWD_COIL=m.crowd_coil)
    N, E = {}, {}
    N["F1"], E["F1"] = book(wf1)
    for k, fn in sigs.items():
        N[k], E[k] = book({s: b.weights(fn(d).reindex(d.index).fillna(0.0), d["size"])[0] for s, d in P.items()})
    X = pd.DataFrame(N)[list(LEGS)]
    X = X[(X.index >= rc.SEL0) & (X.index < rc.END)].fillna(0.0)
    Ex = pd.DataFrame(E)[list(LEGS)].reindex(X.index).fillna(0.0)
    res = dict(schema_version="regime_manager_v1", costs=costs, sanity_f1_max_diff=float((X["F1"] - rc.crowd(0.75).reindex(X.index)).abs().max()))
    saved = pd.read_parquet(ROOT / "analysis/reports/big_move_20261109/raw/crowd_rules_daily_net.parquet")
    res["sanity_legs_max_diff"] = {k: float((X[k] - saved[k].reindex(X.index)).abs().max()) for k in sigs}

    btc = lab.fr["BTC"]
    reg = regime_labels(btc["tsmom"].reindex(days), b.trailing_pct(btc["rv7_rv90"].reindex(days))).reindex(X.index)
    res["cell_days"] = reg.value_counts().to_dict()

    W = {k: walk(X, reg, START, k) for k in KINDS}
    PN = {k: apply(X, W[k], Ex) for k in KINDS}
    idx = PN["FIXED"][0].index
    target = PN["FIXED"][0].std()
    F1 = X["F1"].reindex(idx)
    scaled = {k: PN[k][0] * (target / PN[k][0].std()) for k in KINDS}
    scaled["F1_ALONE"] = F1 * (target / F1.std())
    pers = dict(pre=idx < rc.SEL1, test=idx >= rc.SEL1)
    res["budgets_last_month"] = {k: {c: {lg: round(float(v), 3) for lg, v in budget(X[X.index < W[k].index[-1].replace(day=1)], reg[X.index < W[k].index[-1].replace(day=1)], c, k).items()} for c in CELLS} for k in ("REGIME", "F1_PROTECTED")}
    res["portfolios"] = {k: dict(all=metrics(v, rc, PN[k][1] if k in PN else None), pre=metrics(v[pers["pre"]], rc), test=metrics(v[pers["test"]], rc)) for k, v in scaled.items()}

    # placebo: regime labels circularly shifted
    def placebo(kind):
        out_ = []
        v = reg.to_numpy()
        for _ in range(a.placebo):
            k = int(rng.integers(90, len(v) - 90))
            r2 = pd.Series(np.roll(v, k), index=reg.index)
            out_.append(rc.sharpe(apply(X, walk(X, r2, START, kind), Ex)[0]))
        return np.array(out_)

    res["decision"] = {}
    for k in ("REGIME", "F1_PROTECTED"):
        g = paired_gain(PN["FIXED"][0].to_numpy(), PN[k][0].to_numpy())
        per = {p: round(rc.sharpe(PN[k][0][mk]) - rc.sharpe(PN["FIXED"][0][mk]), 3) for p, mk in pers.items()}
        pl = placebo(k)
        act = rc.sharpe(PN[k][0])
        pl_p = float(np.mean(pl >= act))
        res["decision"][k] = dict(paired=g, gain_by_period=per, placebo_mean=round(float(np.nanmean(pl)), 2), placebo_p95=round(float(np.nanquantile(pl, .95)), 2), placebo_p=round(pl_p, 4), beats_fixed=bool(g["p_gain_le_0"] <= 0.10 and all(v >= 0 for v in per.values()) and pl_p <= 0.10))

    # mechanism (descriptive)
    C = {s: d["c"].to_numpy() for s, d in P.items()}
    mech = {}
    for name, fn in sigs.items():
        rows = []
        for s, d in P.items():
            sig = fn(d).reindex(d.index).fillna(0.0)
            brk = m.break_side(d).to_numpy()
            for i in b.one_at_a_time(sig):
                if rc.SEL0 <= d.index[i] < rc.END and i + b.HOLD < len(C[s]):
                    side = float(sig.iloc[i])
                    rows.append(dict(t=d.index[i], gross=side * (C[s][i + b.HOLD] / C[s][i] - 1), nd=float(d["norm"].iloc[i]) * side, brk=bool(np.any(brk[i:i + b.HOLD + 1] == side)), cell=reg.get(d.index[i], "NA")))
        T = pd.DataFrame(rows)
        big = T["nd"] >= b.BIG
        tot = T["gross"].sum()
        r = dict(n=len(T), gross_bps=round(float(T["gross"].mean()) * 1e4, 1), big_right_n=int(big.sum()), big_right_share_of_gross=round(float(T.loc[big, "gross"].sum() / tot), 3), rest_gross_bps=round(float(T.loc[~big, "gross"].mean()) * 1e4, 1))
        r["with_break"] = dict(n=int(T["brk"].sum()), gross_bps=round(float(T.loc[T["brk"], "gross"].mean()) * 1e4, 1))
        r["no_break"] = dict(n=int((~T["brk"]).sum()), gross_bps=round(float(T.loc[~T["brk"], "gross"].mean()) * 1e4, 1))
        T2 = T[T["t"] >= rc.SEL1]
        r["by_cell"] = {c: dict(n=int((T["cell"] == c).sum()), gross_bps=round(float(T.loc[T["cell"] == c, "gross"].mean()) * 1e4, 1) if (T["cell"] == c).any() else None, n_test=int((T2["cell"] == c).sum()), gross_bps_test=round(float(T2.loc[T2["cell"] == c, "gross"].mean()) * 1e4, 1) if (T2["cell"] == c).any() else None) for c in CELLS}
        mech[name] = r
    res["mechanism"] = mech
    print(json.dumps(res, ensure_ascii=False, default=str), flush=True)
    pd.DataFrame({k: v for k, v in scaled.items()}).to_parquet(out / "portfolios_daily_net.parquet")
    (out / "regime_manager.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
