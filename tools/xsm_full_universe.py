"""XSM_7D_K4 on the full Binance USD-M universe (delisted included) + G / H stacking at full size.

Plan: analysis/reports/xsm_full_universe_20261122/PLAN_xsm_full_universe.md (committed before results).
Rule functions are imported unchanged from tools/binance_alts_study.py.
Usage: py tools/xsm_full_universe.py [--no-ledger]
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
import binance_alts_study as bas  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/xsm_full_universe_20261122/PLAN_xsm_full_universe.md"
OUT = ROOT / "analysis/reports/xsm_full_universe_20261122"
SNAP = ROOT / "data/snapshots/binance_um_1d_20261122"
DAYS = pd.date_range("2021-12-01", "2026-10-14", freq="D", tz="UTC")


def load_panel(snap=SNAP, days=DAYS):
    """close / qvol at day d = the 1d kline that opened at d - 1 (closed at d 00:00); funding summed over (d - 1, d]."""
    close, qvol, fsum = {}, {}, {}
    for kp in sorted(snap.glob("*_1d.parquet")):
        sym = kp.name.replace("USDT_1d.parquet", "")
        k = pd.read_parquet(kp)
        if k.empty:
            continue
        t = k.index + pd.Timedelta(days=1)
        close[sym] = pd.Series(k["close"].to_numpy(), index=t).reindex(days)
        qvol[sym] = pd.Series(k["quote_volume"].to_numpy(), index=t).reindex(days)
        fp = snap / f"{sym}USDT_funding.parquet"
        f = pd.read_parquet(fp)["rate"] if fp.exists() else pd.Series(dtype=float)
        if len(f):
            de = (f.index - pd.Timedelta(seconds=1)).floor("D") + pd.Timedelta(days=1)
            fsum[sym] = f.groupby(de).sum().reindex(days).fillna(0.0)
        else:
            fsum[sym] = pd.Series(0.0, index=days)
    return dict(close=pd.DataFrame(close, index=days), qvol=pd.DataFrame(qvol, index=days), fund_sum=pd.DataFrame(fsum, index=days))


def xsm(panel, mode="7D", k=4, min_vol=bas.MIN_MED_VOL_USD, penalty=bas.DELIST_PENALTY, taker=bas.TAKER_SIDE):
    elig = bas.eligible_mask(panel["close"], panel["qvol"], min_vol=min_vol)
    w = bas.build_xs_momentum_weights(panel["close"], elig, mode, k=k, rebal_weekday=6)
    net, px, fu, co, turn = bas.simulate_xs_weights(panel["close"], panel["fund_sum"], w, taker_side=taker, delist_penalty=penalty)
    return dict(net=net, price=px, fund=fu, cost=co, turn=turn, elig=elig, w=w)


def to_hold_day(s):
    """XSM series are indexed by the accrual day d + 1; F1 books by the decision day d. Shift onto the decision day."""
    s = s.copy()
    s.index = s.index - pd.Timedelta(days=1)
    return s


def raw(x):
    x = pd.Series(x).dropna()
    eq = (1 + x).cumprod()
    return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax().clip(lower=1) - 1).min() * 100), sharpe=rc.sharpe(x))


def g_and_h():
    import f1_fees as ff
    import f1_fund_oi as fo
    rc.use_costs()
    L = rc.lab()
    days = L.days
    W = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) for s in ("BTC", "ETH", "SOL")}
    base, _ = fo.book(W)
    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).reindex(days).fillna(1.0)
    fee = ff.fee_mult(days)
    hb, _ = fo.book({s: W[s] * fee for s in W})
    return base, base * dvt.reindex(base.index).fillna(1.0), hb * dvt.reindex(hb.index).fillna(1.0)


def summary(s):
    s = pd.Series(s)
    m = s[(s.index >= rc.SEL0) & (s.index < rc.END)]
    per = rc.periods(m)
    reg = bas.regularity_stats(m)
    return dict(raw(m), half1=per["half1"].get("sharpe"), half2=per["half2"].get("sharpe"), test=per["test"].get("sharpe"),
                pos_months_pct=reg.get("pos_months_pct"), max_underwater_days=reg.get("max_underwater_days"), worst_month_pct=reg.get("worst_month_pct"),
                skew=reg.get("skew"))


def run(ledger=True):
    from research_eval import overlay_paired_gain
    panel = load_panel()
    days = panel["close"].index
    mask = (days >= rc.SEL0) & (days < rc.END)
    res = dict(plan=PLAN, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), coins=int(panel["close"].shape[1]))

    p = xsm(panel)
    s, s2 = p["net"][mask], bas.simulate_xs_weights(panel["close"], panel["fund_sum"], p["w"], taker_side=2 * bas.TAKER_SIDE)[0][mask]
    ec = p["elig"].loc[mask].sum(axis=1)
    held = p["w"].loc[mask]
    res["universe"] = dict(eligible_min=int(ec.min()), eligible_median=int(ec.median()), eligible_max=int(ec.max()),
                           eligible_by_year={str(y): int(ec[ec.index.year == y].median()) for y in sorted(set(ec.index.year))},
                           coins_ever_held=int((held != 0).any().sum()),
                           delisted_ever_held=sorted(c for c in held.columns[(held != 0).any()] if panel["close"][c].loc[:"2026-10-14"].iloc[-30:].isna().all()))
    rand = bas.run_xs_random_control(panel["close"], panel["fund_sum"], p["elig"], k=4, rebal_weekday=6, reps=500, seed=bas.SEED)
    per = rc.periods(s)
    per["all"], per["all_2x"] = rc.perf(s), rc.perf(s2)
    prim = dict(periods=per, bootstrap=bas.block_bootstrap_p(s, 14, 2000, bas.SEED), p_rand=float(np.mean(rand >= rc.sharpe(s))),
                rand_median_sharpe=float(np.median(rand)), regularity=bas.regularity_stats(s),
                yearly_sharpe={str(y): round(rc.sharpe(s[s.index.year == y]), 2) for y in sorted(set(s.index.year))},
                annual_pct=dict(price=float(p["price"][mask].mean() * 36500), funding=float(p["fund"][mask].mean() * 36500),
                                cost=float(-p["cost"][mask].mean() * 36500), net=float(s.mean() * 36500)),
                turnover_yr=float(p["turn"][mask].sum() / (mask.sum() / 365)),
                last3m=raw(s[s.index >= s.index[-1] - pd.Timedelta(days=91)]))
    ok = (prim["bootstrap"]["p_le_0"] <= 0.10 and all(per[k]["sharpe"] >= 0 for k in ("half1", "half2", "test"))
          and per["all_2x"]["sharpe"] > 0 and prim["p_rand"] <= 0.10)
    prim["status"] = "PAPER-IZLEME" if ok else "RED"
    res["XSM_7D_K4_FULLU"] = prim

    desc = {}
    series = {"XSM_7D_K4_FULLU": p["net"]}
    for name, kw in (("XSM_14D_K4", dict(mode="14D")), ("XSM_7_21_K4", dict(mode="7_21")), ("XSM_7D_K3", dict(k=3)),
                     ("XSM_7D_K4_50M", dict(min_vol=50e6)), ("XSM_7D_K4_PEN300", dict(penalty=0.03))):
        q = xsm(panel, **kw)
        x = q["net"][mask]
        series[name] = q["net"]
        pp = rc.periods(x)
        desc[name] = dict(sharpe=rc.sharpe(x), half1=pp["half1"]["sharpe"], half2=pp["half2"]["sharpe"], test=pp["test"]["sharpe"],
                          **{k2: v for k2, v in raw(x).items() if k2 != "sharpe"}, pos_months_pct=bas.regularity_stats(x)["pos_months_pct"],
                          last3m_pct=raw(x[x.index >= x.index[-1] - pd.Timedelta(days=91)])["total_pct"])
    res["descriptive"] = desc

    old = pd.read_csv(ROOT / "analysis/reports/binance_single_venue_20261122/raw/daily_returns.csv", index_col=0, parse_dates=True)["XSM_7D_K4"]
    res["old_52coin_XSM_7D_K4"] = dict(sharpe=rc.sharpe(old), corr_with_full=float(old.corr(p["net"].reindex(old.index))))

    F1, G, H = g_and_h()
    X = to_hold_day(p["net"]).reindex(G.index).fillna(0.0)
    m = (G.index >= rc.SEL0) & (G.index < rc.END)
    res["corr"] = dict(F1=float(X[m].corr(F1[m])), G=float(X[m].corr(G[m])), H=float(X[m].corr(H[m])))
    stack = {"G": G, "G+XSM": G + X, "G+XSM/2": G + 0.5 * X, "H": H, "H+XSM": H + X, "H+XSM/2": H + 0.5 * X, "XSM": X}
    res["stack"] = {k: summary(v) for k, v in stack.items()}
    res["paired_gain"] = {k: overlay_paired_gain(b[m], (b + X)[m])["sharpe"] for k, b in (("G", G), ("H", H))}
    res["min_capital_usd"] = dict(per_coin_weight=1 / 8, min_order_usd=5.0, capital_for_min_order=40.0,
                                  note="each of 8 legs gets capital/8; Binance alt min order is 5 USD")

    if ledger:
        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        append_ledger(LEDGER, dict(at=res["generated_at"], name="XSM_7D_K4_FULLU", family="binance_xs_mom_v1", source="xs_price_momentum", plan=PLAN,
                                   code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=7,
                                   posthoc=False, trades=int(round(prim["turnover_yr"] * 4.6)), sharpe=round(per["all"]["sharpe"], 2),
                                   p=prim["bootstrap"]["p_le_0"], q=prim["bootstrap"]["p_le_0"], dsr=None, status=prim["status"],
                                   flags=["DATA_SEEN", "BINANCE_ONLY", "MARKET_NEUTRAL"]))
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/xsm_full_universe.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame({k: v for k, v in series.items()})[mask].to_csv(OUT / "raw/xsm_daily.csv")
    pd.DataFrame(stack)[m].to_csv(OUT / "raw/stack_daily.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    r = run(ledger="--no-ledger" not in sys.argv)
    print(json.dumps({k: r[k] for k in ("coins", "universe")}, default=float))
    x = r["XSM_7D_K4_FULLU"]
    pp = x["periods"]
    print("PRIMARY", x["status"], "Sh %.2f h1 %.2f h2 %.2f test %.2f 2x %.2f tot %.0f DD %.1f P %.4f prand %.3f (rand med %.2f) last3m %s" % (
        pp["all"]["sharpe"], pp["half1"]["sharpe"], pp["half2"]["sharpe"], pp["test"]["sharpe"], pp["all_2x"]["sharpe"], pp["all"]["total_pct"],
        pp["all"]["max_dd_pct"], x["bootstrap"]["p_le_0"], x["p_rand"], x["rand_median_sharpe"], {k: round(v, 2) for k, v in x["last3m"].items()}))
    print("years", x["yearly_sharpe"], "annual", {k: round(v, 1) for k, v in x["annual_pct"].items()}, "reg", x["regularity"])
    for k, v in r["descriptive"].items():
        print("DESC", k, {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})
    print("old52", r["old_52coin_XSM_7D_K4"], "corr", r["corr"])
    for k, v in r["stack"].items():
        print("STACK", k, {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})
    print("paired", r["paired_gain"])
