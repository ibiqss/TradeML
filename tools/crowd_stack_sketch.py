"""POST-HOC stacking of today's Sharpe improvers (descriptive design sketch, not evidence)."""
import sys, math
sys.path.insert(0, r"C:/Users/ibiş/Desktop/TradeBOTU"); sys.path.insert(0, r"C:/Users/ibiş/Desktop/TradeBOTU/tools")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import crowd_risk_report as rr, crowd_context_all as ca, crowd_variants as cv, crowd_economics as ce, combo_context_study as cc, alt_program as ap
from crowd_sizing import pct, mult
START, END, TEST0 = rr.START, rr.END, cv.TEST[0]
SEL1 = pd.Timestamp("2025-11-01", tz="UTC")
# P3 books: official, maker+S_VOL, maker+S_BOTH
grid = pd.date_range(cc.START + pd.Timedelta(hours=1), cc.END, freq="h", tz="UTC"); days = grid[grid.hour == 0]
fr = {s: ca.ctx_frame(s, grid) for s in ca.REF + ca.ALTS}
Z = pd.DataFrame({s: f["z24"].reindex(days) for s, f in fr.items()})
base = cv.variants()["BASE"]
import maker_execution as mx
wins = {s: mx.windows(s) for s in ca.REF}
def p3(rule):
    out = []
    for s in ca.REF:
        f = fr[s]; w = pd.Series(base(f), index=grid).reindex(days)
        mv = pd.Series(mult(pct(f["volume_z"].reindex(days)).fillna(.5)), index=days)
        zo = Z[[o for o in Z.columns if o != s]]
        lm = pd.Series(mult(pct((zo > .5).where(zo.notna()).mean(axis=1)).fillna(.5)), index=days)
        sm = pd.Series(mult(pct((zo < -.5).where(zo.notna()).mean(axis=1)).fillna(.5)), index=days)
        mb = pd.Series(np.where(w < 0, lm, sm), index=days)
        m = dict(BASE=1.0, SVOL=mv, SBOTH=(mv + mb) / 2)[rule]
        cost = "taker" if rule == "BASE" else "maker"
        out.append(ce.coin_book(f, w * m, pd.Series(1 / 3, index=days), cost, wins[s])[0])
    return pd.concat(out, axis=1).fillna(0).sum(axis=1)
books = dict(P3_official=p3("BASE"), P3_maker_SVOL=p3("SVOL"), P3_maker_SBOTH=p3("SBOTH"))
b = ap.build()
alt = pd.concat([pd.concat([ce.coin_book(b["frames"][s], pd.Series(b["W"][r][s], index=days), pd.Series(1 / 13, index=days), "taker", None)[0]
                            for s in ap.ALTS], axis=1).fillna(0).sum(axis=1) for r in ("OWN", "BTC", "A1", "A2", "A3", "A4", "OWN_BR")], axis=1).mean(axis=1)
def cut(x): return x[(x.index >= START) & (x.index < END)]
def blend(a, c, wa):
    a, c = cut(a), cut(c).reindex(cut(a).index).fillna(0)
    sa, sc = a[a.index < SEL1].std(), c[c.index < SEL1].std()
    return (1 - wa) * a / sa + wa * c / sc
def dvt(x, L=60):
    k = 1 / x.std()
    vol = x.rolling(L, min_periods=30).std().shift(1)
    return x * (1 / vol).clip(0.25 * k, 2 * k).fillna(k)
def stats(x, target):
    x = x * (target / (x.std() * math.sqrt(365)))
    eq = (1 + x).cumprod(); yrs = len(x) / 365
    sh = lambda y: round(float(y.mean() / y.std() * math.sqrt(365)), 2)
    t = x[x.index >= TEST0]
    return dict(sharpe_all=sh(x), sharpe_sel=sh(x[x.index < SEL1]), sharpe_11m=sh(t), cagr=round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 1),
                maxdd=round(float((eq / eq.cummax() - 1).min() * 100), 1), last11m=round(float(((1 + t).prod() - 1) * 100), 1))
rows = {}
for name, x in books.items():
    rows[name] = cut(x)
    rows[name + "+ALT30"] = blend(x, alt, 0.3)
    rows[name + "+ALT30+DVT"] = dvt(blend(x, alt, 0.3))
for name, x in rows.items():
    s15, s20, s25 = stats(x, .15), stats(x, .20), stats(x, .25)
    print(f"{name:28s} Sharpe all {s15['sharpe_all']} sel {s15['sharpe_sel']} 11m {s15['sharpe_11m']} | @15%: {s15['cagr']}% dd {s15['maxdd']} | @20%: {s20['cagr']}% dd {s20['maxdd']} 11m {s20['last11m']}% | @25%: {s25['cagr']}% dd {s25['maxdd']} 11m {s25['last11m']}%")
