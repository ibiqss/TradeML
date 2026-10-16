"""CROWD on the 'serious 20' alt universe (1A: per-coin own / BTC signal, alt basket blended with P3) and clean breadth sizing (1B).

Plan: analysis/reports/crowd_risk_20261015/PLAN_serious20.md (written before results).
Usage: python tools/crowd_serious20.py OUT_DIR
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
import crowd_multicoin as cm  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_variants as cv  # noqa: E402
import crowd_economics as ce  # noqa: E402
from crowd_sizing import pct  # noqa: E402

ALTS = ("XRP", "SUI", "BNB", "ADA", "ZEC", "ENA", "LINK", "AVAX", "LTC", "WLD", "AAVE", "BCH", "TAO", "NEAR", "FIL", "UNI", "DOT", "ONDO", "ARB", "TIA")
XS = ROOT / "data/snapshots/xcoinsS_20261016"
SEL0, SEL1, END = sr.START, pd.Timestamp("2025-11-01", tz="UTC"), sr.END
L3 = END - pd.Timedelta(days=92)
DD0, DD1 = pd.Timestamp("2024-08-01", tz="UTC"), pd.Timestamp("2025-05-01", tz="UTC")


def perf(x):
    if len(x) < 30 or x.std() == 0:
        return dict(days=int(len(x)))
    eq = (1 + x).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    cagr = float(eq.iloc[-1] ** (365 / len(x)) - 1)
    return dict(days=int(len(x)), total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2),
                max_dd_pct=round(dd * 100, 1), calmar=round(cagr / abs(dd), 2) if dd < 0 else None)


def win(x, a, b):
    return x[(x.index >= a) & (x.index < b)]


def periods(x, start=SEL0):
    return dict(selection=perf(win(x, start, SEL1)), test=perf(win(x, SEL1, END)), last3m=perf(win(x, L3, END)))


def alt_book(f, w, cost):
    """Daily net of one alt at full weight (taker), same arithmetic as crowd_multicoin.coin_book."""
    pos = pd.Series(w, index=f.index).where(f.index.hour == 0).ffill().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    r = held * f["close"].pct_change(fill_method=None).fillna(0.0) - held.diff().abs().fillna(0.0) * cost - held * f["fund_hourly"]
    return r.groupby(r.index.floor("D")).sum()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()  # loads BTC/ETH/SOL (+ the old 13 alts it needs internally) before the alt snapshot is redirected
    cm.XSNAP = cm.XSNAP_OLD = XS
    grid = lab.grid
    M = lab.p3(1, 0, 0, 0)
    res = dict(schema_version="crowd_serious20_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=periods(M), coins={}, baskets={}, blends={}, breadth={})
    print("M", res["M"], flush=True)
    V = cv.variants()
    btc_f = lab.fr["BTC"]
    btc_w = pd.Series(V["BASE"](btc_f), index=grid)
    btc_z24 = btc_f["global_ls_z"].rolling(24, min_periods=12).mean()
    frames, books = {}, {}
    for s in ALTS:
        f = cm.new_frame(s, grid)
        frames[s] = f
        z0 = f["global_ls_z"].first_valid_index()
        start = max(SEL0, (z0 + pd.Timedelta(days=1)).floor("D")) if z0 is not None else SEL1
        reg = cv.regime(f)
        side_btc = cv.side_of(btc_z24.to_numpy())
        fns = dict(OWN=V["BASE"](f), BTCSIG_BTCREG=btc_w.reindex(grid).to_numpy(), BTCSIG=side_btc * np.where(side_btc * reg > 0, 1.0, 0.5))
        c = dict(selection_start=str(start.date()), selection_days=int((SEL1 - start).days), variants={})
        for k, w in fns.items():
            b = win(alt_book(f, w, cv.COST), SEL0, END)
            st = win(alt_book(f, w, 2 * cv.COST), start, SEL1)
            p = periods(b, start)
            sel = p["selection"]
            ok = bool(c["selection_days"] >= 365 and sel.get("sharpe", -9) >= 0.7 and sel.get("total_pct", -9) > 0 and (1 + st).prod() > 1)
            c["variants"][k] = dict(**p, admitted=ok)
            books[(s, k)] = b
        res["coins"][s] = c
        print(f"{s:5s} sel from {c['selection_start']} | " + " | ".join(
            f"{k} sel {v['selection'].get('sharpe')} 11m {v['test'].get('sharpe')} {'OK' if v['admitted'] else '--'}" for k, v in c["variants"].items()), flush=True)

    def blend(alt, wcore):
        m_sel, a_sel = win(M, SEL0, SEL1), win(alt, SEL0, SEL1)
        a = alt.reindex(M.index).fillna(0.0)
        x = wcore * M / m_sel.std() + (1 - wcore) * a / a_sel.std()
        return x * (m_sel.std() / win(x, SEL0, SEL1).std())

    m_dd = perf(win(M, DD0, DD1))["max_dd_pct"]
    for k in ("OWN", "BTCSIG_BTCREG", "BTCSIG"):
        members = [s for s in ALTS if res["coins"][s]["variants"][k]["admitted"]]
        if not members:
            res["baskets"][k] = dict(members=[])
            continue
        alt = pd.concat([books[(s, k)] for s in members], axis=1).mean(axis=1)  # equal weight over coins alive that day
        res["baskets"][k] = dict(members=members, **periods(alt), corr_with_M_sel=round(float(pd.concat([win(M, SEL0, SEL1), win(alt, SEL0, SEL1)], axis=1).corr().iloc[0, 1]), 2))
        for wc in (0.7, 0.5):
            x = blend(alt, wc)
            p = periods(x)
            dd = perf(win(x, DD0, DD1))["max_dd_pct"]
            ok = bool(p["selection"]["calmar"] >= 1.10 * res["M"]["selection"]["calmar"] and p["test"]["sharpe"] >= res["M"]["test"]["sharpe"] and dd >= m_dd)
            res["blends"][f"{k}|{int(wc * 100)}/{int(100 - wc * 100)}"] = dict(**p, dd_2024_08_2025_04=dd, M_dd_same_window=m_dd, accepted=ok)
        print(f"basket {k}: {len(members)} coins {members} | {res['baskets'][k]['selection']} | test {res['baskets'][k]['test']}", flush=True)
        for kk in (f"{k}|70/30", f"{k}|50/50"):
            b = res["blends"][kk]
            print(f"  blend {kk}: sel sh {b['selection']['sharpe']} calmar {b['selection']['calmar']} (M {res['M']['selection']['calmar']}) | 11m sh {b['test']['sharpe']} "
                  f"(M {res['M']['test']['sharpe']}) | dd 24-08..25-04 {b['dd_2024_08_2025_04']} (M {m_dd}) | accepted {b['accepted']}", flush=True)

    # 1B — breadth sizing on P3 from the clean universe
    Z = pd.DataFrame({s: f["global_ls_z"].rolling(24, min_periods=12).mean().reindex(lab.days) for s, f in frames.items()})
    for s in ca.REF:
        Z[s] = lab.fr[s]["global_ls_z"].rolling(24, min_periods=12).mean().reindex(lab.days)
    Mst = periods(M)
    for name, peers_of in (("1B", lambda s: [o for o in Z.columns if o != s]), ("1B-ALT", lambda s: list(ALTS))):
        mult = {}
        for s in ca.REF:
            zo = Z[peers_of(s)]
            lp = pct((zo > .5).where(zo.notna()).mean(axis=1))
            sp = pct((zo < -.5).where(zo.notna()).mean(axis=1))
            mult[s] = sr.m2(pd.Series(np.where(lab.w[s] < 0, lp, sp), index=lab.days), sr.CENTER["thr"], sr.CENTER["mults"])
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * mult[s], pd.Series(1 / 3, index=lab.days), "maker", lab.wins.get(s))
            parts.append(win(n, SEL0, END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        p = periods(x)
        ok = bool(p["selection"]["sharpe"] >= Mst["selection"]["sharpe"] and p["test"]["sharpe"] >= Mst["test"]["sharpe"] + 0.05)
        res["breadth"][name] = dict(**p, accepted=ok, yearly={str(y): round(float(x[x.index.year == y].mean() / x[x.index.year == y].std() * math.sqrt(365)), 2)
                                                              for y in range(2022, 2027)})
        print(f"{name}: sel {p['selection']} | 11m {p['test']} | 3m {p['last3m'].get('total_pct')} | accepted {ok} | yearly {res['breadth'][name]['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_serious20.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
