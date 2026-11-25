"""newdata2 variables (CFTC, Hyperliquid, BTC on-chain, COIN-M) as standalone daily BTC/ETH/SOL legs.

Plan: analysis/reports/newdata2_standalone_20261125/PLAN_newdata2_standalone.md (commit bda857bf, before these rules were run).
Variables: crowd_newdata2.variables (same known-at times). Book: crowd_economics.coin_book, taker, 1/3 per coin.
Usage: py tools/newdata2_standalone.py [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/newdata2_standalone_20261125/PLAN_newdata2_standalone.md"
OUT = ROOT / "analysis/reports/newdata2_standalone_20261125"
DIRECTION = dict(CFTC_AM=1, CFTC_LEV=-1, HL_FUND=-1, HL_SPREAD=-1, OC_FEES=1, OC_TX=1, OC_ADDR=1, CM_OI=-1, CM_TAKER=1)
EDGES = (0.5, 1.0, 1.5)
COINS = ("BTC", "ETH", "SOL")


def position(z, direction, e):
    """+direction when z >= e, -direction when z <= -e, else 0; NaN z -> 0."""
    z = pd.Series(z, dtype=float)
    p = np.where(z >= e, direction, np.where(z <= -e, -direction, 0.0))
    return pd.Series(p, index=z.index, dtype=float)


def book(lab, V, name, e, cost_mult=1.0):
    import crowd_economics as ce

    nets, expo = [], []
    for s in COINS:
        w = position(V[name][s].reindex(lab.days), DIRECTION[name], e)
        n, g, turn = ce.coin_book(lab.fr[s], w, pd.Series(1 / 3, index=lab.days), "taker")
        if cost_mult != 1.0:
            extra = (turn * ce.TAKER * (cost_mult - 1)).groupby(turn.index.floor("D")).sum()
            n = n - extra.reindex(n.index).fillna(0.0)
        nets.append(n)
        expo.append(w.abs())
    return pd.concat(nets, axis=1).fillna(0.0).sum(axis=1), pd.concat(expo, axis=1).mean(axis=1)


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q, prev = np.empty_like(p), 1.0
    for r, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, p[i] * len(p) / r)
        q[i] = prev
    return q


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    import crowd_newdata2 as nd2
    import crowd_stack_robust as sr
    from research_eval import LEDGER, Ctx, _git, append_ledger

    lab = sr.Lab()
    V = nd2.variables(lab)
    ctx = Ctx()
    F1 = ctx.sl["CROWD_F1"]
    nets, expo, res = {}, {}, {}
    for name in DIRECTION:
        for e in EDGES:
            n, x = book(lab, V, name, e)
            nets[f"{name}_E{e}"], expo[f"{name}_E{e}"] = n, x
    win = lambda x: x[(x.index >= rc.SEL0) & (x.index < rc.END)]  # noqa: E731
    first = {}
    for name in DIRECTION:
        n = win(nets[f"{name}_E1.0"]).reindex(ctx.sl.index).fillna(0.0)
        trades = int((win(expo[f"{name}_E1.0"]).diff().abs() > 0).sum() * 3)
        first[name] = (n, trades, ctx.evaluate_series(f"ND2_{name}_E1", n, trades))
    qs = dict(zip(DIRECTION, bh([first[k][2]["p"] for k in DIRECTION])))
    for name in DIRECTION:
        n, trades, _ = first[name]
        ev = ctx.evaluate_series(f"ND2_{name}_E1", n, trades, q=float(qs[name]))
        live = n[n.index >= n.ne(0).idxmax()] if n.ne(0).any() else n
        sel = live[live.index < rc.SEL1]
        plate = {e: round(rc.sharpe(win(nets[f"{name}_E{e}"])[lambda x: x.index < rc.SEL1].loc[sel.index[0]:] if len(sel) else pd.Series(dtype=float)), 2) for e in EDGES}
        n2, _ = book(lab, V, name, 1.0, cost_mult=2.0)
        n2 = win(n2).reindex(sel.index).fillna(0.0)
        cf = float(live.corr(F1.reindex(live.index).fillna(0.0)))
        late = live[live.index >= rc.HALF]
        g = dict(evaluate_series=ev["status"] != "RED", plateau=float(np.median(list(plate.values()))) > 0 and len({np.sign(v) for v in plate.values()}) == 1,
                 cost2x=rc.sharpe(n2) > 0, independence=abs(cf) <= 0.3, since_2024=rc.sharpe(late) > 0)
        res[name] = dict(direction=DIRECTION[name], status="PAPER-IZLEME" if all(g.values()) else "RED", gates=g, q_bh=round(float(qs[name]), 3),
                         eval={k: ev[k] for k in ("status", "gates", "p", "periods", "period_sharpe", "dsr") if k in ev},
                         start=str(live.index[0].date()), sharpe=round(rc.sharpe(live), 2), sel_sharpe=round(rc.sharpe(sel), 2),
                         test_sharpe=round(rc.sharpe(live[live.index >= rc.SEL1]), 2), since_2024=round(rc.sharpe(late), 2), plateau_sel=plate,
                         cost2x_sel=round(rc.sharpe(n2), 2), corr_F1=round(cf, 3), in_market=round(float(win(expo[f"{name}_E1.0"]).mean()), 3),
                         total_pct=round(float(live.sum() * 100), 1),
                         yearly={str(y): round(rc.sharpe(v), 2) for y, v in live.groupby(live.index.year)}, trades=trades,
                         f1_add=rc.contribution(n)["add"]["CROWD_F1"])
    OUT.joinpath("raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/newdata2_standalone.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.DataFrame({k: win(v) for k, v in nets.items()}).to_parquet(OUT / "raw/daily.parquet")
    if not a.no_ledger:
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for name, r in res.items():
            append_ledger(LEDGER, dict(at=now, name=f"ND2_{name}_E1", family="newdata2_standalone_v1", source=name.lower(), plan=PLAN, code_sha=sha,
                                       commit=commit, tool_dirty=dirty, hold=1, posthoc=False, trades=r["trades"], sharpe=r["sel_sharpe"],
                                       p=r["eval"].get("p"), q=r["q_bh"], dsr=r["eval"].get("dsr"), status=r["status"], flags=["PARTIAL_DATA_SEEN"]))
    for name, r in res.items():
        print(f"{name:10s} {r['status']:12s} sh {r['sharpe']:5} sel {r['sel_sharpe']:5} test {r['test_sharpe']:5} 24+ {r['since_2024']:5} p {r['eval'].get('p')} "
              f"q {r['q_bh']} plate {r['plateau_sel']} c2x {r['cost2x_sel']} corrF1 {r['corr_F1']} inmkt {r['in_market']} yrs {r['yearly']} F1add {r['f1_add']}", flush=True)


if __name__ == "__main__":
    main()
