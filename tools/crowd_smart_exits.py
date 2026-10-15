"""CROWD_MA200 smart exits: leave (FLAT) or halve (HALF) an open trade from its 2nd day when the trade thesis weakens.

Plan: analysis/reports/crowd_risk_20261015/PLAN_smart_exits.md (commit 443df8c9), written before results.
Usage: python tools/crowd_smart_exits.py OUT_DIR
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
import crowd_variants as cv  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import combo_context_study as cc  # noqa: E402
from crowd_sizing import pct  # noqa: E402

START, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC")
SEL1 = pd.Timestamp("2025-11-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
RULES = ("X1", "X2", "X3", "X4", "X5", "X6")


def sh(x):
    return round(float(x.mean() / x.std() * math.sqrt(365)), 2)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    grid = pd.date_range(cc.START + HOUR, cc.END, freq="h", tz="UTC")
    days = grid[grid.hour == 0]
    fr = {s: ca.ctx_frame(s, grid) for s in ca.REF + ca.ALTS}
    Z = pd.DataFrame({s: f["z24"].reindex(days) for s, f in fr.items()})
    base = cv.variants()["BASE"]
    coef = pd.Series(1 / 3, index=days)
    per = {}
    for s in ca.REF:
        f = fr[s]
        w = pd.Series(base(f), index=grid).reindex(days)
        side = np.sign(w)
        cd = -side
        ep = (side != side.shift(1)).cumsum()
        k = side.groupby(ep).cumcount() + 1  # day number inside the trade
        z = Z[s]
        z_entry = (z * cd).groupby(ep).transform("first")
        ctx = f.reindex(days)
        tb_p = pct(ctx["taker_buy_24h"])
        fz_p = pct(ctx["funding_z"])
        vol_p = pct(ctx["volume_z"])
        zo = Z[[o for o in Z.columns if o != s]]
        long_p = pct((zo > .5).where(zo.notna()).mean(axis=1))
        short_p = pct((zo < -.5).where(zo.notna()).mean(axis=1))
        br_p = pd.Series(np.where(cd > 0, long_p, short_p), index=days)
        cond = dict(
            X1=(ctx["ret_72h"] * cd > 0) & (ctx["oi_72h_z"] > 0),
            X2=(z * cd - z_entry) > 0.5,
            X3=pd.Series(np.where(cd > 0, tb_p >= 2 / 3, tb_p <= 1 / 3), index=days),
            X4=pd.Series(np.where(cd > 0, fz_p >= 2 / 3, fz_p <= 1 / 3), index=days),
            X5=vol_p <= 1 / 3,
            X6=br_p <= 1 / 3)
        active2 = (side != 0) & (k >= 2)
        base_net, _, _ = ce.coin_book(f, w, coef, "taker", None)
        per[s] = dict(f=f, w=w, ep=ep, side=side, cond={c: (v.fillna(False).astype(bool) & active2) for c, v in cond.items()}, base_net=base_net)

    def book(rule, mode):
        nets, trades = [], []
        for s, d in per.items():
            w = d["w"].copy()
            if rule is not None:
                mlt = 0.0 if mode == "FLAT" else 0.5
                w = w.where(~d["cond"][rule], w * mlt)
            n, _, _ = ce.coin_book(d["f"], w, coef, "taker", None)
            nets.append(n)
            g = pd.DataFrame(dict(net=n.reindex(days).fillna(0), ep=d["ep"], side=d["side"]))
            g = g[(g["side"] != 0) & (g.index >= START) & (g.index < END)]
            trades.append(g.groupby("ep")["net"].sum())
        port = pd.concat(nets, axis=1).fillna(0).sum(axis=1)
        port = port[(port.index >= START) & (port.index < END)]
        t = pd.concat(trades)
        eq = (1 + port).cumprod()
        return dict(sharpe_all=sh(port), sharpe_sel=sh(port[port.index < SEL1]), sharpe_11m=sh(port[port.index >= SEL1]),
                    cagr_pct=round(float((eq.iloc[-1] ** (365 / len(port)) - 1) * 100), 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                    avg_loss_pct=round(float(t[t < 0].mean() * 100), 3), worst_trade_pct=round(float(t.min() * 100), 2),
                    avg_win_pct=round(float(t[t > 0].mean() * 100), 3), hit=round(float((t > 0).mean()), 3))

    res = dict(schema_version="crowd_smart_exits_v1", plan_commit="443df8c9", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", rules={})
    b = book(None, None)
    res["no_exit"] = b
    print("no_exit", b)
    for r in RULES:
        trig = pd.concat([d["cond"][r][(d["cond"][r].index >= START) & (d["cond"][r].index < END)] for d in per.values()])
        miss = pd.concat([d["base_net"].reindex(days)[d["cond"][r]] for d in per.values()])
        miss = miss[(miss.index >= START) & (miss.index < END)]
        info = dict(trigger_days=int(trig.sum()), share_of_trade_days=round(float(trig.sum() / sum(((d["side"] != 0) & (d["side"].index >= START)).sum() for d in per.values())), 3),
                    base_pnl_on_trigger_days_bps=round(float(miss.mean() * 1e4), 1))
        for mode in ("FLAT", "HALF"):
            x = book(r, mode)
            x["accepted"] = bool(x["sharpe_sel"] >= b["sharpe_sel"] + 0.05 and x["sharpe_11m"] >= b["sharpe_11m"] - 0.1 and x["avg_loss_pct"] > b["avg_loss_pct"])
            res["rules"][f"{r}|{mode}"] = dict(**info, **x)
            print(f"{r}|{mode:4s} trig {info['trigger_days']} ({info['share_of_trade_days']}) base pnl on trig {info['base_pnl_on_trigger_days_bps']} bps | "
                  f"sh all {x['sharpe_all']} sel {x['sharpe_sel']} 11m {x['sharpe_11m']} cagr {x['cagr_pct']} dd {x['max_dd_pct']} | avg loss {x['avg_loss_pct']} "
                  f"worst {x['worst_trade_pct']} avg win {x['avg_win_pct']} | accepted {x['accepted']}", flush=True)
    acc = [k for k, v in res["rules"].items() if v["accepted"]]
    res["accepted"] = acc
    # combination of up to 3 accepted (descriptive)
    if len(acc) >= 2:
        chosen = sorted(acc, key=lambda k: -res["rules"][k]["sharpe_sel"])[:3]
        for d in per.values():
            d["cond"]["COMBO"] = pd.concat([d["cond"][c.split("|")[0]] for c in chosen], axis=1).any(axis=1)
        mode = "HALF" if all(c.endswith("HALF") for c in chosen) else "FLAT"
        res["combo"] = dict(members=chosen, mode=mode, **book("COMBO", mode))
        print("COMBO", res["combo"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_smart_exits.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("accepted", acc)


if __name__ == "__main__":
    main()
