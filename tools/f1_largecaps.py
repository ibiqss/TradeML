"""CROWD-F1 on large coins with their own signal (plan analysis/reports/f1_largecaps_20261113/PLAN_f1_largecaps.md).
Usage: python tools/f1_largecaps.py OUT_DIR [--draws 2000]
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

CORE = ("BTC", "ETH", "SOL")
COINS = ("BNB", "XRP", "DOGE", "ADA", "TRX", "LINK", "AVAX", "BCH", "LTC")
THRESHOLD, MIN_SHARPE, P_MAX, Q_MAX = 0.75, 0.7, 0.10, 0.20
FAMILY = "f1_largecaps_v1"
PLAN = "analysis/reports/f1_largecaps_20261113/PLAN_f1_largecaps.md"


def with_coin(core, cand, mask):
    """Equal weight of the three core books and the candidate, scaled to the core's volatility on `mask`."""
    base = core.mean(axis=1)
    p = (core.sum(axis=1) + cand.reindex(core.index).fillna(0.0)) / (core.shape[1] + 1)
    return base, p * (base[mask].std() / p[mask].std())


def decide(sel_sharpe, totals, p, q, base_sharpes, with_sharpes):
    gates = dict(selection_sharpe=bool(np.isfinite(sel_sharpe) and sel_sharpe >= MIN_SHARPE), periods_nonnegative=all(v is not None and v >= 0 for v in totals.values()),
                 significant=bool(p <= P_MAX and q <= Q_MAX), portfolio=bool(with_sharpes[0] >= base_sharpes[0] and with_sharpes[1] >= base_sharpes[1]))
    return ("PAPER-ADAYI" if all(gates.values()) else "RED"), gates


def entries(w):
    """Number of entries: days where the position goes from flat or the other side to a side."""
    s = np.sign(np.nan_to_num(np.asarray(w, float)))
    return int(((s != 0) & (s != np.r_[0.0, s[:-1]])).sum())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{FAMILY}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    import big_move_study as b
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    import research_core as rc
    import research_eval as ev
    rc.use_costs("REAL_USDT_BNB")
    L, rng = rc.lab(), np.random.default_rng(20261113)
    one = pd.Series(1.0, index=L.days)

    def book(s):
        w = rc.crowd_targets(s, THRESHOLD)
        n, _, _ = ce.coin_book(L.fr[s], w, one, "taker", None)
        return s20.win(n, sr.START, sr.END), w[(w.index >= sr.START) & (w.index < sr.END)]

    X = pd.DataFrame({s: book(s)[0] for s in CORE}).fillna(0.0)
    sel, test = (X.index >= rc.SEL0) & (X.index < rc.SEL1), (X.index >= rc.SEL1) & (X.index < rc.END)
    base = X.mean(axis=1)
    res = dict(schema_version=FAMILY, threshold=THRESHOLD, cost="taker REAL_USDT_BNB", core={s: dict(periods=rc.periods(X[s]), entries=entries(book(s)[1])) for s in CORE},
               core_portfolio=dict(periods=rc.periods(base), by_year={int(y): round(rc.sharpe(g), 2) for y, g in base.groupby(base.index.year)}), coins={})
    raw = {}
    for s in COINS:
        n, w = book(s)
        n = n.reindex(X.index).fillna(0.0)
        per = rc.periods(n)
        bs, ps = with_coin(X, n, sel)
        raw[s] = dict(p=b.p_mean_le_zero(n[(n.index >= rc.SEL0) & (n.index < rc.END)], a.draws, rng), sel=per["selection"].get("sharpe", float("nan")),
                      totals={k: per[k].get("total_pct") for k in ("half1", "half2", "test")}, base=(rc.sharpe(bs[sel]), rc.sharpe(bs[test])), with_=(rc.sharpe(ps[sel]), rc.sharpe(ps[test])))
        res["coins"][s] = dict(periods=per, entries=entries(w), active_share=round(float((w != 0).mean()), 3), by_year={int(y): round(rc.sharpe(g), 2) for y, g in n.groupby(n.index.year)},
                               corr_core=round(float(n[sel].corr(base[sel])), 2), corr_core_test=round(float(n[test].corr(base[test])), 2),
                               core_sharpe_sel_test=[round(x, 2) for x in raw[s]["base"]], with_coin_sharpe_sel_test=[round(x, 2) for x in raw[s]["with_"]],
                               with_coin_max_dd_pct=rc.perf(ps[(ps.index >= rc.SEL0) & (ps.index < rc.END)])["max_dd_pct"], core_max_dd_pct=rc.perf(bs[(bs.index >= rc.SEL0) & (bs.index < rc.END)])["max_dd_pct"])
    q = b.bh({s: v["p"] for s, v in raw.items()})
    commit, dirty = ev._git()
    at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    for s, v in raw.items():
        r = res["coins"][s]
        r["p"], r["q"] = round(v["p"], 4), round(q[s], 4)
        r["status"], r["gates"] = decide(v["sel"], v["totals"], v["p"], q[s], v["base"], v["with_"])
        ev.append_ledger(ev.LEDGER, dict(at=at, name=f"F1_OWN_{s}", family=FAMILY, source="crowd_positioning", plan=PLAN, code_sha=ev.hashlib.sha256((ev.inspect.getsource(decide) + s).encode()).hexdigest()[:16], commit=commit,
                                         tool_dirty=dirty, hold=1, posthoc=False, trades=r["entries"], sharpe=r["periods"]["selection"].get("sharpe"), p=r["p"], q=r["q"], dsr=None, status=r["status"], flags=[]))
    allc = pd.DataFrame({s: book(s)[0].reindex(X.index).fillna(0.0) for s in COINS})
    wide = (X.sum(axis=1) + allc.sum(axis=1)) / (len(CORE) + len(COINS))
    wide = wide * (base[sel].std() / wide[sel].std())
    res["all_twelve_equal_weight"] = dict(sharpe_sel_test=[round(rc.sharpe(wide[sel]), 2), round(rc.sharpe(wide[test]), 2)], max_dd_pct=rc.perf(wide[(wide.index >= rc.SEL0) & (wide.index < rc.END)])["max_dd_pct"],
                                          core_sharpe_sel_test=[round(rc.sharpe(base[sel]), 2), round(rc.sharpe(base[test]), 2)], core_max_dd_pct=rc.perf(base[(base.index >= rc.SEL0) & (base.index < rc.END)])["max_dd_pct"])
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print("done", {s: res["coins"][s]["status"] for s in COINS}, flush=True)


if __name__ == "__main__":
    main()
