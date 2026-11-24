"""C3D (spot-perp taker flow divergence, 24 h, 1-day hold) on a causal yearly top-20 alt universe.

Plan: analysis/reports/c3d_wide_20261124/PLAN_c3d_wide.md (commit 9ccff464, before data and results). Rule frozen from
tools/spot_whales_c3.py C3D_SC_N24 / H1: flow = (2 x taker buy quote - quote) / quote of the 1d kline opened d - 1; z = z90 (90 days, min 60,
current day included); d = sign(spot z); spot z * d >= 1 and perp z * d <= -1 -> hold d for one day. Book: equal mean over the universe,
taker 5 bps per side on position changes, real funding, 1 % delist penalty.
Usage: py tools/c3d_wide.py [--no-ledger]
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
import c3d_wide_data as cd  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/c3d_wide_20261124/PLAN_c3d_wide.md"
OUT = ROOT / "analysis/reports/c3d_wide_20261124"
DAY = pd.Timedelta(days=1)
COST, PEN, SEED = 0.0005, 0.01, 20261124
GRID = pd.date_range("2021-09-01", "2026-10-31", freq="D", tz="UTC")


def flow(k):
    """Feature at day d from the kline opened d - 1."""
    f = (2 * k["taker_buy_quote"] - k["quote_volume"]) / k["quote_volume"]
    f.index = f.index + DAY
    return f.reindex(GRID)


def z90(x):
    return (x - x.rolling(90, min_periods=60).mean()) / x.rolling(90, min_periods=60).std()


def rule(zs, zp, ts=1.0, tp=1.0):
    d = np.sign(zs)
    return d.where((zs * d >= ts) & (zp * d <= -tp), 0.0).fillna(0.0)


def funding(sym):
    p = cd.SNAP / f"{sym}_funding.parquet"
    if not p.exists():
        return pd.Series(0.0, index=GRID)
    f = pd.read_parquet(p)["rate"]
    day = (f.index - pd.Timedelta(seconds=1)).floor("D")  # settlement in (d, d + 1] -> hold day d
    return f.groupby(day).sum().reindex(GRID).fillna(0.0)


def coin_net(pos, close, fund, cost=COST):
    """pos indexed by hold day d (decided at d 00:00, held to d + 1); close indexed by kline open day (close at d + 1 00:00)."""
    ret = close / close.shift(1) - 1  # kline opened d: close(d) / close(d - 1)
    pos = pos.reindex(GRID).fillna(0.0)
    missing = (pos != 0) & ret.isna()
    net = pos * ret.fillna(0.0) - (pos - pos.shift(1).fillna(0.0)).abs() * cost - pos * fund - pos.abs() * missing * PEN
    return net


def load():
    man = json.loads((cd.OUT / "manifest.json").read_text(encoding="utf-8"))
    perps = sorted(set(man["union"]) | {f"{b}USDT" for b in cd.REF})
    data = {}
    for s in perps:
        pp, sp = cd.OUT / "perp" / f"{s}.parquet", cd.OUT / "spot" / f"{cd.base(s)}USDT.parquet"
        if not (pp.exists() and sp.exists()):
            continue
        perp, spot = pd.read_parquet(pp), pd.read_parquet(sp)
        data[s] = dict(zs=z90(flow(spot)), zp=z90(flow(perp)), close=perp["close"].reindex(GRID), fund=funding(s))
    member = pd.DataFrame(0.0, index=GRID, columns=sorted(data))
    starts = [pd.Timestamp(d, tz="UTC") for d in cd.DATES] + [GRID[-1] + DAY]
    for i, d in enumerate(cd.DATES):
        for s in man["universes"][d]:
            if s in member:
                member.loc[(GRID >= starts[i]) & (GRID < starts[i + 1]), s] = 1.0
    return data, member, man


def book(data, coins, member=None, ts=1.0, tp=1.0, shift=0, cost=COST, n=None, side=None):
    nets, pos_all = {}, {}
    for s in coins:
        zs = data[s]["zs"]
        if shift:
            zs = pd.Series(np.roll(zs.to_numpy(), shift), index=GRID)
        p = rule(zs, data[s]["zp"], ts, tp)
        if member is not None:
            p = p * member[s]
        if side is not None:
            p = p.where(np.sign(p) == side, 0.0)
        pos_all[s] = p
        nets[s] = coin_net(p, data[s]["close"], data[s]["fund"], cost)
    N = pd.DataFrame(nets)
    return N.sum(axis=1) / (n or len(coins)), N, pd.DataFrame(pos_all)


def win(x):
    return x[(x.index >= rc.SEL0) & (x.index < rc.END)]


def stats(x):
    x = win(x)
    eq = (1 + x).cumprod()
    return dict(sharpe=round(rc.sharpe(x), 2), total_pct=round(float(eq.iloc[-1] - 1) * 100, 1), dd_pct=round(float((eq / eq.cummax() - 1).min()) * 100, 1),
                half1=round(rc.sharpe(x[x.index < rc.HALF]), 2), half2=round(rc.sharpe(x[(x.index >= rc.HALF) & (x.index < rc.SEL1)]), 2),
                test=round(rc.sharpe(x[x.index >= rc.SEL1]), 2), yearly={str(y): round(rc.sharpe(x[x.index.year == y]), 2) for y in range(2022, 2027)})


def sel_sharpe(x):
    x = win(x)
    return rc.sharpe(x[x.index < rc.SEL1])


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    data, member, man = load()
    wide = [s for s in member.columns if cd.base(s) not in cd.REF]
    res = dict(plan=PLAN, universes=man["universes"], coins_loaded=len(data), missing=sorted(set(man["union"]) - set(data)))
    net, N, P = book(data, wide, member, n=20)
    ev = win((P != 0).astype(int).sum(axis=1)).sum()
    contrib = win(N).where(win(P) != 0).stack().dropna() / 20
    res["primary"] = dict(stats=stats(net), events=int(ev), hit=round(float((contrib > 0).mean()), 3), bps_per_event=round(float(contrib.mean() * 20 * 1e4), 1),
                          events_by_year={str(y): int(v) for y, v in win((P != 0).astype(int).sum(axis=1)).groupby(lambda t: t.year).sum().items()})
    # gate 1
    from research_eval import Ctx, LEDGER, _git, append_ledger, overlay_paired_gain
    ctx = Ctx()
    hold = net.reindex(ctx.sl.index).fillna(0.0)
    ev1 = ctx.evaluate_series("C3D_WIDE20", hold, int(ev))
    res["gate1"] = {k: ev1[k] for k in ("status", "gates", "p") if k in ev1}
    # gate 2: circular shift of the spot feature only
    rng = np.random.default_rng(SEED)
    base_sel = sel_sharpe(net)
    null = [sel_sharpe(book(data, wide, member, shift=int(rng.integers(90, len(GRID) - 90)), n=20)[0]) for _ in range(500)]
    res["gate2"] = dict(sel_sharpe=round(base_sel, 2), shift_p=round(float(np.mean(np.array(null) >= base_sel)), 3), null_median=round(float(np.median(null)), 2))
    # gate 3: plateau
    cells = {f"{ts}_{tp}": round(sel_sharpe(book(data, wide, member, ts, tp, n=20)[0]), 2) for ts in (0.75, 1.0, 1.25) for tp in (0.75, 1.0, 1.25)}
    med = float(np.median(list(cells.values())))
    res["gate3"] = dict(cells=cells, median=round(med, 2), pass_=bool(med > 0 and med >= 0.5 * base_sel))
    # gate 4: concentration
    top5 = contrib.sort_values(ascending=False).head(5)
    total = float(win(net).sum())
    res["gate4"] = dict(simple_total_pct=round(total * 100, 2), top5_pct=round(float(top5.sum()) * 100, 2), after_pct=round((total - float(top5.sum())) * 100, 2),
                        top5=[f"{s} {t.date()}" for t, s in top5.index], pass_=bool(total - float(top5.sum()) > 0))
    # gate 5: independence
    stk = pd.read_csv(ROOT / "analysis/reports/xsm_full_universe_20261122/raw/stack_daily.csv", index_col=0, parse_dates=True)
    if stk.index.tz is None:
        stk.index = stk.index.tz_localize("UTC")
    H = stk["H"].reindex(win(net).index).fillna(0.0)
    F1 = ctx.sl["CROWD_F1"].reindex(win(net).index).fillna(0.0)
    cf, ch = float(win(net).corr(F1)), float(win(net).corr(H))
    res["gate5"] = dict(corr_F1=round(cf, 3), corr_H=round(ch, 3), pass_=bool(abs(cf) <= 0.3 and abs(ch) <= 0.3))
    g1 = res["gate1"]["status"] not in ("RED", "REJECTED")
    res["gate1"]["pass_"] = g1
    ok = g1 and res["gate2"]["shift_p"] <= 0.05 and res["gate3"]["pass_"] and res["gate4"]["pass_"] and res["gate5"]["pass_"]
    res["status"] = "PAPER-IZLEME" if ok else "RED"
    # portfolio (decision only when PAPER-IZLEME)
    x = win(net)
    sel = x.index < rc.SEL1
    lam = float(H[sel].std() / x[sel].std() * 0.5)
    pg = overlay_paired_gain(H, H + lam * x)["sharpe"]
    res["portfolio"] = dict(lambda_=round(lam, 3), H=stats(H), H_plus=stats(H + lam * x), paired=pg,
                            sleeve_candidate=bool(ok and pg["gain"] > 0 and pg["p_gain_le_0"] <= 0.20))
    # descriptive
    allc = list(member.columns)
    mem23 = member.copy()
    for b in cd.REF:
        if f"{b}USDT" in mem23:
            mem23[f"{b}USDT"] = 1.0
    ref = [f"{b}USDT" for b in cd.REF if f"{b}USDT" in data]
    d_ref = book(data, ref)[0]
    old = pd.read_parquet(ROOT / "analysis/reports/audit_20261019/raw/reeval/spot_whales_series.parquet")
    oc = [c for c in old.columns if c == "C3D_flow_N24|H1"]
    res["descriptive"] = dict(
        all23=stats(book(data, allc, mem23, n=23)[0]), ref3=stats(d_ref), cost2x=stats(book(data, wide, member, n=20, cost=2 * COST)[0]),
        long_only=stats(book(data, wide, member, n=20, side=1.0)[0]), short_only=stats(book(data, wide, member, n=20, side=-1.0)[0]),
        per_coin={s: dict(sharpe=round(rc.sharpe(win(N[s])[win(member[s]) > 0]), 2), events=int(win(P[s] != 0).sum())) for s in wide},
        parity_ref3_vs_old_tool=round(float(win(d_ref).corr(old[oc[0]].reindex(win(d_ref).index))), 3) if oc else None)
    OUT.joinpath("raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/c3d_wide.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(dict(C3D_WIDE20=net, C3D_REF3=d_ref)).pipe(win).to_csv(OUT / "raw/c3d_wide_daily.csv")
    if not a.no_ledger:
        commit, dirty = _git()
        append_ledger(LEDGER, dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name="C3D_WIDE20", family="c3d_wide_v1", source="spot_perp_flow",
                                   plan=PLAN, code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=1,
                                   posthoc=False, trades=int(ev), sharpe=res["primary"]["stats"]["sharpe"], p=ev1.get("p"), q=None, dsr=None,
                                   status=res["status"], flags=[]))
    print(json.dumps({k: v for k, v in res.items() if k not in ("universes",)}, indent=1, default=str)[:9000])


if __name__ == "__main__":
    main()
