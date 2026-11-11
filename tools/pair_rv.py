"""Pair relative value: ratio mean reversion and ratio trend (plan analysis/reports/pair_rv_20261111/PLAN_pair_rv.md).
Usage: python tools/pair_rv.py OUT_DIR [--reps 2000]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import big_move_study as b  # noqa: E402
import cell_dn_lv_alts as a  # noqa: E402

CORE_PAIRS = (("ETH", "BTC"), ("SOL", "BTC"), ("SOL", "ETH"))
ALT_PAIRS = tuple((s, "BTC") for s in a.ALTS)
SIDE_COST, STRESS_COST = 0.0005, 0.0010
WIN, Z_IN, MAX_HOLD, TREND_HOLD = 30, 2.0, 10, 7
MIN_TRADES, P_MAX, Q_MAX = 30, 0.10, 0.20
FAMILY = "pair_rv_v1"
PLAN = "analysis/reports/pair_rv_20261111/PLAN_pair_rv.md"


# ------------------------------------------------------------------ pure parts
def ratio_features(ca, cb):
    """Daily log ratio, its 30-day z-score, the ratio return's 30-day std and the 30-day trend score; all known at the close of the day."""
    lr = np.log(ca / cb)
    z = (lr - lr.rolling(WIN, min_periods=WIN).mean()) / lr.rolling(WIN, min_periods=WIN).std()
    sig = lr.diff().rolling(WIN, min_periods=20).std()
    trend = (lr - lr.shift(WIN)) / (sig * math.sqrt(WIN))
    return pd.DataFrame(dict(lr=lr, z=z, sig=sig, trend=trend))


def revert_trades(f, max_hold=MAX_HOLD, z_in=Z_IN):
    """(entry index, exit index, side) for ratio mean reversion. Side +1 = ratio long. Exit when z crosses zero or after max_hold days."""
    z = f["z"].to_numpy()
    out, i, n = [], 0, len(z)
    while i < n:
        if np.isfinite(z[i]) and abs(z[i]) >= z_in:
            side = -np.sign(z[i])
            j = i + 1
            while j < n and j - i < max_hold and not (np.isfinite(z[j]) and np.sign(z[j]) == side):
                j += 1
            if j >= n:
                break
            out.append((i, j, float(side)))
            i = j + 1
        else:
            i += 1
    return out


def trend_trades(f, hold=TREND_HOLD):
    tr = f["trend"].to_numpy()
    out, i, n = [], 0, len(tr)
    while i < n - hold:
        if np.isfinite(tr[i]) and abs(tr[i]) >= 1.0:
            out.append((i, i + hold, float(np.sign(tr[i]))))
            i += hold + 1
        else:
            i += 1
    return out


def trade_net(lr, i, j, side, side_cost=SIDE_COST):
    """Ratio log-return approximated as the dollar-neutral pair return, minus both legs in and out."""
    return side * (lr[j] - lr[i]) - 4 * side_cost


def daily_weights(n, trades, size, coin_weight):
    """Per-day target of the ratio position (+ = A long, B short) held from entry day to the day before exit."""
    w = np.zeros(n)
    for i, j, side in trades:
        w[i:j] = side * size[i] * coin_weight
    return w


def decide(n, mean_net, p, q, p_random, period_means, mean_stress, group_means):
    gates = dict(min_trades=n >= MIN_TRADES, positive_and_significant=mean_net > 0 and p <= P_MAX and q <= Q_MAX, random_control=p_random <= P_MAX,
                 periods_nonnegative=all(v is not None and v >= 0 for v in period_means.values()), cost_stress=mean_stress > 0, groups_nonnegative=all(v is not None and v >= 0 for v in group_means.values()))
    return ("PAPER-IZLEME" if all(gates.values()) else "RED"), gates


# ------------------------------------------------------------------ study
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=2000)
    o = ap.parse_args()
    from scipy.stats import norm
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    import research_core as rc
    import research_eval as ev
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{FAMILY}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    rc.use_costs("REAL_USDT_BNB")
    L = rc.lab()
    days = L.days
    rng = np.random.default_rng(20261111)
    pairs = CORE_PAIRS + ALT_PAIRS
    cw = 1 / len(pairs)
    close = {s: L.fr[s]["close"].reindex(days) for s in {x for p in pairs for x in p}}
    F = {p: ratio_features(close[p[0]], close[p[1]]) for p in pairs}
    sl = rc.sleeves()
    res, raw = dict(schema_version="pair_rv_v1", side_cost=SIDE_COST, pairs=[f"{x}/{y}" for x, y in pairs], rules={}), {}
    for name, gen in dict(PAIR_REVERT=revert_trades, PAIR_TREND=trend_trades).items():
        rows, W = [], {s: np.zeros(len(days)) for s in close}
        for p in pairs:
            f = F[p]
            lr = f["lr"].to_numpy()
            size = (0.20 / (f["sig"] * math.sqrt(365))).clip(upper=2.0).fillna(0.0).to_numpy()
            tr = [(i, j, s_) for i, j, s_ in gen(f) if rc.SEL0 <= days[i] < rc.END and np.isfinite(lr[i]) and np.isfinite(lr[j])]
            for i, j, s_ in tr:
                rows.append(dict(pair=f"{p[0]}/{p[1]}", core=p in CORE_PAIRS, t=days[i], i=i, j=j, hold=j - i, side=s_, gross=s_ * (lr[j] - lr[i]), net=trade_net(lr, i, j, s_)))
            w = daily_weights(len(days), tr, size, cw)
            W[p[0]] += w / 2
            W[p[1]] -= w / 2
        T = pd.DataFrame(rows)
        t_stat, clusters = a.clustered_t(T["net"], T["t"])
        # random control: same pair, month, side and hold length
        pools = {}
        for p in pairs:
            lr = F[p]["lr"].to_numpy()
            ok = (days >= rc.SEL0) & (days < rc.END) & np.isfinite(lr)
            ix = pd.Series(np.flatnonzero(ok), index=days[ok])
            pools[f"{p[0]}/{p[1]}"] = (lr, {m: g.to_numpy() for m, g in ix.groupby(ix.index.tz_convert(None).to_period("M"))})
        sims = np.zeros((o.reps, len(T)))
        for k, q in enumerate(T.itertuples()):
            lr, pm = pools[q.pair]
            pool = pm[q.t.tz_convert(None).to_period("M")]
            pool = pool[pool + q.hold < len(lr)]
            ix = pool[rng.integers(len(pool), size=o.reps)]
            sims[:, k] = q.side * (lr[ix + q.hold] - lr[ix]) - 4 * SIDE_COST
        sims = np.nanmean(sims, axis=1)
        masks = dict(half1=T["t"] < rc.HALF, half2=(T["t"] >= rc.HALF) & (T["t"] < rc.SEL1), test=T["t"] >= rc.SEL1)
        mean = lambda m: float(T.loc[m, "net"].mean()) if m.any() else None  # noqa: E731
        groups = dict(CORE=T["core"], ALTS=~T["core"])
        old, ce.TAKER = ce.TAKER, SIDE_COST
        try:
            parts = []
            for s, w in W.items():
                n_, _, _ = ce.coin_book(L.fr[s], pd.Series(w, index=days), pd.Series(1.0, index=days), "taker", None)
                x = s20.win(n_, sr.START, sr.END)
                parts.append(x[(x.index >= rc.SEL0) & (x.index < rc.END)])
        finally:
            ce.TAKER = old
        net = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        mk = pd.concat([L.fr[s]["close"].reindex(days).pct_change(fill_method=None) for s in ("BTC", "ETH", "SOL")], axis=1).mean(axis=1).shift(-1).reindex(net.index).fillna(0.0)
        srt = np.sort(T["net"].to_numpy())[::-1]
        raw[name] = dict(T=T, net=net, p=float(1 - norm.cdf(t_stat)) if np.isfinite(t_stat) else 1.0, p_random=float(np.mean(sims >= T["net"].mean())), periods={k: mean(m) for k, m in masks.items()}, groups={k: mean(m) for k, m in groups.items()}, stress=float((T["gross"] - 4 * STRESS_COST).mean()))
        res["rules"][name] = dict(trades=len(T), entry_weeks=clusters, mean_hold_days=round(float(T["hold"].mean()), 1), by_group={k: dict(trades=int(m.sum()), mean_net_bps=round(mean(m) * 1e4, 1) if mean(m) is not None else None) for k, m in groups.items()},
                                  by_pair_mean_net_bps={k: round(float(v) * 1e4, 1) for k, v in T.groupby("pair")["net"].mean().items()}, mean_net_bps=round(float(T["net"].mean()) * 1e4, 1), median_net_bps=round(float(T["net"].median()) * 1e4, 1), win=round(float((T["net"] > 0).mean()), 3),
                                  t_weekly=round(t_stat, 2), p_weekly_one_sided=round(raw[name]["p"], 4), random_mean_net_bps=round(float(sims.mean()) * 1e4, 1), random_p=round(raw[name]["p_random"], 4),
                                  period_mean_net_bps={k: (round(v * 1e4, 1) if v is not None else None) for k, v in raw[name]["periods"].items()}, period_trades={k: int(m.sum()) for k, m in masks.items()}, stress_mean_net_bps=round(raw[name]["stress"] * 1e4, 1),
                                  drop_best={str(k): round(float(srt[k:].mean()) * 1e4, 1) for k in (5, 10, 20) if k < len(srt)}, by_year_mean_net_bps={int(y): round(float(v) * 1e4, 1) for y, v in T.groupby(T["t"].dt.year)["net"].mean().items()},
                                  daily=dict(perf=rc.perf(net), periods={k: v["sharpe"] for k, v in rc.periods(net).items()}, skew=round(float(net.skew()), 2), market_beta=round(float(np.polyfit(mk.to_numpy(), net.to_numpy(), 1)[0]), 3), contribution=rc.contribution(net.reindex(sl.index).fillna(0.0), sl)))
    q = b.bh({k: v["p"] for k, v in raw.items()})
    commit, dirty = ev._git()
    at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    for k, v in raw.items():
        r = res["rules"][k]
        r["q"] = round(q[k], 4)
        r["status"], r["gates"] = decide(r["trades"], float(v["T"]["net"].mean()), v["p"], q[k], v["p_random"], v["periods"], v["stress"], v["groups"])
        src = ev.inspect.getsource(revert_trades if k == "PAIR_REVERT" else trend_trades)
        ev.append_ledger(ev.LEDGER, dict(at=at, name=k, family=FAMILY, source="pair_relative_value", plan=PLAN, code_sha=ev.hashlib.sha256(src.encode()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=None, posthoc=False, trades=r["trades"], sharpe=r["daily"]["perf"]["sharpe"], p=round(v["p"], 4), q=r["q"], dsr=None, status=r["status"], flags=[]))
        v["T"].to_csv(out / f"{k}_trades.csv", index=False)
    pd.DataFrame({k: v["net"] for k, v in raw.items()}).to_parquet(out / f"{FAMILY}_daily_net.parquet")
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
