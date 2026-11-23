"""NL_D10_H28 stop designs (plan analysis/reports/nl_stops_20261123/PLAN_nl_stops.md, commit 966894b3).

REF_LAST_150 (last-price stop at entry x 1.5), S1_NO_STOP, S2_MARK_150 (mark-price trigger), S3_CLOSE_TWAP (1h close trigger, exit on the
next hour's first-15-minute TWAP), S4_STAGED (half at x 1.5, half at x 2.0). Common stop-market fill: a + 0.5 x (minute high - a),
a = max(level, minute open); the 'high' bound fills at the minute high. Fixed quantity per event; same events, costs and control as NL_D10_H28.
Usage: py tools/nl_stops_study.py [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gaps_run as gr  # noqa: E402
import gaps_study as gs  # noqa: E402
import new_listing_fixedqty as nfq  # noqa: E402
import research_core as rc  # noqa: E402

nl = gs.nl
DATA = ROOT / "data/snapshots/nl_stops_20261123"
OUT = ROOT / "analysis/reports/nl_stops_20261123"
PLAN = "analysis/reports/nl_stops_20261123/PLAN_nl_stops.md"
DAY, H = pd.Timedelta(days=1), 28
DESIGNS = ("REF_LAST_150", "S1_NO_STOP", "S2_MARK_150", "S3_CLOSE_TWAP", "S4_STAGED")


def load(sub, name, cache={}):  # noqa: B006
    k = (sub, name)
    if k not in cache:
        f = DATA / sub / f"{name}.parquet"
        cache[k] = pd.read_parquet(f) if f.exists() else None
    return cache[k]


def fill_price(level, o, h, mode):
    a = max(level, o)
    return max(a, h) if mode == "high" else a + 0.5 * max(0.0, h - a)


def day_exits(design, sym, t, entry, rem, mode, pending):
    """Exits during day t as a list of (timestamp, fraction, coin fill). rem = {level: fraction} still open. pending = S3 exit due next hour."""
    out = []
    ml, mm = load("m1_last", f"{sym}_{t.date()}"), load("m1_mark", f"{sym}_{t.date()}")
    if design == "S3_CLOSE_TWAP":
        if pending is not None:
            m = ml if ml is not None else None
            if m is not None:
                w = m[(m.index >= pending) & (m.index < pending + pd.Timedelta(minutes=15))]
                if len(w):
                    return [(w.index[-1], None, sum(rem.values()), float(w["close"].mean()))], None
            return None, pending  # no minute data: cannot exit (counted as missing)
        h1 = load("h1_last", sym)
        hh = h1[(h1.index >= t) & (h1.index < t + DAY)] if h1 is not None else None
        if hh is None or hh.empty:
            return [], None
        hit = hh[hh["close"] >= entry * 1.5]
        if hit.empty:
            return [], None
        start = hit.index[0] + pd.Timedelta(hours=1)  # exit in the next hour
        if start < t + DAY and ml is not None:
            w = ml[(ml.index >= start) & (ml.index < start + pd.Timedelta(minutes=15))]
            if len(w):
                return [(w.index[-1], None, sum(rem.values()), float(w["close"].mean()))], None
        return [], start  # next day (or missing minute data)
    if ml is None:
        return None, None
    trig = mm if design == "S2_MARK_150" else ml
    if trig is None:
        return None, None
    for lvl in sorted(rem):
        L = entry * lvl
        hit = trig[trig["high"] >= L]
        if hit.empty:
            continue
        ts = hit.index[0]
        o, h = (float(ml.at[ts, "open"]), float(ml.at[ts, "high"])) if ts in ml.index else (L, L)
        out.append((ts, lvl, rem[lvl], fill_price(L, o, h, mode)))
    return out, None


def simulate(design, sym, E, coin_d, btc_d, fc, fb, mode="mid"):
    """Fixed-quantity unit short coin / long BTC from E 00:00 for H days. Returns pnl series, how, and a 'missing' flag."""
    entry, b0 = coin_d["open"].get(E), btc_d["open"].get(E)
    if entry is None or b0 is None:
        return None
    levels = {"REF_LAST_150": {1.5: 1.0}, "S2_MARK_150": {1.5: 1.0}, "S3_CLOSE_TWAP": {1.5: 1.0}, "S4_STAGED": {1.5: 0.5, 2.0: 0.5},
              "S1_NO_STOP": {}}[design]
    rem, pc, pb, rows, how, missing, pending = dict(levels), entry, b0, {}, "time", False, None
    for i in range(H):
        t = E + i * DAY
        if t not in coin_d.index:
            how = "delist"
            break
        frac = sum(rem.values()) if design != "S1_NO_STOP" else 1.0
        c, cb = float(coin_d.at[t, "close"]), float(btc_d["close"].get(t, pb))
        hi = float(coin_d.at[t, "high"])
        need = design != "S1_NO_STOP" and (hi >= entry * min(rem) if rem else False) or pending is not None
        if design == "S2_MARK_150" and rem:
            hm = load("h1_mark", sym)
            need = hm is not None and bool((hm[(hm.index >= t) & (hm.index < t + DAY)]["high"] >= entry * 1.5).any())
        if design == "S3_CLOSE_TWAP" and rem:
            hl = load("h1_last", sym)
            need = pending is not None or (hl is not None and bool((hl[(hl.index >= t) & (hl.index < t + DAY)]["close"] >= entry * 1.5).any()))
        exits = []
        if need:
            ex, pending = day_exits(design, sym, t, entry, rem, mode, pending)
            if ex is None:  # minute data missing: fall back to the daily model for this day
                missing = True
                ex = [(t + DAY - pd.Timedelta(minutes=1), lv, f, max(entry * lv, float(coin_d.at[t, "open"]) if i else entry * lv))
                      for lv, f in rem.items() if hi >= entry * lv]
                pending = None
            exits = ex
        pnl, p_c, p_b, fr = 0.0, pc, pb, frac
        bm = load("m1_last", f"BTCUSDT_{t.date()}")
        for ts, lv, f, px in sorted(exits, key=lambda x: x[0]):
            bt = float(bm["close"].get(ts, cb)) if bm is not None else cb
            pnl += f * (-(px - p_c) / entry + (bt - p_b) / b0)
            fr -= f
            if lv is None:
                rem.clear()
            else:
                rem.pop(lv, None)
        pnl += fr * (-(c - p_c) / entry + (cb - p_b) / b0) if fr > 1e-12 else 0.0
        pnl += frac * (fc.get(t, 0.0) * pc / entry - fb.get(t, 0.0) * pb / b0)
        rows[t] = pnl
        pc, pb = c, cb
        if design != "S1_NO_STOP" and fr <= 1e-12:
            how = "stop"
            break
    return dict(pnl=pd.Series(rows), how=how, missing=missing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    from research_eval import LEDGER, Ctx, _git, append_ledger, overlay_paired_gain
    K, F, ev, rows, positions, _ = gs.nl_positions()
    FD = {s: nl.daily_funding(r) for s, r in F.items()}
    days = pd.date_range(rc.SEL0, rc.END - DAY, freq="D")
    ctx = Ctx()
    # S1 control: the same seasoned-alt control with no stop (daily data)
    nl.position = partial(nfq.position_fixed, stop=1e9)
    rows_s1, _, _ = nl.run_variant(K, F, ev, 10, 28, np.random.default_rng(nl.SEED))
    ctrl_s1 = {r["symbol"]: r["control_bps"] for r in rows_s1}
    res, nets = {}, {}
    for mode in ("mid", "high"):
        for d in DESIGNS:
            if mode == "high" and d == "S1_NO_STOP":
                continue
            pos = [simulate(d, r["symbol"], pd.Timestamp(r["entry"], tz="UTC"), K[r["symbol"]], K["BTCUSDT"], FD.get(r["symbol"], {}), FD["BTCUSDT"], mode)
                   for r in rows]
            net, _ = gr.nl_book_with_costs(pos, days, [nl.COIN_SIDE] * len(pos))
            key = d if mode == "mid" else d + "_HIGH"
            nets[key] = net
            ctrl = [ctrl_s1.get(r["symbol"]) if d == "S1_NO_STOP" else r["control_bps"] for r in rows]
            diff = np.asarray([nl.unit_net(p) * 1e4 - c if c is not None and c == c else np.nan for p, c in zip(pos, ctrl)])
            ok = np.isfinite(diff)
            ev_bps = np.asarray([nl.unit_net(p) * 1e4 for p in pos])
            if mode == "mid":
                e = ctx.evaluate_series("NL_" + d, net, trades=len(rows))
                p_, per = e["p"], e["periods"]
            else:
                p_, per = None, gr.stats(net)
            res[key] = dict(stats=gr.stats(net), p=p_, periods=per, exits=pd.Series([p["how"] for p in pos]).value_counts().to_dict(),
                            minute_missing=int(sum(p["missing"] for p in pos)), worst_event_bps=round(float(ev_bps.min()), 1),
                            p5_event_bps=round(float(np.percentile(ev_bps, 5)), 1), mean_event_bps=round(float(ev_bps.mean()), 1),
                            control_diff_bps=round(float(diff[ok].mean()), 1),
                            control_p=nl.month_block_p(diff[ok], np.asarray([r["entry"][:7] for r in rows])[ok]),
                            worst10=sorted(zip(ev_bps.round(0).tolist(), [r["symbol"] for r in rows]))[:10])
    fam = [d for d in DESIGNS if d != "REF_LAST_150"]
    q = dict(zip(fam, nl.bh([res[d]["p"] for d in fam])))
    G = pd.read_csv(ROOT / "analysis/reports/xsm_full_universe_20261122/raw/stack_daily.csv", index_col=0, parse_dates=True)
    X = G["XSM"].reindex(days).fillna(0.0)
    G = G["G"].reindex(days).fillna(0.0)
    ref = nets["REF_LAST_150"]
    for d in fam:
        r = res[d]
        pg = overlay_paired_gain(ref, nets[d])["sharpe"]
        r.update(q=round(float(q[d]), 4), paired_vs_ref=pg, trio=gr.stats(G + 0.5 * X + 0.3 * nets[d]))
        base_ok = r["p"] <= 0.10 and q[d] <= 0.20 and min(r["periods"].values()) >= 0 and r["control_p"] <= 0.10
        better = pg["p_gain_le_0"] <= 0.10 or (r["worst_event_bps"] > res["REF_LAST_150"]["worst_event_bps"]
                                               and r["stats"]["sharpe"] >= 0.9 * res["REF_LAST_150"]["stats"]["sharpe"])
        r["status"] = "PAPER-IZLEME" if base_ok and better else "RED"
    res["REF_LAST_150"]["trio"] = gr.stats(G + 0.5 * X + 0.3 * ref)
    passing = [d for d in fam if res[d]["status"] == "PAPER-IZLEME"]
    res["selected"] = max(passing, key=lambda d: res[d]["stats"]["sharpe"]) if passing else None
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/nl_stops.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(nets).to_csv(OUT / "raw/nl_stops_daily.csv")
    if not a.no_ledger:
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for d in DESIGNS:
            r = res[d]
            append_ledger(LEDGER, dict(at=at, name="NL_" + d, family="nl_stop_v1", source="stop_execution", plan=PLAN, code_sha=sha + d, commit=commit,
                                       tool_dirty=dirty, hold=H, posthoc=True, trades=len(rows), sharpe=r["stats"]["sharpe"], p=r["p"], q=r.get("q"),
                                       dsr=None, status=r.get("status", "REFERENCE"), flags=["DATA_SEEN", "CONTROL_P=%.3f" % r["control_p"]]))
    for k, v in res.items():
        print(k, json.dumps(v, default=str)[:600])


if __name__ == "__main__":
    main()
