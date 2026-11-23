"""Re-measure XSM_STOP50 / XSM_CHAND_4S with 1m stop fills (plan analysis/reports/xsm_stops_20261123/PLAN_xsm_stops.md, commit 93eda4f4).

Rules come unchanged from tools/smart_stops_study.py; only the fill price of a triggered stop changes:
first 1m bar crossing the level; long: a = min(level, open), fill = a - 0.5 x max(0, a - low) (bound: low); short symmetric. No 5 bps STOP_SLIP.
Usage: py tools/xsm_stops_minute.py [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import binance_alts_study as bas  # noqa: E402
import gaps_run as gr  # noqa: E402
import hourly_klines_download as hk  # noqa: E402
import nl_stops_data as nsd  # noqa: E402
import research_core as rc  # noqa: E402
import smart_stops_study as ss  # noqa: E402
import xsm_full_universe as xfu  # noqa: E402

PLAN = "analysis/reports/xsm_stops_20261123/PLAN_xsm_stops.md"
OUT = ROOT / "analysis/reports/xsm_stops_20261123"
DATA = ROOT / "data/snapshots/xsm_stops_20261123"
DAY = pd.Timedelta(days=1)
STATE = dict(mode="daily", symof={}, triggers=set(), extra=[], fallback=0)


def minute(sym, t, cache={}):  # noqa: B006
    k = (sym, t)
    if k not in cache:
        f = DATA / f"{sym}_{t.date()}.parquet"
        cache[k] = pd.read_parquet(f) if f.exists() else None
    return cache[k]


def minute_fill(m, side, lvl, mode):
    """First 1m bar crossing the stop; returns the fill or None if no bar crosses."""
    if side > 0:
        hit = m[m["low"] <= lvl]
        if hit.empty:
            return None
        o, x = float(hit["open"].iloc[0]), float(hit["low"].iloc[0])
        a = min(lvl, o)
        return x if mode == "bound" else a - 0.5 * max(0.0, a - x)
    hit = m[m["high"] >= lvl]
    if hit.empty:
        return None
    o, x = float(hit["open"].iloc[0]), float(hit["high"].iloc[0])
    a = max(lvl, o)
    return x if mode == "bound" else a + 0.5 * max(0.0, x - a)


def leg(ks, fd_s, d0, horizon, side, sigma_c, mult_sigma, fixed_stop, cap_stop=0.50, hedge=None, fh=None,
        entry_cost=bas.TAKER_SIDE, exit_cost=bas.TAKER_SIDE, stop_slip=ss.STOP_SLIP, delist_pen=bas.DELIST_PENALTY):
    """Copy of smart_stops_study.simulate_leg_chandelier with a minute-fill hook on the trigger day (XSM legs have no hedge)."""
    if d0 not in ks.index:
        return None, "missing"
    entry = float(ks.at[d0, "open"])
    if not np.isfinite(entry) or entry <= 0:
        return None, "missing"
    if mult_sigma is not None:
        dist, trailing = min(cap_stop, mult_sigma * sigma_c), True
    elif fixed_stop is not None:
        dist, trailing = fixed_stop, False
    else:
        dist, trailing = None, False
    stop_lvl = (entry * (1.0 - dist) if side > 0 else entry * (1.0 + dist)) if dist is not None else None
    best_close, pc, rows, how = entry, entry, {}, "time"
    sym = STATE["symof"].get(id(ks))
    for i in range(horizon):
        t = d0 + i * DAY
        if t not in ks.index:
            how = "delist"
            if rows:
                rows[max(rows)] -= delist_pen
            break
        o, h, lo, c = (float(ks.at[t, k]) for k in ("open", "high", "low", "close"))
        hit, px, slip = False, c, 0.0
        if stop_lvl is not None:
            if side > 0:
                hit = (i > 0 and o <= stop_lvl) or lo <= stop_lvl
                if hit:
                    px = min(o, stop_lvl) if (i > 0 and o <= stop_lvl) else stop_lvl
            else:
                hit = (i > 0 and o >= stop_lvl) or h >= stop_lvl
                if hit:
                    px = max(o, stop_lvl) if (i > 0 and o >= stop_lvl) else stop_lvl
            if hit:
                slip = stop_slip
                if STATE["mode"] == "collect":
                    STATE["triggers"].add((sym, t))
                elif STATE["mode"] in ("mid", "bound"):
                    m = minute(sym, t)
                    f = minute_fill(m, side, stop_lvl, STATE["mode"]) if m is not None else None
                    if f is None:
                        STATE["fallback"] += 1
                    else:
                        STATE["extra"].append(side * (px - f) / px * 1e4)
                        px, slip = f, 0.0
        day_net = side * (px / pc - 1.0) - side * float(fd_s.get(t, 0.0))
        if i == 0:
            day_net -= entry_cost
        if hit:
            day_net -= exit_cost + slip
            rows[t] = day_net
            how = "trail_stop" if trailing and ((side > 0 and stop_lvl > entry * (1.0 - dist)) or (side < 0 and stop_lvl < entry * (1.0 + dist))) else "stop"
            break
        rows[t] = day_net
        pc = c
        if trailing and dist is not None:
            if side > 0 and c > best_close:
                best_close = c
                stop_lvl = max(stop_lvl, best_close * (1.0 - dist))
            elif side < 0 and c < best_close:
                best_close = c
                stop_lvl = min(stop_lvl, best_close * (1.0 + dist))
    if not rows:
        return None, "missing"
    if how == "time":
        rows[max(rows)] -= exit_cost
    return pd.Series(rows), how


def download(triggers):
    DATA.mkdir(parents=True, exist_ok=True)

    def one(job):
        s, t = job
        f = DATA / f"{s}_{t.date()}.parquet"
        if f.exists():
            return True
        b = hk.get(f"{nsd.DIRECT}/data/futures/um/daily/klines/{s}/1m/{s}-1m-{t.date()}.zip")
        if not b:
            return False
        nsd.parse(b).to_parquet(f)
        return True

    with ThreadPoolExecutor(32) as ex:
        ok = list(ex.map(one, sorted(triggers)))
    man = dict(created_utc=pd.Timestamp.now(tz="UTC").isoformat(), source=nsd.DIRECT, plan=PLAN, jobs=len(ok),
               missing=[[s, str(t.date())] for (s, t), o in zip(sorted(triggers), ok) if not o],
               sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob("*.parquet"))})
    (DATA / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def describe(x):
    x = x.fillna(0.0)
    s = gr.stats(x)
    mo = x.resample("ME").apply(lambda r: (1 + r).prod() - 1)
    s.update(worst_day_pct=round(float(x.min() * 100), 1), worst_month_pct=round(float(mo.min() * 100), 1),
             last3m_sharpe=round(rc.sharpe(x[x.index >= rc.L3]), 2),
             yearly_sharpe={str(y): round(rc.sharpe(x[x.index.year == y]), 2) for y in sorted(set(x.index.year))})
    return s


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    from research_eval import LEDGER, _git, append_ledger, overlay_paired_gain
    ss.simulate_leg_chandelier = leg
    days = pd.date_range(rc.SEL0, rc.END - DAY, freq="D", tz="UTC")
    K, F = ss.nls.load()
    STATE["symof"] = {id(v): k for k, v in K.items()}
    FD = {s: ss.nls.daily_funding(r) for s, r in F.items()}
    panel = xfu.load_panel()
    elig = bas.eligible_mask(panel["close"], panel["qvol"], min_vol=bas.MIN_MED_VOL_USD)
    w = bas.build_xs_momentum_weights(panel["close"], elig, "7D", k=4, rebal_weekday=6)
    sig30 = panel["close"].pct_change(fill_method=None).rolling(30, min_periods=20).std()
    run = lambda md: ss.simulate_xsm_variant(K, FD, w, sig30, days, md)  # noqa: E731
    STATE["mode"] = "collect"
    series = {"NOSTOP": run("NOSTOP")[0], "STOP50_DAILY": run("STOP50")[0], "CHAND_4S_DAILY": run("CHAND_4S")[0]}
    man = download(STATE["triggers"])
    res = dict(plan=PLAN, triggers=len(STATE["triggers"]), minute_missing=len(man["missing"]))
    for mode in ("mid", "bound"):
        for md in ("STOP50", "CHAND_4S"):
            STATE.update(mode=mode, extra=[], fallback=0)
            key = f"{md}_{'M1' if mode == 'mid' else 'M1_BOUND'}"
            series[key], counts = run(md)
            ex = np.asarray(STATE["extra"])
            res[key] = dict(counts=counts, fallback=STATE["fallback"], extra_slip_bps=dict(mean=round(float(ex.mean()), 1),
                            median=round(float(np.median(ex)), 1), p90=round(float(np.percentile(ex, 90)), 1)) if len(ex) else None)
    for k, x in series.items():
        res.setdefault(k, {})["summary"] = describe(x)
    ns, s50, c4 = series["NOSTOP"], series["STOP50_M1"], series["CHAND_4S_M1"]
    pg_c4 = overlay_paired_gain(s50, c4)["sharpe"]
    res["paired"] = dict(STOP50_M1_vs_NOSTOP=overlay_paired_gain(ns, s50)["sharpe"], CHAND_4S_M1_vs_STOP50_M1=pg_c4,
                         CHAND_4S_M1_BOUND_vs_STOP50_M1_BOUND=overlay_paired_gain(series["STOP50_M1_BOUND"], series["CHAND_4S_M1_BOUND"])["sharpe"])
    sn, s5 = res["NOSTOP"]["summary"], res["STOP50_M1"]["summary"]
    res["decision"] = dict(
        STOP50_risk_rule=bool(s5["sharpe"] >= sn["sharpe"] - 0.05 and s5["worst_day_pct"] >= sn["worst_day_pct"] + 10),
        CHAND_4S_shadow=bool(pg_c4["gain"] > 0 and pg_c4["p_gain_le_0"] <= 0.20))
    stk = pd.read_csv(ROOT / "analysis/reports/xsm_full_universe_20261122/raw/stack_daily.csv", index_col=0, parse_dates=True)
    G = stk["G"].reindex(days).fillna(0.0) if stk.index.tz is not None else stk["G"].tz_localize("UTC").reindex(days).fillna(0.0)
    res["G_plus_half"] = {k: describe(G + 0.5 * series[k]) for k in ("NOSTOP", "STOP50_M1", "CHAND_4S_M1")}
    OUT.joinpath("raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/xsm_stops.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(series).to_csv(OUT / "raw/xsm_stops_daily.csv")
    if not a.no_ledger:
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for n, st in (("XSM_STOP50_M1", "RISK_RULE" if res["decision"]["STOP50_risk_rule"] else "RED"),
                      ("XSM_CHAND_4S_M1", "SHADOW" if res["decision"]["CHAND_4S_shadow"] else "RED")):
            k = n[4:]
            append_ledger(LEDGER, dict(at=at, name=n, family="xsm_stops_m1_v1", source="stop_fill_remeasure", plan=PLAN, code_sha=sha + n, commit=commit,
                                       tool_dirty=dirty, hold=7, posthoc=True, trades=None, sharpe=res[k]["summary"]["sharpe"], p=None, q=None, dsr=None,
                                       status=st, flags=["DATA_SEEN", "REMEASURE_FILLS"]))
    print(json.dumps({k: v for k, v in res.items() if k not in ("G_plus_half",)}, indent=1, default=str)[:6000])
    print("G+0.5X", json.dumps(res["G_plus_half"], default=str)[:1500])


if __name__ == "__main__":
    main()
