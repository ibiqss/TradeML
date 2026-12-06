"""NL_D10_H28 deep cumulative profit-taking & small-capital (ETH/SOL) hedge study.

Plan: analysis/reports/nl_quant_exits_20261206/PLAN_nl_quant_exits.md (commit 75954b5a).
6 fixed pre-registered rules across 2 families (STOP50 kept on every leg; stop-first tie-break):
  Family 1 (nl_deep_tp_v1, m=4):     NL_TP40, NL_TP45, NL_TP50, NL_PARTIAL50_35
  Family 2 (nl_small_hedge_v1, m=2): NL_HEDGE_ETH, NL_HEDGE_SOL
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_profit_taking as pt  # noqa: E402
import new_listing_study as nls  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/nl_quant_exits_20261206/PLAN_nl_quant_exits.md"
OUT = ROOT / "analysis/reports/nl_quant_exits_20261206"
SNAP_NL = nls.SNAP
SNAP_MAJ = ROOT / "data/snapshots/refresh_20261014"
DAY = pd.Timedelta(days=1)

COIN_SIDE = nls.COIN_SIDE      # 15 bps coin taker/slippage
HEDGE_SIDE = nls.BTC_SIDE      # 5 bps major hedge taker
MAKER_TP = pt.MAKER_SIDE       # 1.8 bps resting LIMIT reduceOnly TP on coin
DELIST_PEN = nls.DELIST_PEN    # 100 bps delist penalty
SLOT = nls.SLOT                # 0.10 per active slot
D_DELAY, H_DAYS = 10, 28
SEED = 20261206
BOOT = 2000

RULES = (
    ("NL_TP40",         "nl_deep_tp_v1",     dict(hedge="BTCUSDT", tp_drop=0.40, tp_frac=1.0)),
    ("NL_TP45",         "nl_deep_tp_v1",     dict(hedge="BTCUSDT", tp_drop=0.45, tp_frac=1.0)),
    ("NL_TP50",         "nl_deep_tp_v1",     dict(hedge="BTCUSDT", tp_drop=0.50, tp_frac=1.0)),
    ("NL_PARTIAL50_35", "nl_deep_tp_v1",     dict(hedge="BTCUSDT", tp_drop=0.35, tp_frac=0.5)),
    ("NL_HEDGE_ETH",    "nl_small_hedge_v1", dict(hedge="ETHUSDT", tp_drop=None, tp_frac=1.0)),
    ("NL_HEDGE_SOL",    "nl_small_hedge_v1", dict(hedge="SOLUSDT", tp_drop=None, tp_frac=1.0)),
)


def load_data(snap_nl=SNAP_NL, snap_maj=SNAP_MAJ):
    """Load listings snapshot + ETHUSDT/SOLUSDT 1d (resampled from 1h) & funding from refresh_20261014."""
    K, F = nls.load(snap_nl)
    for sym in ("ETHUSDT", "SOLUSDT"):
        if sym not in K:
            kp = snap_maj / "historical" / f"{sym}_1h.parquet"
            if kp.exists():
                h1 = pd.read_parquet(kp)
                ts = pd.to_datetime(h1["timestamp"], utc=True)
                h1 = h1.assign(_t=ts).set_index("_t").sort_index()
                d1 = h1.resample("1D").agg(
                    open=("open", "first"),
                    high=("high", "max"),
                    low=("low", "min"),
                    close=("close", "last"),
                    quote_volume=("quote_volume", "sum"),
                ).dropna(subset=["open", "close"])
                K[sym] = d1
        if sym not in F:
            fp = snap_maj / "futures_context" / f"{sym}_funding.parquet"
            if fp.exists():
                fdf = pd.read_parquet(fp)
                ts = pd.to_datetime(fdf["timestamp"], utc=True)
                F[sym] = pd.Series(pd.to_numeric(fdf["funding_rate"], errors="coerce").to_numpy(dtype=float), index=ts).dropna().sort_index()
    return K, F


def _to_map(df: pd.DataFrame) -> dict:
    return {t: (float(o), float(hi), float(lo), float(cl))
            for t, o, hi, lo, cl in zip(df.index, df["open"], df["high"], df["low"], df["close"])}


def simulate_position(
    coin: pd.DataFrame | dict,
    hedge: pd.DataFrame | dict,
    fc,
    fh,
    E: pd.Timestamp,
    H: int = H_DAYS,
    stop: float = nls.STOP,
    tp_drop: float | None = None,
    tp_frac: float = 1.0,
):
    """Unit short coin / long hedge from E 00:00 with STOP50 + optional deep cumulative TP (stop-first tie-break)."""
    cm = coin if isinstance(coin, dict) else _to_map(coin)
    hm = hedge if isinstance(hedge, dict) else _to_map(hedge)
    if E not in cm or E not in hm:
        return None
    entry = cm[E][0]
    if not np.isfinite(entry):
        return None
    pc = float(entry)
    pb = float(hm[E][0])
    stop_lvl = float(entry) * stop
    tp_lvl = float(entry) * (1.0 - tp_drop) if tp_drop is not None else None
    cur_mult = 1.0
    tp_done = False
    tp_day = None
    tp_closed_mult = 0.0
    rows, mults = {}, {}
    how = "time"
    fcm = fc if isinstance(fc, dict) else (fc.to_dict() if fc is not None and len(fc) else {})
    fhm = fh if isinstance(fh, dict) else (fh.to_dict() if fh is not None and len(fh) else {})

    for i in range(H):
        t = E + i * DAY
        bar = cm.get(t)
        if bar is None:
            how = "delist"
            break
        o, hi, lo, cl = bar
        hbar = hm.get(t)
        cb = hbar[3] if hbar is not None else pb
        fr_c = fcm.get(t, 0.0)
        fr_h = fhm.get(t, 0.0)

        # 1) STOP50 checked FIRST (conservative stop-first tie-break)
        stop_hit = (i > 0 and o >= stop_lvl) or hi >= stop_lvl
        if stop_hit:
            px = o if (i > 0 and o >= stop_lvl) else stop_lvl
            rows[t] = -(px / pc - 1.0) + (cb / pb - 1.0) + fr_c - fr_h
            mults[t] = cur_mult
            pc, pb = px, cb
            how = "stop"
            break

        # 2) Optional resting LIMIT reduceOnly deep crash TP on coin short
        if tp_lvl is not None and not tp_done and lo <= tp_lvl:
            tp_px = tp_lvl  # conservative: resting limit fills at limit level (even if gap opens lower)
            coin_ret = tp_frac * (-(tp_px / pc - 1.0)) + (1.0 - tp_frac) * (-(cl / pc - 1.0))
            rows[t] = coin_ret + (cb / pb - 1.0) + fr_c - fr_h
            mults[t] = cur_mult
            tp_done = True
            tp_day = t
            tp_closed_mult = cur_mult * tp_frac
            cur_mult = cur_mult * (1.0 - tp_frac)
            pc, pb = cl, cb
            if cur_mult <= 1e-12:
                how = "tp"
                break
            continue

        # 3) Normal hold day
        rows[t] = -(cl / pc - 1.0) + (cb / pb - 1.0) + fr_c - fr_h
        mults[t] = cur_mult
        pc, pb = cl, cb

    if not rows:
        return None
    return dict(
        pnl=pd.Series(rows, dtype=float),
        mult=pd.Series(mults, dtype=float),
        how=how,
        tp_day=tp_day,
        tp_closed_mult=tp_closed_mult,
    )


def build_book(positions, days, coin_tp_cost: float = MAKER_TP):
    """Daily portfolio net matching nls.book exactly when mult==1 and tp_day is None."""
    if not positions:
        return pd.Series(0.0, index=days), pd.Series(0, index=days)
    M = pd.DataFrame({i: p["mult"] for i, p in enumerate(positions)}).reindex(days)
    # Gross slot count uses sum of active unit multipliers (1.0 normally, 0.5 after partial TP)
    n_eff = M.fillna(0.0).sum(axis=1)
    n_cnt = M.notna().sum(axis=1)
    scale = np.minimum(SLOT, 1.0 / n_eff.replace(0.0, np.nan))
    w = M.mul(scale, axis=0)
    P = pd.DataFrame({i: p["pnl"] for i, p in enumerate(positions)}).reindex(days)
    gross = (w * P).sum(axis=1)

    side = COIN_SIDE + HEDGE_SIDE
    wf = w.fillna(0.0)
    # Standard taker/slippage accounting on entries, weight changes and exits (identical to nls.book)
    trade = wf.diff().abs().fillna(wf.abs())
    trade = trade.where(~((wf == 0) & (wf.shift(1).fillna(0.0) != 0)), 0.0)
    trade = trade + wf.where(wf.shift(-1).fillna(0.0) == 0, 0.0)
    cost = trade.sum(axis=1) * side

    # Maker fee credit for closed coin TP fraction on tp_day (0.0 when coin_tp_cost == COIN_SIDE)
    fee_diff = COIN_SIDE - coin_tp_cost
    if abs(fee_diff) > 1e-15:
        tp_credit = pd.Series(0.0, index=days)
        for i, p in enumerate(positions):
            td = p.get("tp_day")
            if td is not None and td in days and p.get("tp_closed_mult", 0.0) > 0:
                w_day = float(wf.at[td, i])
                m_day = float(p["mult"].at[td])
                closed_w = w_day * (p["tp_closed_mult"] / m_day) if m_day > 0 else 0.0
                tp_credit.at[td] += closed_w * fee_diff
        cost = cost - tp_credit

    pen_s = pd.Series(0.0, index=days)
    for i, p in enumerate(positions):
        if p["how"] == "delist" and wf[i].any():
            last_d = wf[i][wf[i] != 0].index[-1]
            pen_s.at[last_d] += float(wf.at[last_d, i]) * DELIST_PEN

    return (gross - cost - pen_s).fillna(0.0), n_cnt


def unit_net(p, coin_tp_cost: float = MAKER_TP):
    """Per-event unit net return (for seasoned-alt control comparison)."""
    gross = float((p["pnl"] * p["mult"]).sum())
    entry_c = COIN_SIDE + HEDGE_SIDE
    tp_f = float(p.get("tp_closed_mult", 0.0))
    rem_f = max(0.0, 1.0 - tp_f)
    exit_c = tp_f * (coin_tp_cost + HEDGE_SIDE) + rem_f * (COIN_SIDE + HEDGE_SIDE)
    pen = DELIST_PEN * (float(p["mult"].iloc[-1]) if p["how"] == "delist" else 0.0)
    return gross - entry_c - exit_c - pen


def eligible_events(K, F):
    """Exact same 461 NL_D10_H28 events as tools/new_listing_study.py."""
    ev = nls.listing_events({s: d for s, d in K.items() if s not in ("ETHUSDT", "SOLUSDT")})
    out = []
    for s, e in sorted(ev.items(), key=lambda x: x[1]["L"]):
        E = e["L"] + D_DELAY * DAY
        if E < rc.SEL0 or E + H_DAYS * DAY > rc.END:
            continue
        if e["excluded"]:
            continue
        prev = E - DAY
        if K[s]["quote_volume"].get(prev, 0.0) < nls.MIN_QV:
            continue
        if s not in F or F[s].index[0] > E + DAY:
            continue
        if K[s]["open"].get(E) is None or not np.isfinite(K[s]["open"].get(E)) or E not in K["BTCUSDT"].index:
            continue
        out.append((s, e["L"], E))
    return out


def run_rule(K, KM, FDM, F, events, days, hedge_sym="BTCUSDT", tp_drop=None, tp_frac=1.0, compute_ctrl=False, seed=nls.SEED):
    hedge_m = KM[hedge_sym]
    fh = FDM[hedge_sym]
    first = {s: d.index[0] for s, d in K.items() if len(d)}
    last = {s: d.index[-1] for s, d in K.items() if len(d)}
    qv_map = {s: d["quote_volume"].to_dict() for s, d in K.items()} if compute_ctrl else {}
    rng = np.random.default_rng(seed)
    positions, ev_rows = [], []
    ctrl_cache = {}
    ex_pool = {"BTCUSDT", "ETHUSDT", "SOLUSDT"}

    def ctrl_pos(o, E):
        if (o, E) not in ctrl_cache:
            ctrl_cache[o, E] = simulate_position(KM[o], hedge_m, FDM.get(o, {}), fh, E, H_DAYS, nls.STOP, tp_drop, tp_frac)
        return ctrl_cache[o, E]

    for s, L, E in events:
        p = simulate_position(KM[s], hedge_m, FDM.get(s, {}), fh, E, H_DAYS, nls.STOP, tp_drop, tp_frac)
        if p is None:
            continue
        positions.append(p)
        ctrl_bps = None
        if compute_ctrl:
            prev = E - DAY
            pool = [
                o for o in K
                if o not in ex_pool and o != s
                and first[o] <= E - nls.SEASONED_DAYS * DAY
                and qv_map[o].get(prev, 0.0) >= nls.MIN_QV
                and o in F and last[o] >= E + (H_DAYS - 1) * DAY
            ]
            if pool:
                draws = rng.choice(pool, size=nls.CTRL_DRAWS, replace=True)
                vals = [unit_net(q) for q in (ctrl_pos(o, E) for o in draws) if q is not None]
                ctrl_bps = float(np.mean(vals) * 1e4) if vals else None
        ev_rows.append(dict(
            symbol=s, listed=str(L.date()), entry=str(E.date()),
            days=len(p["pnl"]), how=p["how"], tp_hit=p["tp_day"] is not None,
            net_bps=round(unit_net(p) * 1e4, 1),
            control_bps=None if ctrl_bps is None else round(ctrl_bps, 1),
        ))

    net_maker, n_open = build_book(positions, days, coin_tp_cost=MAKER_TP)
    net_taker, _ = build_book(positions, days, coin_tp_cost=COIN_SIDE)
    return net_maker, net_taker, n_open, ev_rows


def ulcer_index(x: pd.Series) -> float:
    eq = (1.0 + x.fillna(0.0)).cumprod()
    dd = (eq / eq.cummax() - 1.0) * 100.0
    return float(np.sqrt(np.mean(np.square(dd))))


def period_sharpes(x: pd.Series) -> dict:
    return {
        "h1": round(rc.sharpe(x[(x.index >= rc.SEL0) & (x.index < rc.HALF)]), 3),
        "h2": round(rc.sharpe(x[(x.index >= rc.HALF) & (x.index < rc.SEL1)]), 3),
        "test": round(rc.sharpe(x[(x.index >= rc.SEL1) & (x.index < rc.END)]), 3),
        "l3m": round(rc.sharpe(x[(x.index >= rc.L3) & (x.index < rc.END)]), 3),
    }


def metrics(x: pd.Series) -> dict:
    eq = (1.0 + x.fillna(0.0)).cumprod()
    dd = eq / eq.cummax() - 1.0
    mo = (1.0 + x).resample("ME").prod() - 1.0
    mo_active = mo[mo != 0]
    p = period_sharpes(x)
    return dict(
        sharpe=round(rc.sharpe(x), 3),
        tot_pct=round(float((eq.iloc[-1] - 1.0) * 100.0), 1),
        dd_pct=round(float(dd.min() * 100.0), 1),
        ulcer=round(ulcer_index(x), 2),
        pos_mo_pct=round(float((mo_active > 0).mean() * 100.0), 1) if len(mo_active) else 0.0,
        worst_day_pct=round(float(x.min() * 100.0), 2),
        **p,
    )


def paired_month_block_p(cand: pd.Series, base: pd.Series, reps=BOOT, seed=SEED) -> tuple[float, float]:
    """Paired month-block bootstrap P(Sharpe(cand) - Sharpe(base) <= 0)."""
    rng = np.random.default_rng(seed)
    obs = rc.sharpe(cand) - rc.sharpe(base)
    df = pd.DataFrame({"c": cand, "b": base}).fillna(0.0)
    blocks = [(g["c"].to_numpy(dtype=float), g["b"].to_numpy(dtype=float)) for _, g in df.groupby(df.index.strftime("%Y-%m"))]
    k = len(blocks)
    bad = 0
    for _ in range(reps):
        idx = rng.integers(0, k, k)
        cs = np.concatenate([blocks[j][0] for j in idx])
        bs = np.concatenate([blocks[j][1] for j in idx])
        sc = (cs.mean() / cs.std(ddof=1) * np.sqrt(365)) if cs.std(ddof=1) > 0 else 0.0
        sb = (bs.mean() / bs.std(ddof=1) * np.sqrt(365)) if bs.std(ddof=1) > 0 else 0.0
        if sc - sb <= 0.0:
            bad += 1
    return float(obs), float(bad / reps)


def month_block_p_standalone(x: pd.Series, reps=BOOT, seed=SEED) -> float:
    rng = np.random.default_rng(seed)
    blocks = [g.to_numpy(dtype=float) for _, g in x.groupby(x.index.strftime("%Y-%m"))]
    k = len(blocks)
    bad = 0
    for _ in range(reps):
        idx = rng.integers(0, k, k)
        s = np.concatenate([blocks[j] for j in idx])
        st = s.std(ddof=1)
        if st <= 0 or (s.mean() / st) <= 0:
            bad += 1
    return float(bad / reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()

    K, F = load_data()
    KM = {s: _to_map(d) for s, d in K.items()}
    FDM = {s: nls.daily_funding(r).to_dict() for s, r in F.items()}
    days = pd.date_range(rc.SEL0, rc.END - DAY, freq="D")
    events = eligible_events(K, F)

    # 1) Exact parity check against tools/new_listing_study.py NL_D10_H28
    base_net, base_taker, _, base_rows = run_rule(K, KM, FDM, F, events, days, hedge_sym="BTCUSDT", tp_drop=None, compute_ctrl=True)
    ref_daily = pd.read_csv(ROOT / "analysis/reports/new_listing_20261122/raw/new_listing_daily.csv", index_col=0, parse_dates=True)["NL_D10_H28"].reindex(days).fillna(0.0)
    parity_max_err = float((base_net - ref_daily).abs().max())
    assert parity_max_err < 1e-12, f"Parity mismatch vs NL_D10_H28: {parity_max_err}"

    # Reference engines for correlation & descriptive synergy
    h_spk_path = ROOT / "analysis/reports/f1_quant_harvest_20261206/raw/f1_quant_harvest_daily.csv"
    xsm_spk_path = ROOT / "analysis/reports/xsm_quant_harvest_20261206/raw/xsm_quant_harvest_daily.csv"
    H_SPK = pd.read_csv(h_spk_path, index_col=0, parse_dates=True)["H_SPIKE30_VOLCAP10"].reindex(days).fillna(0.0) if h_spk_path.exists() else rc.crowd(0.75).reindex(days).fillna(0.0)
    XSM_SPK = pd.read_csv(xsm_spk_path, index_col=0, parse_dates=True)["ALL7_BOTH_SPIKE_30S"].reindex(days).fillna(0.0) if xsm_spk_path.exists() else pd.Series(0.0, index=days)

    base_m = metrics(base_net)
    base_p = month_block_p_standalone(base_net, reps=BOOT, seed=SEED)
    bdf = pd.DataFrame(base_rows)
    bc = bdf.dropna(subset=["control_bps"])
    base_ctrl_p = nls.month_block_p((bc["net_bps"] - bc["control_bps"]).to_numpy(), bc["entry"].str[:7].to_numpy()) if len(bc) else 1.0

    results = {}
    daily_series = {"NL_BASE": base_net}

    for name, family, cfg in RULES:
        is_f2 = (family == "nl_small_hedge_v1")
        net, net_tkr, _, ev_rows = run_rule(
            K, KM, FDM, F, events, days,
            hedge_sym=cfg["hedge"], tp_drop=cfg["tp_drop"], tp_frac=cfg["tp_frac"],
            compute_ctrl=is_f2,
        )
        daily_series[name] = net
        m = metrics(net)
        m_tkr = metrics(net_tkr)
        edf = pd.DataFrame(ev_rows)
        tp_cnt = int(edf["tp_hit"].sum())
        stop_cnt = int((edf["how"] == "stop").sum())
        corr_h = round(float(net.corr(H_SPK)), 3)
        corr_xsm = round(float(net.corr(XSM_SPK)), 3)

        # Ex-5 best days
        top5 = net.nlargest(5).index
        ex5_base = rc.sharpe(base_net.drop(top5))
        ex5_var = rc.sharpe(net.drop(top5))
        d_ex5 = round(ex5_var - ex5_base, 3)

        d_sh, p_pair = paired_month_block_p(net, base_net, reps=BOOT, seed=SEED)
        p_stand = month_block_p_standalone(net, reps=BOOT, seed=SEED)

        ctrl_info = None
        if is_f2:
            cc = edf.dropna(subset=["control_bps"])
            diff = (cc["net_bps"] - cc["control_bps"]).to_numpy()
            cp = nls.month_block_p(diff, cc["entry"].str[:7].to_numpy()) if len(cc) else 1.0
            ctrl_info = dict(
                events=len(cc),
                mean_event_bps=round(float(cc["net_bps"].mean()), 1),
                mean_ctrl_bps=round(float(cc["control_bps"].mean()), 1),
                mean_diff_bps=round(float(diff.mean()), 1),
                p_diff_le_0=round(float(cp), 4),
            )

        results[name] = dict(
            family=family, cfg=cfg, events=len(ev_rows), tp_fills=tp_cnt, stops=stop_cnt,
            hit=round(float((edf["net_bps"] > 0).mean()), 3),
            median_bps=round(float(edf["net_bps"].median()), 1),
            metrics=m,
            taker_sharpe=m_tkr["sharpe"],
            delta_sharpe=round(float(d_sh), 3),
            delta_taker_sharpe=round(float(m_tkr["sharpe"] - base_m["sharpe"]), 3),
            delta_ex5_sharpe=d_ex5,
            paired_p=round(float(p_pair), 4),
            standalone_p=round(float(p_stand), 4),
            control=ctrl_info,
            corr_h=corr_h,
            corr_xsm=corr_xsm,
        )

    # Family BH q-values & gates
    for fam in ("nl_deep_tp_v1", "nl_small_hedge_v1"):
        names = [n for n, f, _ in RULES if f == fam]
        pvals = [results[n]["paired_p"] if fam == "nl_deep_tp_v1" else results[n]["standalone_p"] for n in names]
        qs = pt.bh_adjust(pvals)
        for n, qv in zip(names, qs):
            r = results[n]
            r["family_q"] = round(float(qv), 4)
            m = r["metrics"]
            if fam == "nl_deep_tp_v1":
                pos_periods = sum((m[k] - base_m[k]) >= 0 for k in ("h1", "h2", "test"))
                gates = dict(
                    paired_p=r["paired_p"] <= 0.10,
                    family_q=r["family_q"] <= 0.20,
                    periods_ok=(pos_periods >= 2) and (m["test"] > 0),
                    risk_ok=(m["dd_pct"] > base_m["dd_pct"]) or (m["ulcer"] < base_m["ulcer"]),
                    taker_ok=r["delta_taker_sharpe"] > 0,
                    ex5_ok=r["delta_ex5_sharpe"] > 0,
                )
            else:
                gates = dict(
                    standalone_p=r["standalone_p"] <= 0.05,
                    family_q=r["family_q"] <= 0.20,
                    ctrl_p=(r["control"]["p_diff_le_0"] <= 0.10) if r["control"] else False,
                    test_pos=m["test"] > 0,
                    dd_ok=m["dd_pct"] >= (base_m["dd_pct"] - 10.0),
                    corr_ok=abs(r["corr_h"]) <= 0.25,
                )
            r["gates"] = gates
            r["n_gates"] = sum(gates.values())
            r["status"] = "PAPER-IZLEME" if all(gates.values()) else "RED"

    # Descriptive combination checks (NOT gate candidates)
    best_tp_name = max([n for n, f, _ in RULES if f == "nl_deep_tp_v1"], key=lambda n: results[n]["metrics"]["sharpe"])
    best_tp_cfg = results[best_tp_name]["cfg"]
    desc = {}
    for h_tag, h_sym in (("BTC", "BTCUSDT"), ("ETH", "ETHUSDT"), ("SOL", "SOLUSDT")):
        cnet, ctkr, _, cevs = run_rule(K, KM, FDM, F, events, days, hedge_sym=h_sym, tp_drop=best_tp_cfg["tp_drop"], tp_frac=best_tp_cfg["tp_frac"])
        desc[f"{best_tp_name}_{h_tag}"] = dict(
            metrics=metrics(cnet), taker_sharpe=metrics(ctkr)["sharpe"],
            corr_h=round(float(cnet.corr(H_SPK)), 3), corr_xsm=round(float(cnet.corr(XSM_SPK)), 3),
        )
        # 3-engine synergy: H_SPK + 0.5x XSM_SPK + 0.3x NL
        comb = H_SPK + 0.5 * XSM_SPK + 0.3 * cnet
        desc[f"SYNERGY_H_XSM_03_{best_tp_name}_{h_tag}"] = metrics(comb)
    desc["SYNERGY_H_XSM_ONLY"] = metrics(H_SPK + 0.5 * XSM_SPK)
    desc["SYNERGY_H_XSM_03_BASE_BTC"] = metrics(H_SPK + 0.5 * XSM_SPK + 0.3 * base_net)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    payload = dict(
        plan=PLAN,
        parity_max_err=parity_max_err,
        events=len(events),
        base=dict(metrics=base_m, standalone_p=round(base_p, 4), ctrl_p=round(base_ctrl_p, 4),
                  corr_h=round(float(base_net.corr(H_SPK)), 3), corr_xsm=round(float(base_net.corr(XSM_SPK)), 3)),
        results=results,
        descriptive=desc,
    )
    (OUT / "raw/nl_quant_exits.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    pd.DataFrame(daily_series).to_csv(OUT / "raw/nl_quant_exits_daily.csv")

    # Write Markdown report
    lines = [
        "# Sonuçlar: `NL_D10_H28` Derin Kâr Alma & Küçük Sermaye Hedge (`nl_quant_exits_20261206`)",
        "",
        f"- **Plan:** `{PLAN}`",
        f"- **Eşlik (Parity) vs `new_listing_study.py` `NL_D10_H28`:** max mutlak günlük fark **`{parity_max_err:.2e}`** (`461` olay, `0.0` parity).",
        f"- **Baz (`NL_D10_H28`, BTC hedge):** Sharpe **`{base_m['sharpe']:.2f}`** (`h1 {base_m['h1']:.2f} / h2 {base_m['h2']:.2f} / test {base_m['test']:.2f} / l3m {base_m['l3m']:.2f}`), Tot `{base_m['tot_pct']:+.1f}%`, MaxDD `{base_m['dd_pct']:.1f}%`, Ulcer `{base_m['ulcer']:.2f}`, PosMo `{base_m['pos_mo_pct']:.1f}%`, `P={base_p:.4f}`, `ctrl_p={base_ctrl_p:.4f}`, `corr(H)={payload['base']['corr_h']:+.2f}`.",
        "",
        "## Aile 1 (`nl_deep_tp_v1`) — Derin Kümülatif Kâr Alma (BTC Hedge)",
        "",
        "| Kural | Sharpe | ΔSh | Taker Sh | P(Δ≤0) | BH q | h1 / h2 / test | Tot % | MaxDD | Ulcer | PosMo | TP / Stop | Ex5 ΔSh | Kapı | Durum |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for name, fam, _ in RULES:
        if fam != "nl_deep_tp_v1":
            continue
        r = results[name]
        m = r["metrics"]
        lines.append(
            f"| `{name}` | **{m['sharpe']:.2f}** | `{r['delta_sharpe']:+.3f}` | `{r['taker_sharpe']:.2f}` | `{r['paired_p']:.4f}` | `{r['family_q']:.4f}` | "
            f"`{m['h1']:.2f} / {m['h2']:.2f} / {m['test']:.2f}` | `{m['tot_pct']:+.1f}%` | `{m['dd_pct']:.1f}%` | `{m['ulcer']:.2f}` | `{m['pos_mo_pct']:.1f}%` | "
            f"`{r['tp_fills']} / {r['stops']}` | `{r['delta_ex5_sharpe']:+.3f}` | `{r['n_gates']}/6` | **{r['status']}** |"
        )
    lines += [
        "",
        "## Aile 2 (`nl_small_hedge_v1`) — Küçük Sermaye Hedge Değişimi (`ETH` / `SOL`)",
        "",
        "| Kural | Hedge Min Lot | Sharpe | P(Sh≤0) | BH q | Kontrol Farkı (`p`) | h1 / h2 / test | Tot % | MaxDD | Ulcer | PosMo | corr(H) | corr(XSM) | Kapı | Durum |",
        "|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    min_lot = {"ETHUSDT": "$20 (≥$200)", "SOLUSDT": "$5 (≥$50)"}
    for name, fam, cfg in RULES:
        if fam != "nl_small_hedge_v1":
            continue
        r = results[name]
        m = r["metrics"]
        c = r["control"]
        lines.append(
            f"| `{name}` | `{min_lot[cfg['hedge']]}` | **{m['sharpe']:.2f}** | `{r['standalone_p']:.4f}` | `{r['family_q']:.4f}` | "
            f"`{c['mean_diff_bps']:+.0f} bp (p={c['p_diff_le_0']:.3f})` | `{m['h1']:.2f} / {m['h2']:.2f} / {m['test']:.2f}` | "
            f"`{m['tot_pct']:+.1f}%` | `{m['dd_pct']:.1f}%` | `{m['ulcer']:.2f}` | `{m['pos_mo_pct']:.1f}%` | `{r['corr_h']:+.2f}` | `{r['corr_xsm']:+.2f}` | `{r['n_gates']}/6` | **{r['status']}** |"
        )
    lines += [
        "",
        "## Betimleyici (Kapı Dışı) — En İyi TP × Küçük Hedge & 3-Motor Sinerji",
        "",
        "| Seri | Sharpe | h1 / h2 / test | Tot % | MaxDD | Ulcer | PosMo |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for k, v in desc.items():
        m = v["metrics"] if "metrics" in v else v
        lines.append(
            f"| `{k}` | **{m['sharpe']:.2f}** | `{m['h1']:.2f} / {m['h2']:.2f} / {m['test']:.2f}` | `{m['tot_pct']:+.1f}%` | `{m['dd_pct']:.1f}%` | `{m['ulcer']:.2f}` | `{m['pos_mo_pct']:.1f}%` |"
        )
    (OUT / "RESULTS_nl_quant_exits.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not a.no_ledger:
        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        for name, fam, cfg in RULES:
            r = results[name]
            p_use = r["paired_p"] if fam == "nl_deep_tp_v1" else r["standalone_p"]
            append_ledger(LEDGER, dict(
                at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                name=name, family=fam, source="nl_quant_exits", plan=PLAN,
                code_sha=sha + name, commit=commit, tool_dirty=dirty, hold=H_DAYS,
                posthoc=False, trades=r["events"], sharpe=r["metrics"]["sharpe"],
                p=p_use, q=r["family_q"], dsr=None, status=r["status"],
                flags=[f"HEDGE={cfg['hedge']}", f"GATES={r['n_gates']}/6", f"CORR_H={r['corr_h']}"],
            ))
    print(json.dumps(dict(parity_max_err=parity_max_err, summary={k: (v["metrics"]["sharpe"], v["status"], v["n_gates"]) for k, v in results.items()}), indent=1))


if __name__ == "__main__":
    main()
