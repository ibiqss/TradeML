"""Intraday (5m) information-family atlas with an edge time profile.

Rules fixed in analysis/strategy_factory/ideas/intraday_atlas_20261012/HYPOTHESES.md (commit fd3f4f44) before this
tool was run. Every 5m close with a 15-minute impulse u is a decision point; families are positioned relative to u.
Exploration only, not evidence.

Usage: python tools/intraday_atlas.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

START = pd.Timestamp("2022-03-01", tz="UTC")
SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
FIVE = pd.Timedelta(minutes=5)
TRADE_H = {"15dk": 3, "30dk": 6, "1s": 12, "4s": 48}
CURVE_H = {"5dk": 1, "15dk": 3, "30dk": 6, "1s": 12, "2s": 24, "4s": 48, "12s": 144, "24s": 288}
TAKER, MAKER = 0.002, 0.0004
NORMAL = __import__("statistics").NormalDist()
FAMILIES = {
    "G1_impuls": ("büyük", "orta", "küçük"),
    "G2_perp_akış": ("destek", "nötr", "karşı"),
    "G3_spot_akış": ("destek", "nötr", "karşı"),
    "G4_OI": ("birikim", "düz", "çözülme"),
    "G5_trend": ("trendle", "yatay", "karşı"),
    "G6_önceki_saat": ("devam", "nötr", "dönüş"),
    "G7_vol": ("yüksek", "normal", "düşük"),
    "G8_seans": ("Asya", "Avrupa", "ABD"),
}
CODES = (1, 0, -1)


def z5(x):
    return (x - x.rolling(8640, min_periods=2880).mean()) / x.rolling(8640, min_periods=2880).std()


def tri(x, hi=.5, lo=-.5):
    x = np.asarray(x, dtype=float)
    return np.where(np.isnan(x), 9, np.where(x >= hi, 1, np.where(x <= lo, -1, 0))).astype(np.int8)


def coin(s, hourly):
    p = cc.read(cc.SNAP / f"historical/{s}USDT_5m.parquet", ["close", "volume", "delta_volume"], shift=FIVE)
    p = p[p.index >= cc.START]
    grid = p.index
    c = p["close"]
    lr = np.log(c).diff()
    r15 = np.log(c / c.shift(3))
    u = np.sign(r15).to_numpy()
    imp = np.abs(z5(r15)).to_numpy()
    g1 = np.where(np.isnan(imp), 9, np.where(imp >= 2, 1, np.where(imp >= 1, 0, -1))).astype(np.int8)
    g2 = tri(u * z5(p["delta_volume"].rolling(3).sum() / p["volume"].rolling(3).sum()).to_numpy())
    spot = cc.read(cc.SNAP / f"spot_historical/{s}USDT_1h.parquet", ["volume", "taker_buy_volume"], shift=cc.HOUR)
    spot_z = cc.z((2 * spot["taker_buy_volume"] - spot["volume"]) / spot["volume"])
    g3 = tri(u * cc.known(spot_z, grid).to_numpy())
    oi = cc.known(cc.read(cc.SNAP / f"futures_context/{s}USDT_open_interest_5m.parquet", ["sum_open_interest"])["sum_open_interest"], grid)
    g4 = tri(z5(np.log(oi / oi.shift(3))).to_numpy())
    g5 = tri(u * cc.known(hourly["tsmom"], grid).to_numpy())
    g6 = tri(u * z5(np.log(c.shift(3) / c.shift(15))).to_numpy())
    vr = (lr.rolling(12).std() / lr.rolling(288).std()).to_numpy()
    g7 = np.where(np.isnan(vr), 9, np.where(vr >= 1.5, 1, np.where(vr <= .7, -1, 0))).astype(np.int8)
    hour = grid.hour.to_numpy()
    g8 = np.where(hour <= 7, 1, np.where(hour <= 13, 0, -1)).astype(np.int8)
    fwd = {k: (c.shift(-h) / c - 1).to_numpy() for k, h in CURVE_H.items()}
    keep = (grid >= START) & (u != 0) & np.isfinite(fwd["4s"]) & np.isfinite(fwd["24s"])
    out = dict(u=u, G1_impuls=g1, G2_perp_akış=g2, G3_spot_akış=g3, G4_OI=g4, G5_trend=g5, G6_önceki_saat=g6, G7_vol=g7, G8_seans=g8,
               day=(grid.normalize().tz_convert(None).astype("int64") // 86_400_000_000_000).to_numpy(), test=(grid >= SPLIT), **{f"f_{k}": v for k, v in fwd.items()})
    return {k: np.asarray(v)[keep] for k, v in out.items()}


def clustered(v, day):
    n = len(v)
    if n < 3:
        return None, None, 0
    m = v.mean()
    _, inv = np.unique(day, return_inverse=True)
    k = inv.max() + 1
    sums = np.bincount(inv, weights=v - m)
    var = (sums ** 2).sum() / n ** 2 * k / (k - 1) if k > 2 else 0.0
    return float(m), (float(m / math.sqrt(var)) if var > 0 else None), int(k)


def label(cell):
    return " + ".join(f"{f}={FAMILIES[f][CODES.index(c)]}" for f, c in cell)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    parts = [coin(s, frames[s]) for s in cc.SYMBOLS]
    P = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    print("decision points", len(P["u"]), flush=True)
    signed = {k: P["u"] * P[f"f_{k}"] for k in CURVE_H}
    fams = list(FAMILIES)
    from research.validation.staged_gates import gate_mode
    staged = gate_mode() == "staged"
    rows, staged_raw = [], []
    for level in (1, 2):
        for combo in itertools.combinations(fams, level):
            for codes in itertools.product(CODES, repeat=level):
                mask = np.ones(len(P["u"]), bool)
                for f, c in zip(combo, codes):
                    mask &= P[f] == c
                small = mask.sum() < 500  # legacy prune: cells with < 500 decision points are never generated
                if small and not staged:
                    continue
                tr, te = mask & ~P["test"], mask & P["test"]
                cell = label(tuple(zip(combo, codes)))
                for direction, sgn in (("TAKİP", 1.0), ("FADE", -1.0)):
                    for hk in TRADE_H:
                        g_tr, g_te = sgn * signed[hk][tr], sgn * signed[hk][te]
                        m_tr, t_tr, d_tr = clustered(g_tr - TAKER, P["day"][tr])
                        m_te, t_te, d_te = clustered(g_te - TAKER, P["day"][te])
                        mm_tr, tm_tr, _ = clustered(g_tr - MAKER, P["day"][tr])
                        mm_te, tm_te, _ = clustered(g_te - MAKER, P["day"][te])
                        rows.append(dict(level=level, cell=cell, direction=direction, horizon=hk, combo=combo, codes=codes,
                                         n_train=int(tr.sum()), days_train=d_tr, n_test=int(te.sum()), days_test=d_te,
                                         gross_train_bps=round(float(g_tr.mean() * 1e4), 2) if len(g_tr) else None,
                                         gross_test_bps=round(float(g_te.mean() * 1e4), 2) if len(g_te) else None,
                                         taker=dict(train_bps=None if m_tr is None else round(m_tr * 1e4, 2), train_t=t_tr,
                                                    test_bps=None if m_te is None else round(m_te * 1e4, 2), test_t=t_te),
                                         maker=dict(train_bps=None if mm_tr is None else round(mm_tr * 1e4, 2), train_t=tm_tr,
                                                    test_bps=None if mm_te is None else round(mm_te * 1e4, 2), test_t=tm_te)))
                        if small:
                            rows[-1]["_staged_only"] = True
                        staged_raw.append(dict(id=f"{cell}|{direction}|{hk}", params=dict(cell=cell, direction=direction, horizon=hk), legacy_pruned=bool(small),
                                               mean_net_bps=None if m_tr is None else m_tr * 1e4, n_obs=int(tr.sum()), effective_n=d_tr,
                                               se_bps=abs(m_tr / t_tr) * 1e4 if m_tr is not None and t_tr else None, se_method="day_cluster"))
    rows = [r for r in rows if not r.get("_staged_only")]  # staged-only small cells never enter the legacy outputs
    print("rows", len(rows), flush=True)
    summary = {}
    for cost in ("taker", "maker"):
        disc = [r for r in rows if r["days_train"] >= 100 and (r[cost]["train_bps"] or -1) > 0 and (r[cost]["train_t"] or 0) >= 3.0]
        tested = {str(i): float(1 - NORMAL.cdf(r[cost]["test_t"])) for i, r in enumerate(disc) if r["days_test"] >= 50 and r[cost]["test_t"] is not None}
        q = adjusted_pvalues(tested, method="BH") if tested else {}
        for i, r in enumerate(disc):
            r[f"{cost}_q"] = round(float(q[str(i)]), 4) if str(i) in q else None
            r[f"{cost}_passed"] = bool(r[f"{cost}_q"] is not None and r[f"{cost}_q"] <= .10 and (r[cost]["test_bps"] or 0) > 0)
        summary[cost] = dict(discovered=len(disc), passed=sum(r[f"{cost}_passed"] for r in disc),
                             cells=[{k: r[k] for k in ("cell", "direction", "horizon", "n_train", "days_train", "n_test", "days_test", "gross_train_bps",
                                                         "gross_test_bps", cost, f"{cost}_q", f"{cost}_passed")} for r in disc])
    # gross time profile for every discovered (cell, direction)
    curves = {}
    for cost in ("taker", "maker"):
        for c in summary[cost]["cells"]:
            key = (c["cell"], c["direction"])
            if key in curves:
                continue
            r = next(r for r in rows if r["cell"] == c["cell"] and r["direction"] == c["direction"])
            mask = np.ones(len(P["u"]), bool)
            for f, code in zip(r["combo"], r["codes"]):
                mask &= P[f] == code
            sgn = 1.0 if c["direction"] == "TAKİP" else -1.0
            curves[f"{c['cell']} | {c['direction']}"] = {part: {hk: round(float(sgn * signed[hk][mask & sel].mean() * 1e4), 2) for hk in CURVE_H}
                                                       for part, sel in (("train", ~P["test"]), ("test", P["test"]))}
    # whole-atlas consistency: share of (cell, direction, horizon) whose gross train and test means share a sign
    consistency = {hk: round(float(np.mean([np.sign(r["gross_train_bps"]) == np.sign(r["gross_test_bps"]) for r in rows
                                            if r["horizon"] == hk and r["direction"] == "TAKİP" and r["gross_test_bps"] is not None])), 3) for hk in TRADE_H}
    best_gross = sorted(rows, key=lambda r: -abs(r["gross_test_bps"] or 0))[:10]
    out.mkdir(parents=True, exist_ok=True)
    (out / "intraday_atlas.json").write_text(json.dumps(dict(schema_version="intraday_atlas_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
        hypotheses_commit="fd3f4f44", decision_points=int(len(P["u"])), summary=summary, curves=curves, gross_sign_consistency=consistency,
        largest_test_gross=[{k: r[k] for k in ("cell", "direction", "horizon", "gross_train_bps", "gross_test_bps", "n_test")} for r in best_gross]),
        indent=1, default=str), encoding="utf-8")
    print("consistency", consistency)
    from research.validation.staged_gates import staged_hook
    staged_hook(out, "intraday_atlas", staged_raw, campaign="intraday_atlas", family="intraday_5m_cells", window=(START, SPLIT), cost_bps=TAKER * 1e4)
    for cost in ("taker", "maker"):
        print(cost, "discovered", summary[cost]["discovered"], "passed", summary[cost]["passed"])
        for c in sorted(summary[cost]["cells"], key=lambda c: -(c[cost]["test_t"] or -9))[:15]:
            print(" ", "PASS" if c[f"{cost}_passed"] else "fail", c["direction"], c["horizon"], "|", c["cell"], "| brüt", c["gross_train_bps"], "→", c["gross_test_bps"],
                  "| net", c[cost]["train_bps"], "→", c[cost]["test_bps"], "t", None if c[cost]["test_t"] is None else round(c[cost]["test_t"], 2), "q", c[f"{cost}_q"])
    for k, v in list(curves.items())[:12]:
        print("curve", k, v)


def staged_candidates(rows):
    """Fallback from saved rows: SE derived from rounded statistics (APPROXIMATE)."""
    out = []
    for r in rows:
        m, t = r["taker"]["train_bps"], r["taker"]["train_t"]
        out.append(dict(id=f"{r['cell']}|{r['direction']}|{r['horizon']}", params=dict(cell=r["cell"], direction=r["direction"], horizon=r["horizon"]),
                        mean_net_bps=m, se_bps=abs(m / t) if m is not None and t else None, n_obs=r["n_train"], effective_n=r["days_train"], se_method="derived_day_cluster_t"))
    return out


if __name__ == "__main__":
    main()
