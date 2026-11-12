"""Exhausted cushion test (plan analysis/reports/f1_cushion_20261112/PLAN_f1_cushion.md). Explanation test: no rule, no ledger row.
Usage: python tools/f1_cushion.py OUT_DIR [--draws 2000]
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

COINS = ("BTC", "ETH", "SOL")
H, EARLY, BAND = 24, (4, 8), 0.5
Z_BINS = (0.0, 0.375, 0.75, 1.5, np.inf)
STATES = ("AGAINST", "FLAT", "FOR")


# ------------------------------------------------------------------ pure parts
def split_day(s, c, ratio, i, sig, e, h=H, band=BAND):
    """Early and late parts of the day from hourly arrays (value at k = known at hour k). s = our side; the crowd's side is -s.
    state: AGAINST when the early move is against the crowd by at least band * sigma * sqrt(e / 24), FOR when it favours the crowd by as much."""
    if i + h >= len(c) or not (np.isfinite(c[i]) and np.isfinite(c[i + e]) and np.isfinite(c[i + h]) and np.isfinite(sig) and sig > 0):
        return None
    r_e, r_g = s * (c[i + e] / c[i] - 1), s * (c[i + h] / c[i + e] - 1)
    lim = band * sig * math.sqrt(e / h)
    ok = np.isfinite(ratio[i + e]) and np.isfinite(ratio[i + h]) and ratio[i + e] > 0 and ratio[i + h] > 0
    return dict(r_e=float(r_e), r_g=float(r_g), r_g_scaled=float(r_g / (sig * math.sqrt((h - e) / h))), state="AGAINST" if r_e >= lim else ("FOR" if r_e <= -lim else "FLAT"),
                dCROWD_g=float(-s * np.log(ratio[i + h] / ratio[i + e])) if ok else float("nan"))


def cell_sums(frame, value):
    """Per day: sum and count of `value` in the four cells (active / inactive x AGAINST / FOR). Returns (sums, counts), shape (days, 4), and the day labels."""
    d = frame[frame["state"].isin(("AGAINST", "FOR")) & frame[value].notna()]
    cell = (~d["active"]).astype(int) * 2 + (d["state"] == "FOR").astype(int)  # 0 active-against, 1 active-for, 2 inactive-against, 3 inactive-for
    days = np.sort(d["t"].unique())
    pos = pd.Series(np.arange(len(days)), index=days)
    S, N = np.zeros((len(days), 4)), np.zeros((len(days), 4))
    np.add.at(S, (pos[d["t"]].to_numpy(), cell.to_numpy()), d[value].to_numpy(float))
    np.add.at(N, (pos[d["t"]].to_numpy(), cell.to_numpy()), 1.0)
    return S, N, days


def dd_from(S, N):
    """Difference in differences of cell means: (active against - active for) - (inactive against - inactive for). NaN when a cell is empty."""
    s, n = S.sum(axis=-2), N.sum(axis=-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / n
    return (m[..., 0] - m[..., 1]) - (m[..., 2] - m[..., 3])


def boot_dd(S, N, draws, rng):
    """Day-block bootstrap of dd_from: 90 % interval and one-sided P(DD <= 0)."""
    idx = rng.integers(len(S), size=(draws, len(S)))
    v = dd_from(S[idx], N[idx])
    v = v[np.isfinite(v)]
    return (float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95)), float((v <= 0).mean())) if len(v) else (float("nan"),) * 3


def verdict(dd, lo, hi, period_dd, dd_scaled):
    """Plan rule for the primary early window."""
    same = sum(1 for x in period_dd if x is not None and np.isfinite(x) and x > 0)
    if dd > 0 and lo > 0 and same >= 2 and dd_scaled > 0:
        return "DESTEKLENIYOR"
    if dd > 0 and same >= 2 and dd_scaled > 0:
        return "BELIRSIZ"
    return "DESTEKLENMIYOR"


# ------------------------------------------------------------------ study
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "f1_cushion.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    import f1_win_anatomy as fa
    import research_core as rc
    L = rc.lab()
    grid, rng = L.grid, np.random.default_rng(20261112)
    pos = pd.Series(np.arange(len(grid)), index=grid)
    rows = []
    for s in COINS:
        f = L.fr[s]
        c, z24 = f["close"].to_numpy(float), f["z24"]
        ratio = fa.raw_series(s, grid)["ratio"]
        sig = f["close"].reindex(L.days).pct_change(fill_method=None).rolling(30, min_periods=20).std()
        w = rc.crowd_targets(s).reindex(L.days)
        for t in L.days[(L.days >= rc.SEL0) & (L.days < rc.END)]:
            active = bool(w.get(t, 0.0) != 0)
            side = float(np.sign(w[t])) if active else float(-np.sign(z24.get(t, np.nan)))
            if not np.isfinite(side) or side == 0:
                continue
            for e in EARLY:
                m = split_day(side, c, ratio, int(pos[t]), float(sig.get(t, np.nan)), e)
                if m is not None:
                    rows.append(dict(m, coin=s, t=t, e=e, active=active, side=side, absz=abs(float(z24[t])), period=fa.period_of(t, rc.HALF, rc.SEL1)))
    T = pd.DataFrame(rows)
    T.to_csv(out / "coin_days.csv", index=False)
    r5 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 5)  # noqa: E731
    res = dict(schema_version="f1_cushion_v1", band_sigma=BAND)
    for e in EARLY:
        E = T[T["e"] == e]
        R = dict(coin_days=dict(active=int(E["active"].sum()), inactive=int((~E["active"]).sum())), cells={}, by_period={}, by_coin={}, dose={})
        for act in (True, False):
            for st in STATES:
                g = E[(E["active"] == act) & (E["state"] == st)]
                R["cells"][f"{'active' if act else 'inactive'}_{st}"] = dict(n=int(len(g)), r_e=r5(g["r_e"].mean()), r_g_mean=r5(g["r_g"].mean()), r_g_median=r5(g["r_g"].median()), r_g_scaled=r5(g["r_g_scaled"].mean()),
                                                                              positive=r5((g["r_g"] > 0).mean()), dCROWD_g=r5(g["dCROWD_g"].mean()))
        for value in ("r_g", "r_g_scaled", "dCROWD_g"):
            S, N, days = cell_sums(E, value)
            lo, hi, p = boot_dd(S, N, a.draws, rng)
            m = S.sum(axis=0) / N.sum(axis=0)
            R[f"DD_{value}"] = dict(dd=r5(dd_from(S, N)), interval=[r5(lo), r5(hi)], p_le_zero=r5(p), D_active=r5(m[0] - m[1]), D_inactive=r5(m[2] - m[3]))
            if value == "r_g":
                contrib = pd.Series(S[:, 0], index=days).nlargest(5).index
                keep = ~np.isin(days, contrib)
                R["DD_r_g"]["drop_best5_days"] = dict(dd=r5(dd_from(S[keep], N[keep])), days=[str(pd.Timestamp(d))[:10] for d in contrib])
        for p in ("half1", "half2", "test"):
            S, N, _ = cell_sums(E[E["period"] == p], "r_g")
            lo, hi, pp = boot_dd(S, N, a.draws, rng)
            R["by_period"][p] = dict(dd=r5(dd_from(S, N)), interval=[r5(lo), r5(hi)], n_cells=[int(x) for x in N.sum(axis=0)])
        for s in COINS:
            S, N, _ = cell_sums(E[E["coin"] == s], "r_g")
            R["by_coin"][s] = dict(dd=r5(dd_from(S, N)), n_cells=[int(x) for x in N.sum(axis=0)])
        for lo_z, hi_z in zip(Z_BINS[:-1], Z_BINS[1:]):
            g = E[(E["absz"] >= lo_z) & (E["absz"] < hi_z)]
            ag, fo = g[g["state"] == "AGAINST"], g[g["state"] == "FOR"]
            R["dose"][f"{lo_z}-{hi_z}"] = dict(n_against=int(len(ag)), n_for=int(len(fo)), late_after_against=r5(ag["r_g"].mean()), late_after_for=r5(fo["r_g"].mean()), D=r5(ag["r_g"].mean() - fo["r_g"].mean()),
                                               active_share=r5(g["active"].mean()))
        d = R["DD_r_g"]
        R["verdict"] = verdict(d["dd"], d["interval"][0], d["interval"][1], [R["by_period"][p]["dd"] for p in ("half1", "half2", "test")], R["DD_r_g_scaled"]["dd"])
        res[f"early_{e}h"] = R
    res["primary"] = "early_4h"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print("done", len(T), "rows; primary verdict:", res["early_4h"]["verdict"], flush=True)


if __name__ == "__main__":
    main()
