"""The crowd forecast inside CROWD-F1 with balanced groups (plan analysis/reports/mechanism_20261109/PLAN_forecast_f1.md).
Usage: python tools/crowd_forecast_f1.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_noise as cn  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import research_core as rc  # noqa: E402
from crowd_behavior import at_entry, episodes  # noqa: E402
from crowd_mechanism import PAST, walk_forward  # noqa: E402
from crowd_signal_variants import weights  # noqa: E402
from gate_reeval import paired_gain  # noqa: E402

TH = 0.75
WINDOW, MIN_ENTRIES = pd.Timedelta(days=365), 30


def tercile_labels(entries):
    """entries: DataFrame (date, value) of episode starts over all coins. Thresholds come only from strictly earlier dates in the last 365 days (min 30 values)."""
    out = pd.Series("missing", index=entries.index, dtype=object)
    d = entries["date"].to_numpy()
    v = entries["value"].to_numpy()
    for i in range(len(entries)):
        past = (d < d[i]) & (d >= d[i] - np.timedelta64(365, "D")) & np.isfinite(v)
        if past.sum() >= MIN_ENTRIES and np.isfinite(v[i]):
            lo, hi = np.quantile(v[past], [1 / 3, 2 / 3])
            out.iloc[i] = "low" if v[i] <= lo else ("high" if v[i] >= hi else "mid")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    days, grid = lab.days, lab.grid
    mask = (days >= rc.SEL0) & (days < rc.END)
    Z, REG, EP, SIG, FW = {}, {}, {}, {}, {}
    for s in ca.REF:
        f = lab.fr[s]
        lc = np.log(f["close"])
        Z[s] = f["z24"].reindex(days)
        REG[s] = pd.Series(cv.regime(f), index=f.index).reindex(days)
        EP[s] = episodes(Z[s])
        FW[s] = (f["close"].shift(-24) / f["close"] - 1).reindex(days)
        d = pd.DataFrame({f"r{h}": (lc - lc.shift(h)).reindex(days) for h in PAST})
        d["rv7_rv90"] = f["rv7_rv90"].reindex(days)
        d["dz"] = Z[s] - f["z24"].shift(24).reindex(days)
        lr = np.log(cn.glob_ratio(s, grid))
        x = (lr - lr.rolling(2160, min_periods=720).mean()).reindex(days)
        price = d[[*[f"r{h}" for h in PAST], "rv7_rv90"]]
        full = pd.concat([d, pd.DataFrame(dict(x=x, z=Z[s]))], axis=1)
        y24, y72 = (lr.shift(-24) - lr).reindex(days), (lr.shift(-72) - lr).reindex(days)
        m4_24, m3_24, m4_72 = walk_forward(full, y24, 1), walk_forward(price, y24, 1), walk_forward(full, y72, 3)
        sg = np.sign(Z[s])
        SIG[s] = dict(S24=sg * m4_24, S72=sg * m4_72, INC24=sg * (m4_24 - m3_24))
    wbase = {s: weights(Z[s], REG[s]) for s in ca.REF}

    def book(W, mode="maker"):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], W[s], pd.Series(1 / 3, index=days), mode, lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        return x[(x.index >= rc.SEL0) & (x.index < rc.END)]

    MASKS = dict(half1=lambda x: x.index < rc.HALF, half2=lambda x: (x.index >= rc.HALF) & (x.index < rc.SEL1), test=lambda x: x.index >= rc.SEL1)

    def stats(x):
        eq = np.r_[1.0, (1 + x).cumprod().to_numpy()]
        return dict(sharpe=round(rc.sharpe(x), 2), **{k: round(rc.sharpe(x[m(x)]), 2) for k, m in MASKS.items()}, annual_pct=round(float(eq[-1] ** (365 / len(x)) - 1) * 100, 1), max_dd_pct=round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 1))

    base = book(wbase)
    res = dict(schema_version="crowd_forecast_f1_v1", f1=stats(base), sanity_f1=float((base - rc.crowd(TH, "REAL_USDT_BNB").reindex(base.index)).abs().max()), signals={})
    pv = {}
    for name in ("S24", "S72", "INC24"):
        rows = []
        for s in ca.REF:
            ep = EP[s]
            first = (ep >= 0) & (ep != ep.shift(1))
            rows.append(pd.DataFrame(dict(date=days[first], value=SIG[s][name][first].to_numpy(), s=s)))
        E = pd.concat(rows).sort_values("date").reset_index(drop=True)
        E["label"] = tercile_labels(E[["date", "value"]])
        labels, W, fact = {}, {}, []
        for s in ca.REF:
            day_lab = pd.Series("missing", index=days, dtype=object)
            e = E[E.s == s]
            day_lab.loc[pd.DatetimeIndex(e["date"])] = e["label"].to_numpy()
            labels[s] = at_entry(day_lab, EP[s])
            W[s] = wbase[s].where(labels[s] != "high", 0.0)
            m = (Z[s].abs() >= TH) & FW[s].notna() & mask
            fact.append(pd.DataFrame(dict(ret=-np.sign(Z[s][m]) * FW[s][m] * 1e4, g=labels[s][m])))
        F = pd.concat(fact).sort_index()
        pers = dict(all=np.ones(len(F), bool), half1=F.index < rc.HALF, half2=(F.index >= rc.HALF) & (F.index < rc.SEL1), test=F.index >= rc.SEL1)

        def cell(m):
            x = F.ret[m]
            return dict(n=int(len(x)), mean_bps=round(float(x.mean()), 1) if len(x) else None, t=round(rc.tstat_clustered(x, x.index), 2) if len(x) > 2 else None)
        tab = {p: {g: cell(pm & (F.g == g).to_numpy()) for g in ("low", "mid", "high", "missing")} for p, pm in pers.items()}
        x = book(W).reindex(base.index).fillna(0.0)
        g = paired_gain(base.to_numpy(), x.to_numpy())
        pv[name] = g["p_gain_le_0"]
        ce.TAKER = 0.0020
        res["signals"][name] = dict(entries=E["label"].value_counts().to_dict(), facts=tab, drop_high=dict(**stats(x), vs_f1=dict(**g, **{k: round(rc.sharpe(x[m(x)]) - rc.sharpe(base[m(base)]), 3) for k, m in MASKS.items()}), sharpe_taker_40bps=round(rc.sharpe(book(W, "taker")), 2)))
        print(name, res["signals"][name]["entries"], "\n  all", tab["all"], "\n  half1", {k: v["mean_bps"] for k, v in tab["half1"].items()}, "half2", {k: v["mean_bps"] for k, v in tab["half2"].items()}, "test", {k: v["mean_bps"] for k, v in tab["test"].items()}, "\n  drop_high", res["signals"][name]["drop_high"], flush=True)
    order, cut = sorted(pv, key=pv.get), 0
    for i, n in enumerate(order, 1):
        cut = i if pv[n] <= 0.20 * i / len(order) else cut
    for i, n in enumerate(order, 1):
        v = res["signals"][n]["drop_high"]["vs_f1"]
        res["signals"][n]["drop_high"]["passes"] = bool(i <= cut and pv[n] <= 0.10 and min(v["half1"], v["half2"], v["test"]) >= 0)
    print("passes", {n: v["drop_high"]["passes"] for n, v in res["signals"].items()}, "F1", res["f1"], "sanity", res["sanity_f1"], flush=True)
    (out / "crowd_forecast_f1.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
