"""F1 with ETH / SOL trades gated on a same-side BTC crowd signal (plan analysis/reports/f1_btc_gate_20261126/PLAN_f1_btc_gate.md).
Usage: py tools/f1_btc_gate.py [--no-ledger]
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/f1_btc_gate_20261126/PLAN_f1_btc_gate.md"
OUT = ROOT / "analysis/reports/f1_btc_gate_20261126"
COINS = ("BTC", "ETH", "SOL")


def gate(W):
    """Keep ETH / SOL targets only when BTC's F1 target is non-zero and on the same side (same decision day)."""
    b = np.sign(W["BTC"])
    out = {"BTC": W["BTC"]}
    for s in ("ETH", "SOL"):
        ok = (b != 0) & (np.sign(W[s]) == b)
        out[s] = W[s].where(ok, 0.0)
    return out


def perf(x):
    x = pd.Series(x).dropna()
    eq = (1 + x).cumprod()
    return dict(total_pct=float((eq.iloc[-1] - 1) * 100), dd_pct=float((eq / eq.cummax().clip(lower=1) - 1).min() * 100), sharpe=rc.sharpe(x))


def run(ledger=True):
    import f1_fund_oi as fo
    from research_eval import overlay_paired_gain
    rc.use_costs()
    L = rc.lab()
    days = L.days
    W = {s: rc.crowd_targets(s, 0.75).reindex(days).fillna(0.0) for s in COINS}
    Wg = gate(W)
    base, per = fo.book(W)
    gated, perg = fo.book(Wg)
    m = (base.index >= rc.SEL0) & (base.index < rc.END)
    b, g = base[m], gated.reindex(base.index).fillna(0.0)[m]
    paired = overlay_paired_gain(b, g)["sharpe"]
    gains = {n: float(rc.sharpe(g[(g.index >= a) & (g.index < z)]) - rc.sharpe(b[(b.index >= a) & (b.index < z)])) for n, a, z in rc.PERIODS}
    ok = paired["gain"] > 0 and paired["p_gain_le_0"] <= 0.10 and all(gains[n] >= 0 for n in ("half1", "half2", "test"))
    res = dict(plan=PLAN, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), status="PAPER-IZLEME" if ok else "RED",
               F1=perf(b), BTC_GATE=perf(g), paired=paired, period_gain=gains)

    A = rc.crowd(0.5)
    sel = A[(A.index >= rc.SEL0) & (A.index < rc.SEL1)]
    dvt = (sel.std() / A.rolling(60, min_periods=30).std().shift(1)).clip(0.25, 2).reindex(base.index).fillna(1.0)
    res["G"] = dict(base=perf((base * dvt)[m]), gated=perf((gated.reindex(base.index).fillna(0) * dvt)[m]))

    split = {}
    for s in ("ETH", "SOL"):
        r = per[s].reindex(base.index).fillna(0.0)[m] * 3  # full-size coin book
        rg = perg[s].reindex(base.index).fillna(0.0)[m] * 3
        active = W[s].reindex(base.index).fillna(0.0)[m] != 0
        conf = Wg[s].reindex(base.index).fillna(0.0)[m] != 0
        split[s] = dict(alone=perf(r), alone_gated=perf(rg), active_days=int(active.sum()), confirmed_days=int(conf.sum()),
                        sum_pct_confirmed=float(r[conf].sum() * 100), sum_pct_unconfirmed=float(r[active & ~conf].sum() * 100),
                        mean_bps_confirmed=float(r[conf].mean() * 1e4) if conf.any() else None,
                        mean_bps_unconfirmed=float(r[active & ~conf].mean() * 1e4) if (active & ~conf).any() else None)
    res["coin_split"] = split

    if ledger:
        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        append_ledger(LEDGER, dict(at=res["generated_at"], name="F1_BTC_GATE", family="f1_btc_gate_v1", source="crowd_overlay", plan=PLAN,
                                   code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=1,
                                   posthoc=True, trades=None, sharpe=round(res["BTC_GATE"]["sharpe"], 2), p=paired["p_gain_le_0"], q=paired["p_gain_le_0"],
                                   dsr=None, status=res["status"], flags=["OVERLAY_OF_F1", "DATA_SEEN"]))
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    (OUT / "raw/f1_btc_gate.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(dict(F1=b, BTC_GATE=g)).to_csv(OUT / "raw/f1_btc_gate_daily.csv")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(ledger="--no-ledger" not in sys.argv), indent=1, default=lambda v: round(float(v), 3)))
