"""Post-hoc robustness for H4 (CROWD_MA200 flat on macro event days). Not part of the pre-registered picks.

Placebo: zero A's daily PnL on weekday-matched random non-event days (each event day replaced by a random day with the same
weekday within +-60 days, not within 1 day of an event); compare the Sharpe / max-DD gain against the real event-day mask
(same zeroing approximation, i.e. ignoring the extra flatten/re-enter cost that the real H4 book pays).

Usage: python tools/agent_macro_posthoc.py OUT_DIR
"""
from __future__ import annotations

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
import crowd_basket as cb  # noqa: E402
from agent_macro_study import PERIODS, load_events  # noqa: E402

DRAWS, SEED = 1000, 20261013


def sh_dd(x):
    eq = (1 + x).cumprod()
    return float(x.mean() / x.std() * math.sqrt(365)), float((eq / eq.cummax() - 1).min() * 100)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    A = cb.daily_book(frames, cb.crowd_ma200)
    ev = load_events()
    ev_days = pd.DatetimeIndex(pd.to_datetime(ev["event_date"]).dt.tz_localize("UTC"))
    kinds = pd.Series(ev["kind"].to_numpy(), index=ev_days)
    res = {}
    for pk in ("selection", "test_11m", "last_3m"):
        a, b = PERIODS[pk]
        x = A[(A.index >= a) & (A.index < b)]
        on = x.index.isin(ev_days)
        base = sh_dd(x)
        real = sh_dd(x.where(~on, 0.0))
        r = dict(base_sharpe_dd=[round(v, 3) for v in base], event_masked_sharpe_dd=[round(v, 3) for v in real],
                 n_event_days=int(on.sum()), event_day_mean_bps=round(float(x[on].mean() * 1e4), 2),
                 other_day_mean_bps=round(float(x[~on].mean() * 1e4), 2),
                 event_day_t=round(float(x[on].mean() / (x[on].std() / math.sqrt(on.sum()))), 2) if on.sum() > 2 else None,
                 by_kind={k: dict(n=int(x.index.isin(kinds[kinds == k].index).sum()),
                                  mean_bps=round(float(x[x.index.isin(kinds[kinds == k].index)].mean() * 1e4), 2)) for k in ("FOMC", "CPI")})
        if pk == "selection":
            rng = np.random.default_rng(SEED)
            evd = x.index[on]
            excl = set()
            for d in ev_days:
                for k in (-1, 0, 1):
                    excl.add(d + pd.Timedelta(days=k))
            cand = [d for d in x.index if d not in excl]
            cand_by_wd = {w: np.array([d for d in cand if d.dayofweek == w]) for w in range(7)}
            gains_sh, gains_dd, both = [], [], 0
            for _ in range(DRAWS):
                pick = []
                for d in evd:
                    pool = cand_by_wd[d.dayofweek]
                    pool = pool[(pool >= d - pd.Timedelta(days=60)) & (pool <= d + pd.Timedelta(days=60))]
                    pick.append(rng.choice(pool))
                s, dd = sh_dd(x.where(~x.index.isin(pd.DatetimeIndex(pick)), 0.0))
                gains_sh.append(s - base[0])
                gains_dd.append(dd - base[1])
                both += (s >= real[0]) and (dd >= real[1])
            gains_sh, gains_dd = np.array(gains_sh), np.array(gains_dd)
            r["placebo"] = dict(draws=DRAWS, real_sharpe_gain=round(real[0] - base[0], 3), real_dd_gain=round(real[1] - base[1], 2),
                                placebo_sharpe_gain_mean=round(float(gains_sh.mean()), 3), placebo_sharpe_gain_p95=round(float(np.quantile(gains_sh, 0.95)), 3),
                                p_sharpe_gain=round(float((gains_sh >= real[0] - base[0]).mean()), 3),
                                p_dd_gain=round(float((gains_dd >= real[1] - base[1]).mean()), 3),
                                p_both=round(both / DRAWS, 3))
        res[pk] = r
        print(pk, json.dumps(r), flush=True)
    (out / "agent_macro_posthoc_h4.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
