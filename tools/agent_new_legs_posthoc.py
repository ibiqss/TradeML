"""POST-HOC diagnostics for agent_new_legs_20261013 (written after the pre-registered run's test results were seen).

Reads leg_series.parquet from the study output. Not selectable evidence.
Usage: python tools/agent_new_legs_posthoc.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_basket as cb  # noqa: E402

SEL0, SPLIT, END, L3 = cb.SEL0, cb.SPLIT, cb.END, cb.L3


def rep(d):
    return {p: (m["total_pct"], m["sharpe"], m["max_dd_pct"]) for p, m in
            (("selection", cb.metrics(d, SEL0, SPLIT)), ("test", cb.metrics(d, SPLIT, END)), ("last3m", cb.metrics(d, L3, END)))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    s = pd.read_parquet(out / "leg_series.parquet")
    s = s[(s.index >= SEL0) & (s.index < END)]
    base = s[["A", "B", "C"]].mean(axis=1)
    sd0 = base[base.index < SPLIT].std()
    res = {"_status": "POST_HOC_NOT_SELECTABLE", "EW(A+B+C)": rep(base)}
    combos = {
        "+CARRY_open5 (1/4)": ["CARRY_open5"],
        "+LIQ_REV_k2.0_H3 (1/4)": ["LIQ_REV_k2.0_H3"],
        "+ARCH_CARRY (1/4)": ["ARCH_CARRY"],
        "+VRP_FADE_72h (1/4)": ["VRP_FADE_72h"],
        "+LIQ_REV+CARRY_open5 (carry de-duplicated, 1/5)": ["LIQ_REV_k2.0_H3", "CARRY_open5"],
        "+LIQ_REV+CARRY_open5+VRP_FADE_72h (de-dup, next eligible, 1/6)": ["LIQ_REV_k2.0_H3", "CARRY_open5", "VRP_FADE_72h"],
    }
    for name, legs in combos.items():
        d = s[["A", "B", "C"] + legs].mean(axis=1)
        k = float(sd0 / d[d.index < SPLIT].std())
        res[name] = dict(unscaled=rep(d), mult=round(k, 2), scaled_to_base_vol=rep(d * k))
    # sign of test-period Sharpe gain for the pre-registered basket, by calendar quarter
    pre = s[["A", "B", "C", "LIQ_REV_k2.0_H3", "CARRY_open5", "ARCH_CARRY"]].mean(axis=1)
    pre = pre * float(sd0 / pre[pre.index < SPLIT].std())
    t = pd.DataFrame(dict(base=base, new=pre))
    t = t[t.index >= SPLIT]
    res["test_by_quarter_pct(base,new_scaled)"] = {str(q): (round(float(((1 + g.base).prod() - 1) * 100), 1), round(float(((1 + g.new).prod() - 1) * 100), 1))
                                                   for q, g in t.groupby(t.index.to_period("Q"))}
    (out / "new_legs_posthoc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
