"""POST-HOC diagnostics for the sideways carry study (written after the pre-registered run; not selectable evidence).

Reads leg_series.parquet + the frames cache produced by tools/agent_side_carry_study.py.
Usage: python tools/agent_side_carry_posthoc.py OUT_DIR FRAMES_CACHE
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_side_carry_study as st  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out, cache = Path(sys.argv[1]), Path(sys.argv[2])
    frames = st.load(cache)
    ser = pd.read_parquet(out / "leg_series.parquet")
    res = {"status": "POST_HOC_DIAGNOSTICS"}
    # 1) funding level (annualised Binance funding_7d at 00:00) by period and sideways state
    fl = {}
    for s in st.SYMS:
        d = st.daily(frames[s])
        f7a = d["funding_7d"] * 365 / 7 * 100
        sw = st.sideways(frames[s]).reindex(d.index).fillna(False)
        fl[s] = {p: dict(mean_pct=round(float(st.cutp(f7a, lo, hi).mean()), 2),
                         sideways_mean_pct=round(float(st.cutp(f7a[sw], lo, hi).mean()), 2),
                         non_sideways_mean_pct=round(float(st.cutp(f7a[~sw], lo, hi).mean()), 2),
                         share_ge5pct=round(float((st.cutp(f7a, lo, hi) >= 5).mean()), 3))
                 for p, (lo, hi) in st.PERIODS.items()}
    res["funding_7d_annualised"] = fl
    # 2) admitted legs: by-year, notional and margin-1.0 views, test correlations
    legs = {}
    base = ser[["A", "B", "C"]].mean(axis=1)
    for n, cap in (("CARRY_LONG_CARRY_NONE_t5", 1.5), ("PREM_MR_k1.0_H3", 1.0)):
        x = ser[n]
        y = {}
        for p, (lo, hi) in st.PERIODS.items():
            xs = st.cutp(x, lo, hi)
            y[p] = dict(capital_total_pct=round(float(((1 + xs).prod() - 1) * 100), 2),
                        notional_total_pct=round(float(((1 + xs * cap).prod() - 1) * 100), 2),
                        capital_margin1_total_pct=round(float(((1 + xs * cap / 2).prod() - 1) * 100), 2) if cap > 1 else None,
                        capital_annual_pct=round(float(xs.mean() * 365 * 100), 2),
                        corr_A=round(float(xs.corr(st.cutp(ser["A"], lo, hi))), 3),
                        corr_base=round(float(xs.corr(st.cutp(base, lo, hi))), 3))
        y["by_year_capital_pct"] = {str(k): round(float(((1 + g).prod() - 1) * 100), 2) for k, g in x.groupby(x.index.year)}
        legs[n] = y
    res["admitted_legs"] = legs
    (out / "side_carry_posthoc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
