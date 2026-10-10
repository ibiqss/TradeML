"""EXPLORATION: does the entry-time market context separate better from worse TREND trades? (not evidence)

Uses the ACTUAL closed TREND trades of a registered run (no new trades are
simulated). Each preregistered binary split below divides those trades by a
context known at the signal close; the two groups' mean net return (bps of
entry notional) are compared with a two-sided Welch t-test, BH-corrected over
all splits. A surviving split may become a filter of a NEW registered
candidate; it is never applied to the registered run.

Usage: python tools/trend_context_conditioning.py RESULT_JSON OUT_DIR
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
from mechanism_screen_2023 import SYMBOLS, load  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

NORMAL = __import__("statistics").NormalDist()


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 10 or len(b) < 10:
        return None
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = (a.mean() - b.mean()) / se if se > 0 else 0.0
    return t, 2 * (1 - NORMAL.cdf(abs(t)))


def main():
    result_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    result = json.loads(result_path.read_text(encoding="utf-8"))
    engine = json.loads((ROOT / result["execution_artifacts"]["execution"]["path"]).read_text(encoding="utf-8"))["economic_engine_result"]
    trades = [t for t in engine["trades"] if t["component_id"] in ("TREND_LONG", "TREND_SHORT") and t["outcome_available_at"] >= "2023-12-08"]
    prices, funding, metrics, _ = load()
    closes = {s: prices[s]["close"] for s in SYMBOLS}
    sign30 = {s: np.sign(c / c.shift(720) - 1) for s, c in closes.items()}
    rows = []
    for t in trades:
        s, side = t["symbol"], 1 if t["side"] == "LONG" else -1
        at = pd.Timestamp(t["signal_time"])  # signal bar (known at its close)
        c = closes[s]
        vol = c.pct_change().rolling(720).std()
        strength = abs(c.pct_change(720)) / (vol * math.sqrt(720))
        rate = funding[s].rolling(21, min_periods=21).mean()
        rate_at = rate[rate.index <= at + pd.Timedelta(hours=1)].iloc[-1] if (rate.index <= at + pd.Timedelta(hours=1)).any() else np.nan
        oi = metrics[s]["sum_open_interest"]
        high, low = prices[s]["high"].rolling(2160).max(), prices[s]["low"].rolling(2160).min()
        rows.append(dict(
            net_bps=t["net_return_bps"], symbol=s, side=side,
            breadth_all_agree=all(sign30[o].loc[at] == side for o in SYMBOLS),
            btc_agrees=None if s == "BTC" else bool(sign30["BTC"].loc[at] == side),
            calm_vol=bool(vol.loc[at] <= vol.rolling(4320, min_periods=2160).median().loc[at]),
            strong_trend=float(strength.loc[at]),
            pays_funding=None if np.isnan(rate_at) or rate_at == 0 else bool(np.sign(rate_at) == side),
            oi_confirms=bool(np.sign(oi.loc[at] / oi.shift(720).loc[at] - 1) == side) if pd.notna(oi.shift(720).loc[at]) else None,
            near_extreme=bool((c.loc[at] / high.loc[at] >= .9) if side == 1 else (c.loc[at] / low.loc[at] <= 1.1)),
            short_term_agrees=bool(np.sign(c.loc[at] / c.shift(168).loc[at] - 1) == side)))
    frame = pd.DataFrame(rows)
    median_strength = frame["strong_trend"].median()
    frame["strong_trend"] = frame["strong_trend"] >= median_strength
    splits = {
        "S1_breadth_all_three_agree": "breadth_all_agree", "S2_btc_trend_agrees_alts": "btc_agrees", "S3_calm_volatility": "calm_vol",
        "S4_trend_strength_above_median": "strong_trend", "S5_trend_pays_funding": "pays_funding", "S6_oi_rises_with_trend": "oi_confirms",
        "S7_within_10pct_of_90d_extreme": "near_extreme", "S8_7d_return_agrees": "short_term_agrees"}
    results = []
    for name, column in splits.items():
        sub = frame.dropna(subset=[column])
        yes, no = sub.loc[sub[column].astype(bool), "net_bps"], sub.loc[~sub[column].astype(bool), "net_bps"]
        test = welch(yes, no)
        results.append(dict(split=name, n_true=len(yes), n_false=len(no), mean_true_bps=float(yes.mean()) if len(yes) else None,
                            mean_false_bps=float(no.mean()) if len(no) else None, t=None if test is None else test[0],
                            p_value=1.0 if test is None else test[1],
                            net_usdt_true=None, status="MEASURED" if test else "TOO_FEW"))
    q = adjusted_pvalues({r["split"]: r["p_value"] for r in results}, method="BH")
    for r in results:
        r["q_bh"] = q[r["split"]]
    results.sort(key=lambda r: r["p_value"])
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema_version="trend_context_conditioning_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                   source_result=str(result_path), trend_trades=len(frame), median_trend_strength=median_strength,
                   overall_mean_net_bps=float(frame["net_bps"].mean()), results=results)
    (out / "trend_context_conditioning.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    lines = [f"# TREND trades by entry context ({len(frame)} trades, mean net {frame['net_bps'].mean():.1f} bps)", "",
             "| split | n yes | n no | mean yes bps | mean no bps | t | q_BH |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        if r["status"] != "MEASURED":
            lines.append(f"| {r['split']} | {r['n_true']} | {r['n_false']} | | | | too few |")
            continue
        lines.append(f"| {r['split']} | {r['n_true']} | {r['n_false']} | {r['mean_true_bps']:.1f} | {r['mean_false_bps']:.1f} | {r['t']:.2f} | {r['q_bh']:.3f} |")
    (out / "trend_context_conditioning.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
