"""How much of CROWD-F1 / K2C4 is selection luck? (2026-10-30; research_core overfitting functions, cross-checked against pypbo)

1. DSR: probability that the true Sharpe beats what the best of N skill-less trials would show. The trial-Sharpe dispersion is taken from our
   own saved daily-signal studies (selection Sharpes of options / macro / newdata3 / spot whales / weekly xs rows), N = 20, 50, 100, 300.
2. Threshold selection: CROWD with |z24| thresholds 0.25 ... 1.50 (F1 = 0.75 was picked after seeing the data). PBO by CSCV (S = 16) and CPCV
   paths of "pick the best threshold on the train folds".
3. Paper: minimum track record (days) for 95 % confidence that the true Sharpe > 0, for the backtest Sharpe and haircut values.
Usage: python tools/overfit_audit.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

REP = ROOT / "analysis/reports"
STUDIES = [(REP / "crowd_risk_20261015/options_edge/options_edge.json", "standalone"), (REP / "crowd_risk_20261015/macro_attention/macro_attention_edge.json", "rows"),
           (REP / "crowd_risk_20261015/newdata3/newdata3_edge.json", "rows"), (REP / "crowd_risk_20261015/spot_whales/spot_whales_c3.json", "rows"),
           (REP / "weekly_xs_20261018/raw/weekly_xs.json", "tests")]
THRESHOLDS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def trial_sharpes():
    out = []
    for p, key in STUDIES:
        for r in json.loads(p.read_text(encoding="utf-8"))[key].values():
            s = (r.get("selection") or {}).get("sharpe")
            if s is not None and np.isfinite(s):
                out.append(float(s))
    return np.array(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    X = rc.sleeves("REAL_USDT_BNB")
    X = X[(X.index >= rc.SEL0) & (X.index < rc.END)]
    sel = X.index < rc.SEL1
    port = rc.combine(X, ("CROWD_F1", "K2C4"), sel)
    series = dict(CROWD_F1=X["CROWD_F1"], K2C4=X["K2C4"], PORTFOLIO_F1_K2C4=port)
    ts = trial_sharpes()
    sd_ann = float(ts.std(ddof=1))
    sd_obs = sd_ann / math.sqrt(365)
    res = dict(schema_version="overfit_audit_v1", trials=dict(n=int(len(ts)), sharpe_mean=round(float(ts.mean()), 2), sharpe_std_annual=round(sd_ann, 2)),
               sleeves={}, threshold_selection={}, min_track_record_days={})
    print(f"trial Sharpes from our studies: n {len(ts)}, mean {ts.mean():.2f}, std {sd_ann:.2f} (annual)", flush=True)
    for name, x in series.items():
        x = x.dropna()
        T, sr, sk, ku = rc._moments(x)
        r = dict(days=T, sharpe_annual=round(sr * math.sqrt(365), 2), skew=round(sk, 2), kurtosis=round(ku, 2), psr_vs_0=round(rc.psr(x), 4),
                 dsr={str(N): round(rc.dsr(x, N, sd_obs), 4) for N in (20, 50, 100, 300)},
                 sharpe_needed_to_beat_best_of_N={str(N): round(sd_ann * rc.expected_max(N), 2) for N in (20, 50, 100, 300)},
                 by_year={str(y): round(rc.sharpe(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        res["sleeves"][name] = r
        print(name, r, flush=True)
    M = pd.concat([rc.crowd(t, "REAL_USDT_BNB").rename(str(t)) for t in THRESHOLDS], axis=1)
    M = M[(M.index >= rc.SEL0) & (M.index < rc.END)].fillna(0.0)
    pb = rc.pbo_cscv(M.to_numpy(), S=16)
    cv = rc.cpcv_select(M.to_numpy(), n_folds=10, n_test_folds=2, embargo_size=2)
    res["threshold_selection"] = dict(
        thresholds=list(THRESHOLDS), full_sample_sharpe={c: round(rc.sharpe(M[c]), 2) for c in M}, pbo=round(pb["pbo"], 3), n_splits=pb["n_splits"],
        cpcv_path_sharpe=dict(median=round(float(np.median(cv["path_sharpes"])), 2), p10=round(float(np.quantile(cv["path_sharpes"], 0.1)), 2),
                              p90=round(float(np.quantile(cv["path_sharpes"], 0.9)), 2), n_paths=int(len(cv["path_sharpes"]))),
        picks=dict(zip(map(str, THRESHOLDS), map(int, cv["picks"]))))
    print("threshold selection", res["threshold_selection"], flush=True)
    xf = series["PORTFOLIO_F1_K2C4"].dropna()
    _, _, sk, ku = rc._moments(xf)
    for sa in (2.0, 1.5, 1.0, 0.7, 0.5):
        res["min_track_record_days"][str(sa)] = round(rc.min_trl(sa / math.sqrt(365), sk, ku, 0.0, 0.95))
    print("min track record (days, 95 %, portfolio moments):", res["min_track_record_days"], flush=True)
    (out / "overfit_audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
