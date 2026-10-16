"""Post-hoc robustness of the one accepted newdata2 variant (OC_FEES raw, high BTC fees -> bigger CROWD positions).

Labelled post-hoc (after PLAN_newdata2_sizing.md results): per-year Sharpe vs M, circular-shift null (300 random shifts of the fee
series, >= 90 days), correlation with the volume-spike percentile (S_VOL input), threshold/multiplier plateau.
Usage: python tools/crowd_newdata2_check.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_newdata2 as nd  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
from crowd_sizing import pct  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    fee = nd.variables(lab)["OC_FEES"]["BTC"]
    p = pct(fee)

    def book(pp, thr=sr.CENTER["thr"], mu=sr.CENTER["mults"]):
        parts = []
        for s in ca.REF:
            m = sr.m2(pp, thr, mu) if pp is not None else 1.0
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * m, pd.Series(1 / 3, index=lab.days), "maker", lab.wins.get(s))
            parts.append(n[(n.index >= sr.START) & (n.index < sr.END)])
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    M, F = book(None), book(p)
    res = dict(schema_version="crowd_newdata2_check_v1", status="POST_HOC", M=nd.stats(M), OC_FEES=nd.stats(F))
    res["yearly"] = {str(y): dict(M=nd.sh(M[M.index.year == y]), OC_FEES=nd.sh(F[F.index.year == y])) for y in range(2022, 2027)}
    print("yearly", res["yearly"], flush=True)
    rng = np.random.default_rng(20261016)
    vals = fee.to_numpy()
    null = []
    for _ in range(300):
        k = int(rng.integers(90, len(vals) - 90))
        sh_ = pd.Series(np.roll(vals, k), index=fee.index)
        x = book(pct(sh_))
        null.append((nd.sh(x[x.index < nd.SEL1]), nd.sh(x[x.index >= nd.SEL1]), nd.sh(x)))
    null = np.array(null)
    obs = res["OC_FEES"]
    res["shift_null"] = dict(n=len(null), p_sel=float((null[:, 0] >= obs["sel"]).mean()), p_m11=float((null[:, 1] >= obs["m11"]).mean()),
                             p_all=float((null[:, 2] >= obs["all"]).mean()), p_both=float(((null[:, 0] >= obs["sel"]) & (null[:, 1] >= obs["m11"])).mean()),
                             null_median_all=float(np.median(null[:, 2])))
    print("shift null", res["shift_null"], flush=True)
    res["corr_with_volume_pct"] = {s: round(float(pd.concat([p, lab.vol_p[s]], axis=1).corr().iloc[0, 1]), 3) for s in ca.REF}
    res["corr_with_btc_rv"] = round(float(pd.concat([p, pct(lab.fr["BTC"]["close"].reindex(lab.days).pct_change().rolling(30).std())], axis=1)
                                          .corr().iloc[0, 1]), 3)
    print("corr volume", res["corr_with_volume_pct"], "corr rv", res["corr_with_btc_rv"], flush=True)
    plateau = {}
    for thr, mu in itertools.product(((0.3, 0.7), (1 / 3, 2 / 3), (0.4, 0.6)), ((0.5, 1.5), (0.6, 1.4), (0.75, 1.25))):
        x = book(p, thr, mu)
        plateau[f"thr{thr[0]:.2f}|m{mu[0]}"] = nd.stats(x)
    res["plateau"] = plateau
    print("plateau", {k: v["all"] for k, v in plateau.items()}, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_newdata2_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
