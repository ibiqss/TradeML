"""Does picking 'consistent' alts (positive every past year) give a better next-year CROWD basket? Yearly walk-forward 2024/2025/2026.

Plan: analysis/reports/crowd_risk_20261015/PLAN_consistent_coins.md (written before results).
Usage: python tools/crowd_consistent.py OUT_DIR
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
import crowd_multicoin as cm  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402


def sh(x):
    x = x.dropna()
    return float(x.mean() / x.std() * math.sqrt(365)) if len(x) > 30 and x.std() > 0 else float("nan")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    cm.XSNAP = cm.XSNAP_OLD = s20.XS
    grid = lab.grid
    V = cv.variants()
    btc_w = pd.Series(V["BASE"](lab.fr["BTC"]), index=grid)
    books = {"OWN": {}, "BTCSIG_BTCREG": {}}
    for s in s20.ALTS:
        f = cm.new_frame(s, grid)
        valid = f["global_ls_z"].notna().groupby(f.index.floor("D")).any()
        for k, w in (("OWN", V["BASE"](f)), ("BTCSIG_BTCREG", btc_w.to_numpy())):
            b = s20.win(s20.alt_book(f, w, cv.COST), sr.START, sr.END)
            books[k][s] = b.where(valid.reindex(b.index).fillna(False))  # NaN before the coin's crowd data exists
    rng = np.random.default_rng(20261016)
    res = dict(schema_version="crowd_consistent_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", signals={})
    for k, bk in books.items():
        B = pd.DataFrame(bk)
        years, parts = {}, {"CONSISTENT": [], "BEST": [], "ALL": []}
        rand_parts = []
        for Y in (2024, 2025, 2026):
            t0, t1 = pd.Timestamp(f"{Y}-01-01", tz="UTC"), min(pd.Timestamp(f"{Y + 1}-01-01", tz="UTC"), sr.END)
            past, nxt = B[B.index < t0], B[(B.index >= t0) & (B.index < t1)]
            elig, past_sh, yearly = [], {}, {}
            for s in B.columns:
                ys = {y: past[s][past.index.year == y] for y in range(2022, Y)}
                full = [y for y, x in ys.items() if x.notna().sum() >= 300]
                if len(full) >= 2:
                    elig.append(s)
                    past_sh[s] = sh(past[s])
                    yearly[s] = {y: round(sh(ys[y]), 2) for y in full}
            cons = [s for s in elig if all(v > 0 for v in yearly[s].values()) and past_sh[s] >= 0.5]
            n = len(cons)
            best = sorted(elig, key=lambda s: -past_sh[s])[:n] if n else []
            nx_sh = {s: sh(nxt[s]) for s in elig}
            rho = float(pd.Series(past_sh).rank().corr(pd.Series(nx_sh).rank())) if len(elig) > 3 else float("nan")
            row = dict(eligible=elig, consistent=cons, best=best, rank_corr_past_vs_next=round(rho, 2),
                       past_yearly={s: yearly[s] for s in cons}, next_sharpe={s: round(v, 2) for s, v in nx_sh.items()})
            for name, mem in (("CONSISTENT", cons), ("BEST", best), ("ALL", elig)):
                x = nxt[mem].mean(axis=1) if mem else pd.Series(0.0, index=nxt.index)
                parts[name].append(x)
                row[name] = dict(sharpe=round(sh(x), 2), total_pct=round(float(((1 + x.fillna(0)).prod() - 1) * 100), 1))
            draws = []
            for _ in range(2000):
                mem = list(rng.choice(elig, size=n, replace=False)) if n else []
                draws.append(nxt[mem].mean(axis=1) if mem else pd.Series(0.0, index=nxt.index))
            rand_parts.append(draws)
            row["random_p_year"] = float(np.mean([sh(d) >= row["CONSISTENT"]["sharpe"] for d in draws])) if n else None
            years[str(Y)] = row
            print(f"{k} {Y}: eligible {len(elig)} consistent {cons} | CONS {row['CONSISTENT']} BEST {row['BEST']} ALL {row['ALL']} | rho {row['rank_corr_past_vs_next']}", flush=True)
        comb = {name: pd.concat(p) for name, p in parts.items()}
        comb_sh = {name: round(sh(x), 2) for name, x in comb.items()}
        rand_comb = [sh(pd.concat([rand_parts[i][j] for i in range(3)])) for j in range(2000)]
        p = float(np.mean([r >= comb_sh["CONSISTENT"] for r in rand_comb]))
        wins = sum(years[y]["CONSISTENT"]["sharpe"] >= years[y]["ALL"]["sharpe"] for y in years)
        ok = bool(comb_sh["CONSISTENT"] > comb_sh["ALL"] and p <= 0.10 and wins >= 2)
        res["signals"][k] = dict(years=years, combined_sharpe=comb_sh, random_p_combined=round(p, 3), years_consistent_ge_all=wins, works=ok)
        print(f"{k} combined {comb_sh} | random p {p:.3f} | years CONS>=ALL {wins}/3 | works {ok}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_consistent.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
