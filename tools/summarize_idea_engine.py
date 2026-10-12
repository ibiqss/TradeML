"""Summarize tools/idea_engine_screen.py runs: per set A (2023-09..2026-10, real marks) vs B (2022-01..2023-08,
mark proxy); per-trade net bps through the funded engine, day-clustered t, BH over A.

usage: python tools/summarize_idea_engine.py RUNS.jsonl OUT.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

NORMAL = __import__("statistics").NormalDist()
MIN_TRADES = 30


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip()]
    A = {r["set"]: r for r in rows if r["window"] == "A"}
    B = {r["set"]: r for r in rows if r["window"] == "B"}
    measured = {k: v for k, v in A.items() if v.get("trades", 0) >= MIN_TRADES and v.get("t") is not None}
    p = {k: float(2 * (1 - NORMAL.cdf(abs(v["t"])))) for k, v in measured.items()}
    q = adjusted_pvalues(p, method="BH") if p else {}
    order = sorted(measured, key=lambda k: -measured[k]["t"])
    positive_both = [k for k in order if measured[k]["mean_net_bps"] > 0 and B.get(k, {}).get("mean_net_bps", -1) > 0]
    lines = ["# Önceki agent'ın fikirleri, bizim fonlanmış motorumuzda", "",
             "Profil: P1 profili + ölçüm ayarı (SCREEN_PROFILE): 10 000 USDT, 400 × 5 = 2 000 USDT pozisyon, en fazla 3 pozisyon, %2 mark stop, 5m stop modeli, gerçek funding; DD durdurmaları kapalı (ölçüm).",
             "A = 2023-09 → 2026-10 gerçek mark; B = 2022-01 → 2023-08 mark yerine işlem fiyatı. t = işlem ortalaması / güne göre kümelenmiş SE.", "",
             f"Ölçülen (A'da ≥ {MIN_TRADES} işlem): {len(measured)} küme; en iyi q_BH {min(q.values()):.3f}; iki pencerede de net pozitif: {len(positive_both)}." if q else "", "",
             "| küme | A işlem | A net bps/işlem | A t | A PF | A net USDT | A DD % | q_BH | B işlem | B net bps | B t |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in order:
        a, b = measured[k], B.get(k, {})
        bt = b.get("t")
        lines.append(f"| {k} | {a['trades']} | {a['mean_net_bps']:.1f} | {a['t']:.2f} | {a['pf'] if a['pf'] is None else round(a['pf'], 2)} | "
                     f"{a['net_usdt']:.0f} | {a['max_dd_pct']:.1f} | {q[k]:.3f} | {b.get('trades', '')} | "
                     f"{'' if b.get('mean_net_bps') is None else round(b['mean_net_bps'], 1)} | {'' if bt is None else round(bt, 2)} |")
    few = sorted(k for k, v in A.items() if k not in measured)
    lines += ["", f"A'da < {MIN_TRADES} işlem ya da hata: {len(few)} küme: " + ", ".join(few)]
    Path(sys.argv[2]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
