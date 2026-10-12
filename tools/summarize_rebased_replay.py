"""Summarize tools/replay_registered_rules.py --rebased output (diagnostic, not evidence).

For each program: the never-measured period before its registered window ("unseen") and the
registered window, per-trade net bps with a plain per-trade t (non-overlapping per symbol, but
concurrent symbols are correlated: a screen, not a test), and whether both segments are positive. BH over the unseen-period p-values of
programs with >= MIN_TRADES unseen trades.

usage: python tools/summarize_rebased_replay.py replay.jsonl OUT.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

MIN_TRADES = 30
NORMAL = __import__("statistics").NormalDist()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    ok = [r for r in rows if "error" not in r]
    errors = [r for r in rows if "error" in r]
    stats = []
    for r in ok:
        u, s = r["unseen_before_registration"], r["registered_window"]
        if not u["trades"]:
            continue
        t = u.get("t") or 0.0
        stats.append(dict(experiment=r["experiment"], unseen=u, seen=s, t_unseen=t,
                          p=float(2 * (1 - NORMAL.cdf(abs(t)))) if u["trades"] >= MIN_TRADES else 1.0,
                          both_positive=bool(u["net_bps"] > 0 and s["net_bps"] > 0)))
    q = adjusted_pvalues({x["experiment"]: x["p"] for x in stats}, method="BH") if stats else {}
    for x in stats:
        x["q"] = q[x["experiment"]]
    stats.sort(key=lambda x: -(x["unseen"]["mean_net_bps"] or -1e9) if x["unseen"]["trades"] >= MIN_TRADES else 1e9)
    positive_both = [x for x in stats if x["both_positive"] and x["unseen"]["trades"] >= MIN_TRADES]
    lines = ["# Önceki agent'ın programları yeni motorda (5m stop, snapshot verisi)", "",
             f"Program: {len(rows)} (hata {len(errors)}); görülmemiş dönemde >= {MIN_TRADES} işlem: "
             f"{sum(x['unseen']['trades'] >= MIN_TRADES for x in stats)}; iki dönemde de net pozitif: {len(positive_both)}.", "",
             "| program | görülmemiş işlem | görülmemiş net bps/işlem | t | görülmemiş PF | kayıtlı dönem işlem | kayıtlı net bps/işlem | ikisi + | q |",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for x in stats[:40]:
        u, s = x["unseen"], x["seen"]
        lines.append(f"| {x['experiment']} | {u['trades']} | {u['mean_net_bps']} | {x['t_unseen']:.2f} | {u['pf']} | {s['trades']} | {s['mean_net_bps']} | "
                     f"{x['both_positive']} | {x['q']:.3f} |")
    if errors:
        lines += ["", "Hatalar:"] + [f"- {r['experiment']}: {r['error'][:160]}" for r in errors[:30]]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:50]))


if __name__ == "__main__":
    main()
