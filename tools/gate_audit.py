"""Read-only gate audit: inventory of hard-coded acceptance thresholds and stage attrition of past screens.

Usage: python tools/gate_audit.py OUT_DIR
Scans tools/, analysis/ and research/ Python sources (archive/ excluded) for t-stat, count, FDR, Sharpe/PF and
OOS-sign gates; recomputes stage-by-stage attrition from saved screen outputs. Changes nothing.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDEAS = ROOT / "analysis/strategy_factory/ideas"
CATS = {
    "t_stat": re.compile(r"(\bt\b|_t\b|t_stat|tstat|\"t\"\]|'t'\]|alpha_t|train_t|t_week|t_clustered|weekly_ic_t)[^\n]{0,30}(>=|>)\s*[1-9](\.\d+)?\b"),
    "min_count": re.compile(r"(MIN_[A-Z_]*(TRADES|EVENTS|TRAIN|LEAF|ROWS)[A-Z_]*\s*=\s*\d+|(trades|trade_count|events|\"n\"|'n'|sel_trades|train_trades|days_train)[\"'\]\)]*\s*(or 0\)?\s*)?>=\s*\d{1,3}\b)"),
    "fdr_q": re.compile(r"q(_bh|_by|v)?[^\n]{0,25}<=\s*0?\.\d+"),
    "sharpe_pf": re.compile(r"(MIN_PF\s*=|\bpf\b[^\n]{0,10}>=\s*\d|sharpe[\"'\]\)]*\s*(>=|>)\s*\d)"),
    "random_percentile": re.compile(r"(MIN_RANDOM_PCTL|p90|share_ge_real[^\n]{0,10}<=)"),
}


def scan():
    rows = []
    for base in ("tools", "analysis", "research"):
        for p in (ROOT / base).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if "/archive/" in rel or rel.startswith("archive"):
                continue
            try:
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                for cat, rx in CATS.items():
                    if rx.search(line):
                        rows.append(dict(file=rel, line=i, category=cat, code=line.strip()[:220]))
    return rows


def seq(rows, gates):
    """Sequential survivors per gate and the count of rows each gate alone would reject."""
    alive, out = list(rows), []
    for name, fn in gates:
        alone = sum(not fn(r) for r in rows)
        alive = [r for r in alive if fn(r)]
        out.append(dict(gate=name, survivors_after=len(alive), rejects_if_alone=alone))
    return dict(candidates=len(rows), stages=out)


def attrition():
    res = {}
    ind = json.loads((IDEAS / "indicator_sweep_20261012/indicator_sweep.json").read_text(encoding="utf-8"))["rows"]
    res["indicator_sweep (tools/indicator_sweep.py:250)"] = seq(ind, [
        ("alpha_t >= 2", lambda r: r["alpha_t"] >= 2), ("q_bh <= 0.10", lambda r: r["q_bh"] <= .10),
        ("both halves alpha > 0 and Sharpe > 0", lambda r: all(r["halves"][h]["alpha_bps_day"] > 0 and r["halves"][h]["sharpe"] > 0 for h in r["halves"]))])
    combo = json.loads((IDEAS / "combo_context_20261012/combo_context_A.json").read_text(encoding="utf-8"))
    combo = [r for r in combo if r.get("t") is not None]
    res["combo_context A (tools/combo_context_study.py:251-253)"] = seq(combo, [
        ("t > 0", lambda r: r["t"] > 0), ("q_bh <= 0.10", lambda r: r["q_bh"] <= .10),
        ("each half >= 15 events", lambda r: all(v["events"] >= 15 for v in r["halves"].values())),
        ("each half net > 0 and excess > 0", lambda r: all((v["net_bps"] or -1) > 0 and (v["excess_bps"] or -1) > 0 for v in r["halves"].values()))])
    c5 = json.loads((IDEAS / "crowd_5m_20261014/crowd_5m.json").read_text(encoding="utf-8"))["cells"]
    res["crowd_5m (tools/crowd_5m.py:84)"] = seq(c5, [
        ("selection net > 0 (taker)", lambda r: r["taker"]["selection"]["net_bps"] > 0), ("selection t >= 2", lambda r: r["taker"]["selection"]["t"] >= 2),
        ("test net > 0", lambda r: r["taker"]["test"]["net_bps"] > 0)])
    les = json.loads((IDEAS / "lessons40_20261013/lessons.json").read_text(encoding="utf-8"))["hypotheses"]
    les = [dict(v, key=k) for k, v in les.items()]
    res["lessons40 (tools/lessons40.py:121)"] = seq(les, [
        ("n >= 20", lambda r: r["test"].get("n", 0) >= 20), ("net > 0", lambda r: (r["test"].get("net_bps") or 0) > 0),
        ("t >= 2", lambda r: (r["test"].get("t") or 0) >= 2), ("q_bh <= 0.10", lambda r: r["q_bh"] is not None and r["q_bh"] <= .10)])
    gross = [r for r in combo if (r.get("net_bps") or -1) > 0]
    res["combo_context A positive-net cells (diagnostic)"] = dict(
        count=len(gross), cells=[dict(state=r["state"], horizon=r["horizon"], events=r["events"], net_bps=r["net_bps"], t=r["t"], q_bh=r["q_bh"]) for r in gross])
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rows = scan()
    by_dir = defaultdict(Counter)
    for r in rows:
        top = "/".join(r["file"].split("/")[:2]) if r["file"].startswith("analysis/") else r["file"].split("/")[0]
        by_dir[top][r["category"]] += 1
    min_counts = Counter()
    for r in rows:
        if r["category"] == "min_count":
            m = re.search(r"(>=|=)\s*(\d{1,3})\b", r["code"])
            if m:
                min_counts[int(m.group(2))] += 1
    rep = dict(schema_version="gate_audit_v1", status="READ_ONLY_AUDIT", total_hits=len(rows),
               hits_by_area={k: dict(v) for k, v in sorted(by_dir.items())}, min_count_threshold_values=dict(sorted(min_counts.items())),
               active_campaign_gates=[r for r in rows if r["file"].startswith("tools/")], attrition=attrition())
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_inventory_full.json").write_text(json.dumps(dict(rows=rows), indent=1), encoding="utf-8")
    (out / "gate_audit.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("total_hits", "hits_by_area", "min_count_threshold_values")}, indent=1))
    print(json.dumps(rep["attrition"], indent=1)[:4000])


if __name__ == "__main__":
    main()
