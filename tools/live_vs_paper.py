"""Paper vs live (or dry) report for the CROWD executor (2026-10-23 audit U3). Standard library only, read-only.

Per decision day: the paper leg's daily net (legs/legs.json, leg A / B / F), the executor's equity change between the first runs of day D and
D+1 (STATE_LIVE/equity.jsonl), and per coin the paper weight next to the executor's planned target, why it differs (lot / min notional), and
how it was filled (limit / market / stop, fees) from the PLAN and order events. Writes STATE_LIVE/live_vs_paper.json and prints a table.
Usage: python3 live_vs_paper.py --live DIR --paper DIR [--leg A|B|F]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def report(live, paper, leg="A"):
    legs = json.loads((paper / "legs" / "legs.json").read_text(encoding="utf-8")) if (paper / "legs" / "legs.json").exists() else {"days": [], "ledger": {}}
    pday = {r["time"][:10]: r for r in legs.get("days", [])}
    pw = {}
    for x in legs.get("ledger", {}).get(leg, []):
        pw.setdefault(x["time"][:10], {})[x["symbol"]] = x
    eq = rows(live / "equity.jsonl")
    first = {}
    for e in eq:
        first.setdefault(e["at"][:10], e["equity"])
    ev = rows(live / "events.jsonl")
    plans = {e["day"][:10]: e for e in ev if e["kind"] == "PLAN"}
    fills = {}
    for e in ev:
        if e["kind"] in ("LIMIT", "MARKET", "STOPPED", "STOP_AT_PLACEMENT", "FLATTEN", "CLOSED_MANUAL", "CLOSED_FORCED", "CLOSED_UNKNOWN"):  # orders, stop triggers, outside closes
            fills.setdefault(e["at"][:10], []).append(f"{e.get('symbol', '')}:{e['kind']}")
    dry = json.loads((live / "dry_account.json").read_text(encoding="utf-8")) if (live / "dry_account.json").exists() else {}
    fees = {}
    for f in dry.get("fills", []):
        fees[f["at"][:10]] = fees.get(f["at"][:10], 0.0) + f["fee"]
    days = sorted(set(plans) | set(pday))
    out = []
    for i, d in enumerate(days):
        nxt = days[i + 1] if i + 1 < len(days) else None
        live_ret = (first[nxt] / first[d] - 1) if nxt and d in first and nxt in first and first[d] else None
        pr = pday.get(d)
        coins = {}
        for s, c in (plans.get(d, {}).get("coins") or {}).items():
            lw = c.get("w")
            coins[s] = dict(paper_w=(pw.get(d, {}).get(s) or {}).get("weight"), live_w=None if lw is None else round(lw, 4), target=c.get("target"),
                            why=c.get("why"))
        out.append(dict(day=d, paper_net_pct=None if not pr or pr.get("status") != "DONE" else round(pr[leg] * 100, 3),
                        live_ret_pct=None if live_ret is None else round(live_ret * 100, 3), fees=round(fees.get(d, 0.0), 4),
                        fills=fills.get(d, []), coins=coins))
    return dict(schema_version="live_vs_paper_v1", leg=leg, days=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--leg", default="A")
    a = ap.parse_args()
    res = report(Path(a.live), Path(a.paper), a.leg)
    for r in res["days"]:
        diff = [f"{s} paper {c['paper_w']} / canli {c['live_w']} hedef {c['target']}" + (f" ({c['why']})" if c["why"] else "")
                for s, c in r["coins"].items() if c["paper_w"] is not None and c["live_w"] is not None and (abs(c["paper_w"] - c["live_w"]) > 1e-9 or c["why"])]
        print(f"{r['day']}  paper {r['paper_net_pct']}%  canli {r['live_ret_pct']}%  ucret {r['fees']}  {' '.join(r['fills'])}  {' | '.join(diff)}")
    tmp = Path(a.live) / "live_vs_paper.json.tmp"
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(Path(a.live) / "live_vs_paper.json")


if __name__ == "__main__":
    main()
