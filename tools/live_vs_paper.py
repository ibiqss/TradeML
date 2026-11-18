"""Compare a selected paper leg with account equity and recorded executions by UTC day.

Order submissions and confirmed fills are separate. Live execution data is scoped to the
exchange journal's symbol and timestamps. A missing source is reported as unknown.
The selected paper leg is a comparator; account equity can span several live strategies.
Usage: python3 live_vs_paper.py --live DIR --paper DIR [--leg G]
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def paired_sol(legs, fleet):
    """SOL contributions in the existing paper ledger. Require timely F and G plans for each forward day."""
    plans, nets = {}, {}
    for leg in ("F", "G"):
        plans[leg] = {}
        for e in rows(fleet / f"{leg}_200" / "events.jsonl"):
            if e.get("kind") == "PLAN":
                d, at = e["day"][:10], e["at"]
                plans[leg][d] = min(at, plans[leg].get(d, at))
        nets[leg] = {}
        for r in legs.get("ledger", {}).get(leg, []):
            if r["symbol"] == "SOL" and r["status"] == "DONE":
                d = r["time"][:10]
                if d in nets[leg]:
                    raise ValueError(f"duplicate SOL {leg} ledger row on {d}")
                nets[leg][d] = r["net_pct"]
    first_plan = {k: min(p.values(), default=None) for k, p in plans.items()}
    cutoff = max(first_plan.values()) if all(first_plan.values()) else None
    common = sorted(nets["F"].keys() & nets["G"].keys())
    days, skipped = [], []
    for d in common:
        start = d + "T00:00:00Z"
        if not cutoff or start <= cutoff:
            continue
        if not all(start <= plans[k].get(d, "") <= d + "T01:00:00Z" for k in plans):
            skipped.append(d)
            continue
        days.append(dict(day=d, F=nets["F"][d], G=nets["G"][d]))
    metrics = {}
    for k in plans:
        equity = peak = 1.0
        dd = 0.0
        for r in days:
            equity *= 1 + r[k] / 100
            peak = max(peak, equity)
            dd = max(dd, 1 - equity / peak)
        metrics[k] = dict(net_pct=round(100 * (equity - 1), 4), max_dd_pct=round(100 * dd, 4)) if days else None
    return dict(first_plan=first_plan, paired_done_days=len(common), days=days, missing_timely_plan=skipped,
                unpaired_done_days=sorted(nets["F"].keys() ^ nets["G"].keys()), metrics=metrics)


def report(live, paper, leg="A"):
    legs = json.loads((paper / "legs" / "legs.json").read_text(encoding="utf-8")) if (paper / "legs" / "legs.json").exists() else {"days": [], "ledger": {}}
    pday = {r["time"][:10]: r for r in legs.get("days", [])}
    decisions = {(r["time"][:10], r["symbol"]): r for r in rows(paper / "decisions.jsonl")}
    pw = {}
    for x in legs.get("ledger", {}).get(leg, []):
        pw.setdefault(x["time"][:10], {})[x["symbol"]] = x
    eq = rows(live / "equity.jsonl")
    first = {}
    for e in eq:
        first.setdefault(e["at"][:10], e["equity"])
    ev = rows(live / "events.jsonl")
    bot_ids = {e["cid"] for e in ev if e.get("cid")}
    plans = {e["day"][:10]: e for e in ev if e["kind"] == "PLAN"}
    order_events = {}
    for e in ev:
        if e["kind"] in ("LIMIT", "MARKET", "STOPPED", "STOP_AT_PLACEMENT", "FLATTEN", "CLOSED_MANUAL", "CLOSED_FORCED", "CLOSED_UNKNOWN"):  # orders, stop triggers, outside closes
            order_events.setdefault(e["at"][:10], []).append(f"{e.get('symbol', '')}:{e['kind']}")
    dry_path = live / "dry_account.json"
    dry = json.loads(dry_path.read_text(encoding="utf-8")) if dry_path.exists() else {}
    dry_fills = {}
    for f in dry.get("fills", []):
        dry_fills.setdefault(f["at"][:10], []).append(f)
    evidence = {}
    orders = {}
    stop_orders = set()
    for path in sorted((live / "exchange_journal").glob("????-??-??.json")):
        book = json.loads(path.read_text(encoding="utf-8"))
        evidence[path.stem] = book
        for r in book["orders"]:
            orders[(book["symbol"], str(r["orderId"]))] = r
        for r in book["stops"]:
            if r.get("clientAlgoId") in bot_ids and r.get("actualOrderId") not in (None, "", 0, "0"):
                stop_orders.add((book["symbol"], str(r["actualOrderId"])))
    days = sorted(set(plans) | set(pday) | set(evidence) | set(first))
    out = []
    for d in days:
        nxt = (date.fromisoformat(d) + timedelta(days=1)).isoformat()
        live_ret = (first[nxt] / first[d] - 1) if d in first and nxt in first and first[d] else None
        pr = pday.get(d)
        coins = {}
        for s, c in (plans.get(d, {}).get("coins") or {}).items():
            lw = c.get("w")
            coins[s] = dict(paper_w=(pw.get(d, {}).get(s) or {}).get("weight"), live_w=None if lw is None else round(lw, 4), target=c.get("target"),
                            why=c.get("why"))
            signal = decisions.get((d, s), {})
            coins[s]["decision"] = {k: signal[k] for k in ("decided_at", "z24", "sma_regime", "CROWD_MA200",
                                                            "inputs_complete", "close_at_decision_time", "code_sha256") if k in signal}
        fills, fees, funding, coverage, executions = None, None, None, None, None
        if d in evidence:
            book = evidence[d]
            coverage = {k: book[k] for k in ("symbol", "from_ms", "through_ms")}
            coverage["order_history_may_be_incomplete"] = book.get("order_history_may_be_incomplete", False)
            fills, executions, fees, funding = [], [], {}, {}
            for r in book["fills"]:
                key = (r["symbol"], str(r["orderId"]))
                order = orders.get(key, {})
                client_id = order.get("clientOrderId", "")
                origin = "unknown"
                if key in stop_orders:
                    origin = "bot_stop"
                elif client_id in bot_ids:
                    origin = "bot"
                elif client_id.lower().startswith(("ios_", "android_", "web_", "electron_", "mac_", "win_", "app_")):
                    origin = "app"
                elif client_id.lower().startswith(("autoclose", "adl_autoclose")):
                    origin = "exchange"
                executions.append(dict(r, origin=origin, order_type=order.get("type")))
                fills.append(f"{r['symbol']}:{order.get('type', 'FILL')}")
                asset = r["commissionAsset"]
                fees[asset] = fees.get(asset, Decimal(0)) + Decimal(r["commission"])
            for r in book["income"]:
                if r["incomeType"] == "FUNDING_FEE":
                    asset = r["asset"]
                    funding[asset] = funding.get(asset, Decimal(0)) + Decimal(r["income"])
        elif dry_path.exists() and d in first:
            fs = dry_fills.get(d, [])
            fills = [f"{f['symbol']}:{f['kind']}" for f in fs]
            fees = {"USDT": sum((Decimal(str(f["fee"])) for f in fs), Decimal(0))}
        # Keep the scalar for single-USDT consumers; a mixed-asset fee has no implicit FX rate.
        fee_usdt = float(fees.get("USDT", 0)) if fees is not None and not (fees.keys() - {"USDT"}) else None
        out.append(dict(day=d, paper_net_pct=None if not pr or pr.get("status") != "DONE" else round(pr[leg] * 100, 3),
                        live_ret_pct=None if live_ret is None else round(live_ret * 100, 3), fees=fee_usdt,
                        fees_by_asset=None if fees is None else {k: str(v) for k, v in fees.items()},
                        funding_by_asset=None if funding is None else {k: str(v) for k, v in funding.items()},
                        exchange_coverage=coverage, order_events=order_events.get(d, []), fills=fills,
                        executions=executions, coins=coins))
    return dict(schema_version="live_vs_paper_v2", leg=leg, days=out, sol_fg=paired_sol(legs, live / "fleet"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--leg", default="A")
    ap.add_argument("--output", type=Path, help="write the JSON report at this path and print the paired SOL summary")
    a = ap.parse_args()
    res = report(Path(a.live), Path(a.paper), a.leg)
    for r in ([] if a.output else res["days"]):
        diff = [f"{s} paper {c['paper_w']} / canli {c['live_w']} hedef {c['target']}" + (f" ({c['why']})" if c["why"] else "")
                for s, c in r["coins"].items() if c["paper_w"] is not None and c["live_w"] is not None and (abs(c["paper_w"] - c["live_w"]) > 1e-9 or c["why"])]
        fills = "kayit yok" if r["fills"] is None else (" ".join(r["fills"]) or "0")
        print(f"{r['day']}  paper {r['paper_net_pct']}%  canli {r['live_ret_pct']}%  ucret {r['fees_by_asset']}  dolum {fills}  {' | '.join(diff)}")
    dest = a.output or Path(a.live) / "live_vs_paper.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(dest)
    if a.output:
        print(json.dumps(dict(sol_fg_days=len(res["sol_fg"]["days"]), **res["sol_fg"]["metrics"])))


if __name__ == "__main__":
    main()
