"""Mechanism landscape of the staged-gate candidates (discovery labels on previously inspected data; not evidence).

Input: analysis/strategy_factory/ideas/candidate_landscape_20261014/staged_inputs/*_staged.json (copied from the
2026-10-14 real-flow G1 audit run, commit 93ee6ad3 code). Mechanism labels come from each tool's own pre-registration.
Usage: python tools/candidate_landscape.py OUT_DIR
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INP = ROOT / "analysis/strategy_factory/ideas/candidate_landscape_20261014/staged_inputs"
KEPT = {"DISCOVERED", "UNDERPOWERED", "REQUIRES_VALIDATION"}

# economic mechanism families (shared across tools)
K_CODES = {
    "K1": ("forced_flow_reversal", "trend flush reclaim (LONG)"),
    "K2": ("leverage_relief_fade_in_downtrend", "downtrend relief-rally fade (SHORT)"),
    "K3": ("forced_flow_reversal", "high-vol capitulation reversal (LONG)"),
    "K4": ("spot_led_flow", "spot-led breakout (LONG)"),
    "K5": ("failed_breakout_reversal", "leveraged false breakout up (SHORT)"),
    "K6": ("failed_breakout_reversal", "false breakdown (LONG)"),
    "K7": ("cross_asset_lead_lag", "BTC-led alt catch-up (LONG)"),
    "K8": ("positioning_crowding", "short-squeeze ignition (LONG)"),
    "K9": ("positioning_crowding", "crowded short in uptrend (LONG)"),
    "K10": ("breakout_expansion", "funding-aligned range expansion"),
    "K11": ("intraday_microstructure", "quarter-hour order-flow imbalance"),
    "K12": ("trend_continuation", "pre-US-session trend continuation"),
    "K14": ("positioning_crowding", "pre-funding-payment pressure"),
}
S_STATES = {
    "S1_crowded_long": ("positioning_crowding", "crowded long fade"), "S2_crowded_short": ("positioning_crowding", "crowded short squeeze"),
    "S3_capitulation_absorption": ("forced_flow_reversal", "capitulation absorption"), "S4_squeeze_exhaustion": ("forced_flow_reversal", "squeeze exhaustion fade"),
    "S5_trend_pullback": ("trend_continuation", "trend pullback"), "S6_spot_led_rally": ("spot_led_flow", "spot-led rally"),
    "S7_leverage_led_rally": ("positioning_crowding", "leverage-led rally fade"), "S8_squeeze_break": ("breakout_expansion", "volatility squeeze break"),
}
LESSONS = {"H1": ("positioning_crowding", "smart money exits"), "H2": ("positioning_crowding", "crowd long + US selling"),
           "H3": ("leverage_relief_fade_in_downtrend", "post-rally deleveraging"), "H4": ("positioning_crowding", "squeeze setup"),
           "H5": ("positioning_crowding", "crowd long, smart money not")}
TREND_RULES = {"ADX_DI", "CCI", "DONCHIAN_20", "EMA_20_50", "EMA_50_200", "ICHIMOKU", "KELTNER_BRK", "MACD", "PSAR", "RSI_MOM", "SUPERTREND", "BB_BRK"}
MR_RULES = {"BB_MR", "RSI_MR", "STOCH_MR", "VWAP_MR", "WILLR_MR"}


def classify(tool, cid):
    if tool == "crowd_5m":
        return "positioning_crowding", "crowd ratio 5m contrarian", "crowd_5m"
    if tool == "indicator_sweep":
        rule, tf, leg = cid.split("|")
        fam = "price_trend_momentum" if rule in TREND_RULES else "price_mean_reversion" if rule in MR_RULES else "volume_flow"
        return fam, f"{rule} {tf}", f"{rule}|{tf}"
    if tool == "combo_context_A":
        state = cid.split("|")[0]
        fam, desc = S_STATES[state]
        return fam, desc, state
    if tool == "lessons40":
        h = cid.split("_")[0]
        fam, desc = LESSONS[h]
        return fam, desc, h
    if tool in ("playbook_params", "playbooks2"):
        code = cid.split("|")[0]
        fam, desc = K_CODES[code]
        return fam, desc, code
    if tool == "intraday_atlas":
        cell = cid.split("|")[0]
        return "intraday_microstructure", cell, cell
    raise ValueError(tool)


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))] if xs else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rows = []
    for f in sorted(INP.glob("*_staged.json")):
        tool = f.name.replace("_staged.json", "")
        d = json.loads(f.read_text(encoding="utf-8"))
        for cid, v in d["candidates"].items():
            fam, desc, mech = classify(tool, cid)
            rows.append(dict(tool=tool, id=cid, family=fam, mechanism=f"{tool}:{mech}", desc=desc, window=d["meta"]["window"], **{k: v.get(k) for k in (
                "status", "mean_net_bps", "se_bps", "z", "n_obs", "effective_n", "cost_bps", "stressed_net_bps", "cost_fragile", "se_quality", "lower_bound_bps")}))
    kept = [r for r in rows if r["status"] in KEPT]
    by_mech = defaultdict(list)
    for r in rows:
        by_mech[r["mechanism"]].append(r)
    mech_rows = []
    for m, rs in by_mech.items():
        k = [r for r in rs if r["status"] in KEPT]
        if not k:
            continue
        zs = [r["z"] for r in k if r["z"] is not None]
        best = max(k, key=lambda r: (r["lower_bound_bps"] if r["lower_bound_bps"] is not None else -1e9))
        gross = [r["mean_net_bps"] + r["cost_bps"] for r in k if r["mean_net_bps"] is not None]
        mech_rows.append(dict(
            mechanism=m, family=rs[0]["family"], desc=rs[0]["desc"], tool=rs[0]["tool"], window=rs[0]["window"],
            variants_total=len(rs), variants_retained=len(k), plateau_share=round(len(k) / len(rs), 3),
            discovered=sum(r["status"] in ("DISCOVERED", "REQUIRES_VALIDATION") for r in k),
            z_best=round(max(zs), 2) if zs else None, z_median=round(statistics.median(zs), 2) if zs else None,
            net_bps_median=round(statistics.median([r["mean_net_bps"] for r in k]), 1),
            gross_to_cost_median=round(statistics.median([g / r["cost_bps"] for g, r in zip(gross, k) if r["cost_bps"]]), 2) if gross else None,
            cost_fragile_share=round(sum(bool(r["cost_fragile"]) for r in k) / len(k), 2),
            effective_n_median=statistics.median([r["effective_n"] for r in k if r["effective_n"] is not None]) if any(r["effective_n"] for r in k) else None,
            best_variant=dict(id=best["id"], net_bps=round(best["mean_net_bps"], 1), se_bps=round(best["se_bps"], 1) if best["se_bps"] else None,
                              z=round(best["z"], 2) if best["z"] is not None else None, n=best["n_obs"], effective_n=best["effective_n"],
                              stressed_net_bps=round(best["stressed_net_bps"], 1) if best["stressed_net_bps"] is not None else None)))
    mech_rows.sort(key=lambda r: (-(r["discovered"]), -(r["z_median"] or -9)))
    fam = defaultdict(lambda: dict(retained=0, discovered=0, mechanisms=set(), tools=set()))
    for r in kept:
        f = fam[r["family"]]
        f["retained"] += 1
        f["discovered"] += r["status"] in ("DISCOVERED", "REQUIRES_VALIDATION")
        f["mechanisms"].add(r["mechanism"])
        f["tools"].add(r["tool"])
    fam = {k: dict(retained=v["retained"], discovered=v["discovered"], distinct_mechanisms=len(v["mechanisms"]), tools=sorted(v["tools"]))
           for k, v in sorted(fam.items(), key=lambda kv: -kv[1]["retained"])}
    nets = [r["mean_net_bps"] for r in kept]
    unit = {"indicator_sweep": "bps per day (beta-adjusted alpha)", "default": "bps per trade/event"}
    summary = dict(
        total_candidates=len(rows), retained=len(kept), distinct_mechanisms_retained=len({r["mechanism"] for r in kept}),
        status_counts={s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
        retained_by_tool={t: sum(r["tool"] == t for r in kept) for t in sorted({r["tool"] for r in kept})},
        se_quality_retained={s: sum(r["se_quality"] == s for r in kept) for s in sorted({str(r["se_quality"]) for r in kept})},
        net_bps_retained_quantiles={p: round(q(nets, p), 1) for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
        z_retained_quantiles={p: round(q([r["z"] for r in kept if r["z"] is not None], p), 2) for p in (0.1, 0.5, 0.9)},
        cost_fragile_retained=sum(bool(r["cost_fragile"]) for r in kept), units=unit)
    res = dict(schema_version="candidate_landscape_v1", status="DISCOVERY_LABELS_ON_CONTAMINATED_WINDOWS_NOT_EVIDENCE", summary=summary,
               families=fam, mechanisms=mech_rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidate_landscape.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(json.dumps(fam, indent=1))
    for m in mech_rows:
        print(f"{m['mechanism']:45s} {m['family']:34s} ret {m['variants_retained']:3d}/{m['variants_total']:3d} disc {m['discovered']:3d} "
              f"z_med {m['z_median']} z_best {m['z_best']} net_med {m['net_bps_median']} g/c {m['gross_to_cost_median']} frag {m['cost_fragile_share']} "
              f"| best {m['best_variant']['id']} net {m['best_variant']['net_bps']} z {m['best_variant']['z']} n {m['best_variant']['n']}/{m['best_variant']['effective_n']}")


if __name__ == "__main__":
    main()
