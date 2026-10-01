# -*- coding: utf-8 -*-
"""Causal profit-harvesting research above frozen candidate risk guards.

Risk guards, entries and signal selection are immutable.  This lab changes only
profit realization: distant full targets, one partial target, or a causal
continuation extension decided at the original horizon close.  Every result is
paired against the selected guarded baseline trade-by-trade.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.candidate_exit_engine_lab import (  # noqa: E402
    BASE_COST_BPS,
    _funding_lookup,
    _funding_pnl_bps,
    _gross,
    _load_1h,
    _summary,
)

VERSION = "candidate_profit_harvest_lab_v1"
GUARD_PROFILE = ROOT / "analysis/strategy_factory/optimization_profiles/five_strategy_profit_guard_reference_v1.json"
EXIT_LEDGER = ROOT / "analysis/reports/five_strategy_candidate_exit_trade_ledger_20260903.csv"
EXIT_ENGINE_REPORT = ROOT / "analysis/reports/five_strategy_candidate_exit_engines_20260903.json"
DEFAULT_JSON = ROOT / "analysis/reports/five_strategy_profit_harvest_20260904.json"
DEFAULT_CSV = ROOT / "analysis/reports/five_strategy_profit_harvest_summary_20260904.csv"
DEFAULT_LEDGER = ROOT / "analysis/reports/five_strategy_profit_harvest_trade_ledger_20260904.csv"
DEFAULT_MD = ROOT / "analysis/reports/five_strategy_profit_harvest_20260904.md"


@dataclass(frozen=True)
class ProfitPolicy:
    name: str
    family: str
    full_target_bps: float | None = None
    partial_target_bps: float | None = None
    partial_fraction: float = 0.0
    extension_bars: int = 0
    extension_min_return_bps: float = 0.0
    extension_max_bars_since_high: int = 3
    extension_min_momentum_bps: float = 0.0


def _policies() -> tuple[ProfitPolicy, ...]:
    rows = [ProfitPolicy("control", "guarded_source_exit")]
    rows.extend(ProfitPolicy(f"tp{target}", "full_tail_target", full_target_bps=float(target)) for target in (1000, 1250, 1500, 1750, 2000, 2500, 3000))
    rows.extend(
        ProfitPolicy(f"partial{int(fraction*100)}_tp{target}", "single_partial", partial_target_bps=float(target), partial_fraction=fraction)
        for fraction in (0.25, 0.50)
        for target in (500, 750, 1000, 1250, 1500, 2000)
    )
    # Short extensions are included because portfolio opportunity cost grows
    # non-linearly with holding time.  Candidate alpha alone cannot justify a
    # 24/48-hour extension.
    rows.extend(
        ProfitPolicy(
            f"extend{extra}_ret{minimum}_stale{stale}",
            "causal_continuation_extension",
            extension_bars=extra,
            extension_min_return_bps=float(minimum),
            extension_max_bars_since_high=stale,
            extension_min_momentum_bps=0.0,
        )
        for extra in (6, 12, 18, 24, 36, 48)
        for minimum in (0, 200, 400, 600)
        for stale in (1, 3, 6)
    )
    return tuple(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _continuation_ok(frame: pd.DataFrame, start: int, index: int, side: str, entry: float, policy: ProfitPolicy) -> bool:
    closes = frame["close"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    current = _gross(side, entry, float(closes[index]))
    lookback = min(6, index - start)
    if lookback < 1:
        return False
    momentum = _gross(side, float(closes[index - lookback]), float(closes[index]))
    favorable = highs[start : index + 1] if side == "LONG" else -lows[start : index + 1]
    last_high = int(np.flatnonzero(np.isclose(favorable, np.max(favorable), rtol=0.0, atol=1e-12))[-1])
    bars_since_high = index - start - last_high
    return bool(
        current >= policy.extension_min_return_bps
        and momentum >= policy.extension_min_momentum_bps
        and bars_since_high <= policy.extension_max_bars_since_high
    )


def _simulate(row: Mapping[str, Any], frame: pd.DataFrame, funding: tuple[np.ndarray, np.ndarray, dict[str, Any]], policy: ProfitPolicy) -> dict[str, Any]:
    side = str(row["side"])
    entry = float(row["entry_price"])
    entry_time = pd.Timestamp(row["entry_time"])
    source_exit_time = pd.Timestamp(row["scheduled_exit_time"])
    start = int(frame.index.get_loc(entry_time))
    source_deadline = int(frame.index.get_loc(source_exit_time))
    final_deadline = min(len(frame) - 1, source_deadline + int(policy.extension_bars))
    stop = float(row["initial_stop_price"])
    baseline_target = float(row["target_price"]) if pd.notna(row.get("target_price")) else None
    full_target = None
    if policy.full_target_bps is not None:
        full_target = entry * (1.0 + policy.full_target_bps / 10000.0) if side == "LONG" else entry * (1.0 - policy.full_target_bps / 10000.0)
    partial_target = None
    if policy.partial_target_bps is not None:
        partial_target = entry * (1.0 + policy.partial_target_bps / 10000.0) if side == "LONG" else entry * (1.0 - policy.partial_target_bps / 10000.0)
    remaining = 1.0
    partial_done = False
    weighted_gross = 0.0
    weighted_funding = 0.0
    realizations: list[dict[str, Any]] = []
    extension_taken = False

    def realize(fraction: float, price: float, timestamp: pd.Timestamp, reason: str) -> None:
        nonlocal remaining, weighted_gross, weighted_funding
        fraction = min(remaining, float(fraction))
        weighted_gross += fraction * _gross(side, entry, price)
        weighted_funding += fraction * _funding_pnl_bps(side, entry_time, timestamp, funding)
        remaining -= fraction
        realizations.append({"fraction": fraction, "price": price, "time": timestamp.isoformat(), "reason": reason})

    for index in range(start, final_deadline + 1):
        bar = frame.iloc[index]
        opening, high, low, close = map(float, (bar["open"], bar["high"], bar["low"], bar["close"]))
        stop_hit = low <= stop if side == "LONG" else high >= stop
        if stop_hit:
            fill = opening if (side == "LONG" and opening < stop) or (side == "SHORT" and opening > stop) else stop
            realize(remaining, float(fill), frame.index[index], "PROTECTIVE_STOP")
            break
        active_full_target = full_target if full_target is not None else baseline_target
        if active_full_target is not None:
            hit = high >= active_full_target if side == "LONG" else low <= active_full_target
            if hit:
                realize(remaining, float(active_full_target), frame.index[index], "PROFIT_TARGET")
                break
        if partial_target is not None and not partial_done:
            hit = high >= partial_target if side == "LONG" else low <= partial_target
            if hit:
                realize(policy.partial_fraction, float(partial_target), frame.index[index], "PARTIAL_PROFIT")
                partial_done = True
        if index == source_deadline and policy.extension_bars > 0:
            extension_taken = _continuation_ok(frame, start, index, side, entry, policy)
            if not extension_taken:
                realize(remaining, close, frame.index[index], "SOURCE_MAX_TIME")
                break
        if index == final_deadline:
            realize(remaining, close, frame.index[index], "EXTENDED_MAX_TIME" if extension_taken else "SOURCE_MAX_TIME")
            break
    net = weighted_gross + weighted_funding - BASE_COST_BPS
    baseline = float(row["net_return_bps"])
    return {
        "candidate_id": row["candidate_id"],
        "policy": policy.name,
        "family": policy.family,
        "symbol": row["symbol"],
        "side": side,
        "entry_time": entry_time.isoformat(),
        "entry_price": entry,
        "source_exit_time": source_exit_time.isoformat(),
        "exit_time": realizations[-1]["time"],
        "initial_stop_distance_bps": float(row["initial_stop_distance_bps"]),
        "guard_hypothesis": row["hypothesis"],
        "baseline_net_bps": baseline,
        "net_return_bps": float(net),
        "exit_alpha_bps": float(net - baseline),
        "triggered": bool(policy.name != "control" and (partial_done or extension_taken or any(item["reason"] == "PROFIT_TARGET" for item in realizations))),
        "extension_taken": extension_taken,
        "realizations": json.dumps(realizations, ensure_ascii=False, separators=(",", ":")),
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values(["entry_time", "symbol"], kind="stable")
    times = pd.to_datetime(ordered["entry_time"], utc=True)
    cutoff = times.min() + (times.max() - times.min()) * 0.70
    train = ordered[times < cutoff]
    holdout = ordered[times >= cutoff]
    fold_alpha = [float(ordered.iloc[indexes]["exit_alpha_bps"].sum()) for indexes in np.array_split(np.arange(len(ordered)), 6)]
    positive = ordered.loc[ordered["exit_alpha_bps"] > 0.0, "exit_alpha_bps"].sort_values(ascending=False)
    positive_total = float(positive.sum())
    return {
        "full": _summary(ordered),
        "train": _summary(train),
        "holdout": _summary(holdout),
        "exit_alpha_bps": float(ordered["exit_alpha_bps"].sum()),
        "train_exit_alpha_bps": float(train["exit_alpha_bps"].sum()),
        "holdout_exit_alpha_bps": float(holdout["exit_alpha_bps"].sum()),
        "positive_alpha_folds": int(sum(value > 1.0 for value in fold_alpha)),
        "fold_alpha_bps": fold_alpha,
        "trigger_count": int(ordered["triggered"].sum()),
        "winner_sacrificed_bps": float(ordered.loc[(ordered["baseline_net_bps"] > 0) & (ordered["exit_alpha_bps"] < 0), "exit_alpha_bps"].sum()),
        "loser_improved_bps": float(ordered.loc[(ordered["baseline_net_bps"] < 0) & (ordered["exit_alpha_bps"] > 0), "exit_alpha_bps"].sum()),
        "top1_positive_contribution_pct": float(100.0 * positive.iloc[:1].sum() / positive_total) if positive_total > 0 else None,
        "top3_positive_contribution_pct": float(100.0 * positive.iloc[:3].sum() / positive_total) if positive_total > 0 else None,
    }


def run() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, str]:
    guard_profile = json.loads(GUARD_PROFILE.read_text(encoding="utf-8"))
    exit_engine_report = json.loads(EXIT_ENGINE_REPORT.read_text(encoding="utf-8"))
    existing_profit = {
        str(item["candidate_id"]): item["profit_engine"]
        for item in exit_engine_report["candidates"]
        if item["profit_engine"]["mode"] == "CAUSAL_OVERLAY"
    }
    choices = guard_profile["candidate_exit_engines"]
    all_ledger = pd.read_csv(EXIT_LEDGER)
    all_ledger["entry_time"] = pd.to_datetime(all_ledger["entry_time"], utc=True)
    all_ledger["scheduled_exit_time"] = pd.to_datetime(all_ledger["scheduled_exit_time"], utc=True)
    guarded = pd.concat([all_ledger[(all_ledger["candidate_id"] == candidate) & (all_ledger["hypothesis"] == hypothesis)] for candidate, hypothesis in choices.items()], ignore_index=True)
    frames = {symbol: _load_1h(symbol)[0] for symbol in ("BTC", "ETH", "SOL")}
    funding = {symbol: _funding_lookup(symbol) for symbol in ("BTC", "ETH", "SOL")}
    summary_rows: list[dict[str, Any]] = []
    trade_rows: list[pd.DataFrame] = []
    candidate_results: dict[str, Any] = {}
    policies = _policies()
    for candidate_id, source in guarded.groupby("candidate_id", sort=True):
        results = []
        records = source.to_dict("records")
        for policy in policies:
            ledger = pd.DataFrame([_simulate(row, frames[str(row["symbol"])], funding[str(row["symbol"])], policy) for row in records])
            metrics = _evaluate(ledger)
            passed = bool(policy.name != "control" and metrics["train_exit_alpha_bps"] > 1.0 and metrics["holdout_exit_alpha_bps"] > 1.0 and metrics["positive_alpha_folds"] >= 4 and metrics["trigger_count"] >= 5)
            results.append({"policy": asdict(policy), "metrics": metrics, "strict_profit_alpha_pass": passed})
            ledger["strict_profit_alpha_pass"] = passed
            trade_rows.append(ledger)
            summary_rows.append({"candidate_id": candidate_id, "policy": policy.name, "family": policy.family, "strict_profit_alpha_pass": passed, **{key: value for key, value in metrics.items() if not isinstance(value, (dict, list))}})
        for row in results:
            policy = row["policy"]
            neighbor_count = 0
            if row["strict_profit_alpha_pass"] and policy["family"] == "causal_continuation_extension":
                for other in results:
                    candidate = other["policy"]
                    if candidate["name"] == policy["name"] or candidate["family"] != policy["family"]:
                        continue
                    if candidate["extension_bars"] != policy["extension_bars"]:
                        continue
                    if abs(candidate["extension_min_return_bps"] - policy["extension_min_return_bps"]) > 200.0:
                        continue
                    if abs(candidate["extension_max_bars_since_high"] - policy["extension_max_bars_since_high"]) > 3:
                        continue
                    if other["metrics"]["train_exit_alpha_bps"] > 1.0 and other["metrics"]["holdout_exit_alpha_bps"] > 1.0:
                        neighbor_count += 1
            row["neighborhood_support"] = neighbor_count
            row["robust_profit_alpha_pass"] = bool(row["strict_profit_alpha_pass"] and neighbor_count >= 1)
        passed_rows = [row for row in results if row["robust_profit_alpha_pass"]]
        selected = max(passed_rows, key=lambda row: row["metrics"]["train_exit_alpha_bps"]) if passed_rows else None
        inherited = existing_profit.get(str(candidate_id))
        candidate_results[str(candidate_id)] = {"guard": choices[str(candidate_id)], "selected": selected, "inherited_profit_engine": inherited, "results": results}
    summary_rows = [
        {
            "candidate_id": candidate_id,
            "policy": row["policy"]["name"],
            "family": row["policy"]["family"],
            "strict_profit_alpha_pass": row["strict_profit_alpha_pass"],
            "neighborhood_support": row["neighborhood_support"],
            "robust_profit_alpha_pass": row["robust_profit_alpha_pass"],
            **{key: value for key, value in row["metrics"].items() if not isinstance(value, (dict, list))},
        }
        for candidate_id, item in candidate_results.items()
        for row in item["results"]
    ]
    pass_count = sum(item["selected"] is not None or item["inherited_profit_engine"] is not None for item in candidate_results.values())
    report = {
        "schema_version": VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "contract": {"risk_guards_frozen": choices, "selection": "train exit alpha ranks; holdout and >=4/6 positive-alpha folds gate", "intrabar_priority": "risk stop before profit", "partial_cost": "weighted notional; total round-trip rate unchanged"},
        "candidate_pass_count": pass_count,
        "decision": "PROFIT_HARVEST_PASS" if pass_count == 5 else "RESEARCH_MORE_PARTIAL_PROFIT_HARVEST",
        "candidates": candidate_results,
        "inputs": {"guard_profile": str(GUARD_PROFILE.relative_to(ROOT)).replace("\\", "/"), "guard_profile_sha256": _sha256(GUARD_PROFILE), "exit_engine_report": str(EXIT_ENGINE_REPORT.relative_to(ROOT)).replace("\\", "/"), "exit_engine_report_sha256": _sha256(EXIT_ENGINE_REPORT), "exit_ledger": str(EXIT_LEDGER.relative_to(ROOT)).replace("\\", "/"), "exit_ledger_sha256": _sha256(EXIT_LEDGER)},
        "artifacts": {},
    }
    lines = ["# Five-strategy profit-harvest research", "", f"Decision: **{report['decision']}** ({pass_count}/5 strict pass)", "", "| Candidate | Frozen guard | Selected profit policy | Alpha | Train | Holdout | Folds |", "|---|---|---|---:|---:|---:|---:|"]
    for candidate_id, item in candidate_results.items():
        selected = item["selected"]
        inherited = item["inherited_profit_engine"]
        if selected is None and inherited is None:
            lines.append(f"| `{candidate_id}` | `{item['guard']}` | `SOURCE_MAX_TIME` | 0 | 0 | 0 | control |")
        elif selected is None:
            lines.append(f"| `{candidate_id}` | `{item['guard']}` | `{inherited['hypothesis']}` | {inherited['net_exit_alpha_bps']:,.0f} | inherited | inherited | validated upstream |")
        else:
            metrics = selected["metrics"]
            lines.append(f"| `{candidate_id}` | `{item['guard']}` | `{selected['policy']['name']}` | {metrics['exit_alpha_bps']:,.0f} | {metrics['train_exit_alpha_bps']:,.0f} | {metrics['holdout_exit_alpha_bps']:,.0f} | {metrics['positive_alpha_folds']}/6 |")
    lines.extend(["", "Passing olmayan overlay mevcut guarded exit'in yerine geçmez.", ""])
    return report, pd.DataFrame(summary_rows), pd.concat(trade_rows, ignore_index=True), "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON)); parser.add_argument("--csv", default=str(DEFAULT_CSV)); parser.add_argument("--ledger", default=str(DEFAULT_LEDGER)); parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args(); report, summary, ledger, markdown = run()
    paths = {"json": Path(args.save).resolve(), "csv": Path(args.csv).resolve(), "ledger": Path(args.ledger).resolve(), "markdown": Path(args.markdown).resolve()}
    for path in paths.values(): path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths["csv"], index=False, encoding="utf-8-sig", float_format="%.12g"); ledger.to_csv(paths["ledger"], index=False, encoding="utf-8-sig", float_format="%.12g"); paths["markdown"].write_text(markdown, encoding="utf-8")
    report["artifacts"] = {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items() if key != "json"}; report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest(); paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "candidate_pass_count": report["candidate_pass_count"]}, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
