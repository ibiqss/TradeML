# -*- coding: utf-8 -*-
"""Causal renewal of the validated Sideways LONG 18-hour extension.

Unlike an early invalidation exit, renewal never cuts the validated static
extension.  At its scheduled close it may grant another bounded block only when
the trade is still profitable, directional momentum is positive and the
favorable high is recent.  Risk protection remains active on every bar.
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

from analysis.strategy_factory.candidate_exit_engine_lab import BASE_COST_BPS, _funding_lookup, _funding_pnl_bps, _gross, _summary  # noqa: E402
from analysis.strategy_factory.dynamic_profit_exit_lab import (  # noqa: E402
    CANDIDATE_ID,
    EXIT_LEDGER,
    GUARD,
    PROFIT_LEDGER,
    STATIC_POLICY,
    _load_dynamic_frame,
)


VERSION = "dynamic_profit_renewal_lab_v1"
DEFAULT_JSON = ROOT / "analysis/reports/sideways_long_dynamic_profit_renewal_20260904.json"
DEFAULT_CSV = ROOT / "analysis/reports/sideways_long_dynamic_profit_renewal_summary_20260904.csv"
DEFAULT_LEDGER = ROOT / "analysis/reports/sideways_long_dynamic_profit_renewal_trade_ledger_20260904.csv"
DEFAULT_MD = ROOT / "analysis/reports/sideways_long_dynamic_profit_renewal_20260904.md"


@dataclass(frozen=True)
class RenewalPolicy:
    name: str
    maximum_extra_bars: int
    renewal_interval_bars: int
    minimum_return_bps: float
    maximum_bars_since_high: int
    minimum_momentum_bps: float = 0.0


def _policies() -> tuple[RenewalPolicy, ...]:
    return tuple(
        RenewalPolicy(
            name=f"renew_extra{extra}_every{interval}_ret{minimum}_fresh{fresh}",
            maximum_extra_bars=extra,
            renewal_interval_bars=interval,
            minimum_return_bps=float(minimum),
            maximum_bars_since_high=fresh,
        )
        for extra in (6, 12, 18, 30)
        for interval in (3, 6, 9)
        for minimum in (600, 800)
        for fresh in (3, 6)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _continuation(frame: pd.DataFrame, start: int, index: int, entry: float, policy: RenewalPolicy) -> dict[str, Any]:
    closes = frame["close"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    path = highs[start : index + 1]
    peak_offset = int(np.flatnonzero(np.isclose(path, np.nanmax(path), rtol=0.0, atol=1e-12))[-1])
    bars_since_high = index - start - peak_offset
    lookback = min(6, index - start)
    momentum = _gross("LONG", float(closes[index - lookback]), float(closes[index])) if lookback else 0.0
    current = _gross("LONG", entry, float(closes[index]))
    passed = bool(
        current >= policy.minimum_return_bps
        and momentum >= policy.minimum_momentum_bps
        and bars_since_high <= policy.maximum_bars_since_high
    )
    return {"passed": passed, "current_bps": current, "momentum_bps": momentum, "bars_since_high": bars_since_high}


def _simulate(
    static_row: Mapping[str, Any],
    source_row: Mapping[str, Any],
    frame: pd.DataFrame,
    funding: tuple[np.ndarray, np.ndarray, dict[str, Any]],
    policy: RenewalPolicy,
) -> dict[str, Any]:
    entry = float(static_row["entry_price"])
    entry_time = pd.Timestamp(static_row["entry_time"])
    static_exit_time = pd.Timestamp(static_row["exit_time"])
    static_net = float(static_row["net_return_bps"])
    realizations = json.loads(str(static_row["realizations"]))
    final_reason = str(realizations[-1]["reason"])
    eligible = bool(str(static_row["extension_taken"]).lower() == "true" and final_reason == "EXTENDED_MAX_TIME")
    start = int(frame.index.get_loc(entry_time))
    static_index = int(frame.index.get_loc(static_exit_time))
    stop = float(source_row["initial_stop_price"])
    maximum_index = min(len(frame) - 1, static_index + policy.maximum_extra_bars)
    exit_index = static_index
    exit_price = float(realizations[-1]["price"])
    exit_reason = "STATIC_EXTENSION"
    renewal_count = 0
    checkpoints: list[dict[str, Any]] = []
    pending_exit = False

    if eligible:
        first = _continuation(frame, start, static_index, entry, policy)
        checkpoints.append({"time": static_exit_time.isoformat(), **first})
        if first["passed"]:
            renewal_count = 1
            for index in range(static_index + 1, maximum_index + 1):
                bar = frame.iloc[index]
                opening, low, close = map(float, (bar["open"], bar["low"], bar["close"]))
                if pending_exit:
                    exit_index, exit_price, exit_reason = index, opening, "RENEWAL_FAILED_NEXT_OPEN"
                    break
                if low <= stop:
                    exit_index, exit_price, exit_reason = index, opening if opening < stop else stop, "PROTECTIVE_STOP"
                    break
                elapsed = index - static_index
                if elapsed < policy.maximum_extra_bars and elapsed % policy.renewal_interval_bars == 0:
                    state = _continuation(frame, start, index, entry, policy)
                    checkpoints.append({"time": frame.index[index].isoformat(), **state})
                    if state["passed"]:
                        renewal_count += 1
                    else:
                        pending_exit = True
                        continue
                if index == maximum_index:
                    exit_index, exit_price, exit_reason = index, close, "RENEWAL_MAX_TIME"
                    break

    exit_time = pd.Timestamp(frame.index[exit_index])
    net = static_net
    if exit_index != static_index or exit_reason == "PROTECTIVE_STOP":
        net = _gross("LONG", entry, exit_price) + _funding_pnl_bps("LONG", entry_time, exit_time, funding) - BASE_COST_BPS
    return {
        "candidate_id": CANDIDATE_ID,
        "policy": policy.name,
        "family": "causal_extension_renewal",
        "symbol": static_row["symbol"],
        "side": "LONG",
        "entry_time": entry_time.isoformat(),
        "entry_price": entry,
        "source_exit_time": static_row["source_exit_time"],
        "static_exit_time": static_exit_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "initial_stop_distance_bps": float(static_row["initial_stop_distance_bps"]),
        "guard_hypothesis": GUARD,
        "static_net_bps": static_net,
        "net_return_bps": float(net),
        "alpha_vs_static_bps": float(net - static_net),
        "eligible": eligible,
        "renewed": renewal_count > 0,
        "renewal_count": renewal_count,
        "extra_bars": max(0, exit_index - static_index),
        "checkpoints": json.dumps(checkpoints, separators=(",", ":"), default=str),
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values(["entry_time", "symbol"], kind="stable").reset_index(drop=True)
    times = pd.to_datetime(ordered["entry_time"], utc=True)
    cutoff = times.min() + (times.max() - times.min()) * 0.70
    train, holdout = ordered[times < cutoff], ordered[times >= cutoff]
    folds = [float(ordered.iloc[idx]["alpha_vs_static_bps"].sum()) for idx in np.array_split(np.arange(len(ordered)), 6)]
    positive = ordered.loc[ordered["alpha_vs_static_bps"] > 0.0, "alpha_vs_static_bps"].sort_values(ascending=False)
    positive_total = float(positive.sum())
    return {
        "full": _summary(ordered),
        "train": _summary(train),
        "holdout": _summary(holdout),
        "alpha_vs_static_bps": float(ordered["alpha_vs_static_bps"].sum()),
        "train_alpha_vs_static_bps": float(train["alpha_vs_static_bps"].sum()),
        "holdout_alpha_vs_static_bps": float(holdout["alpha_vs_static_bps"].sum()),
        "positive_alpha_folds": int(sum(value > 1.0 for value in folds)),
        "fold_alpha_bps": folds,
        "eligible_count": int(ordered["eligible"].sum()),
        "renewed_count": int(ordered["renewed"].sum()),
        "average_extra_bars": float(ordered.loc[ordered["renewed"], "extra_bars"].mean()) if ordered["renewed"].any() else 0.0,
        "top1_positive_contribution_pct": 100.0 * float(positive.iloc[:1].sum()) / positive_total if positive_total > 0 else None,
        "top3_positive_contribution_pct": 100.0 * float(positive.iloc[:3].sum()) / positive_total if positive_total > 0 else None,
    }


def run() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, str]:
    static = pd.read_csv(PROFIT_LEDGER)
    static = static[(static["candidate_id"] == CANDIDATE_ID) & (static["policy"] == STATIC_POLICY)].copy()
    static["entry_time"] = pd.to_datetime(static["entry_time"], utc=True)
    static["exit_time"] = pd.to_datetime(static["exit_time"], utc=True)
    source = pd.read_csv(EXIT_LEDGER)
    source = source[(source["candidate_id"] == CANDIDATE_ID) & (source["hypothesis"] == GUARD)].copy()
    source["entry_time"] = pd.to_datetime(source["entry_time"], utc=True)
    source_lookup = {(str(row.symbol), pd.Timestamp(row.entry_time)): row._asdict() for row in source.itertuples(index=False)}
    frames, funding, frame_meta = {}, {}, {}
    for symbol in ("BTC", "ETH", "SOL"):
        frames[symbol], frame_meta[symbol] = _load_dynamic_frame(symbol)
        funding[symbol] = _funding_lookup(symbol)

    results, ledgers = [], []
    records = static.to_dict("records")
    for policy in _policies():
        ledger = pd.DataFrame(
            [
                _simulate(
                    row,
                    source_lookup[(str(row["symbol"]), pd.Timestamp(row["entry_time"]))],
                    frames[str(row["symbol"])],
                    funding[str(row["symbol"])],
                    policy,
                )
                for row in records
            ]
        )
        metrics = _evaluate(ledger)
        strict = bool(
            metrics["train_alpha_vs_static_bps"] > 1.0
            and metrics["holdout_alpha_vs_static_bps"] > 1.0
            and metrics["positive_alpha_folds"] >= 4
            and metrics["renewed_count"] >= 5
            and (metrics["top1_positive_contribution_pct"] or 100.0) <= 50.0
        )
        results.append({"policy": asdict(policy), "metrics": metrics, "strict_pass": strict})
        ledger["strict_pass"] = strict
        ledgers.append(ledger)

    for row in results:
        policy = row["policy"]
        neighbors = 0
        if row["strict_pass"]:
            for other in results:
                candidate = other["policy"]
                if candidate["name"] == policy["name"]:
                    continue
                distance = sum(
                    candidate[key] != policy[key]
                    for key in ("maximum_extra_bars", "renewal_interval_bars", "minimum_return_bps", "maximum_bars_since_high")
                )
                if distance == 1 and other["metrics"]["train_alpha_vs_static_bps"] > 1.0 and other["metrics"]["holdout_alpha_vs_static_bps"] > 1.0:
                    neighbors += 1
        row["neighborhood_support"] = neighbors
        row["robust_pass"] = bool(row["strict_pass"] and neighbors >= 2)
    robust = [row for row in results if row["robust_pass"]]
    selected = max(robust, key=lambda item: item["metrics"]["train_alpha_vs_static_bps"]) if robust else None
    report = {
        "schema_version": VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "candidate_id": CANDIDATE_ID,
        "contract": {
            "frozen_risk_guard": GUARD,
            "frozen_static_benchmark": STATIC_POLICY,
            "no_early_cut": "renewal starts only at the validated static extension close",
            "decision_timing": "checkpoint close; failed renewal fills next bar open",
            "selection": "train ranks; holdout positive; >=4/6 folds; top1<=50%; >=2 neighboring configurations",
        },
        "policy_count": len(results),
        "strict_pass_count": int(sum(row["strict_pass"] for row in results)),
        "robust_pass_count": len(robust),
        "selected": selected,
        "decision": "DYNAMIC_RENEWAL_CANDIDATE" if selected else "KEEP_STATIC_EXTENSION",
        "results": results,
        "data": frame_meta,
        "inputs": {
            "profit_ledger": str(PROFIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "profit_ledger_sha256": _sha256(PROFIT_LEDGER),
            "exit_ledger": str(EXIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "exit_ledger_sha256": _sha256(EXIT_LEDGER),
        },
        "artifacts": {},
    }
    summary = pd.DataFrame(
        [
            {
                "policy": row["policy"]["name"],
                "strict_pass": row["strict_pass"],
                "neighborhood_support": row["neighborhood_support"],
                "robust_pass": row["robust_pass"],
                **{key: value for key, value in row["metrics"].items() if not isinstance(value, (dict, list))},
            }
            for row in results
        ]
    )
    lines = ["# Sideways LONG dynamic renewal", "", f"Decision: **{report['decision']}**", ""]
    if selected:
        metrics = selected["metrics"]
        lines.extend(
            [
                f"Selected: **`{selected['policy']['name']}`**",
                "",
                f"- Alpha vs static: **{metrics['alpha_vs_static_bps']:,.1f} bps**",
                f"- Train / holdout: **{metrics['train_alpha_vs_static_bps']:,.1f} / {metrics['holdout_alpha_vs_static_bps']:,.1f} bps**",
                f"- Positive folds: **{metrics['positive_alpha_folds']}/6**",
                f"- Renewed: **{metrics['renewed_count']}**",
                f"- Neighborhood support: **{selected['neighborhood_support']}**",
            ]
        )
    lines.extend(["", "Risk guard and the first validated 18-hour extension are immutable.", ""])
    return report, summary, pd.concat(ledgers, ignore_index=True), "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report, summary, ledger, markdown = run()
    paths = {"json": Path(args.save).resolve(), "csv": Path(args.csv).resolve(), "ledger": Path(args.ledger).resolve(), "markdown": Path(args.markdown).resolve()}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths["csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    ledger.to_csv(paths["ledger"], index=False, encoding="utf-8-sig", float_format="%.12g")
    paths["markdown"].write_text(markdown, encoding="utf-8")
    report["artifacts"] = {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items() if key != "json"}
    report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "selected": report["selected"] and report["selected"]["policy"]["name"], "robust_pass_count": report["robust_pass_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
