# -*- coding: utf-8 -*-
"""Causal dynamic profit-exit state machine for the Sideways LONG sleeve.

The entry logic and -650 bps risk guard are immutable.  Dynamic management can
start only at the source horizon and only after the already validated
continuation activation.  Decisions use closed bars; an invalidation detected
at close is filled at the next bar open.  The selected static extension remains
the benchmark, not merely the guarded source exit.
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


VERSION = "dynamic_profit_exit_lab_v1"
CANDIDATE_ID = "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER"
GUARD = "side_long_hard650"
STATIC_POLICY = "extend18_ret600_stale3"
EXIT_LEDGER = ROOT / "analysis/reports/five_strategy_candidate_exit_trade_ledger_20260903.csv"
PROFIT_LEDGER = ROOT / "analysis/reports/five_strategy_profit_harvest_trade_ledger_20260904.csv"
DEFAULT_JSON = ROOT / "analysis/reports/sideways_long_dynamic_profit_exit_20260904.json"
DEFAULT_CSV = ROOT / "analysis/reports/sideways_long_dynamic_profit_exit_summary_20260904.csv"
DEFAULT_LEDGER = ROOT / "analysis/reports/sideways_long_dynamic_profit_exit_trade_ledger_20260904.csv"
DEFAULT_MD = ROOT / "analysis/reports/sideways_long_dynamic_profit_exit_20260904.md"


@dataclass(frozen=True)
class DynamicPolicy:
    name: str
    family: str
    maximum_extension_bars: int
    activation_min_return_bps: float = 600.0
    activation_max_bars_since_high: int = 3
    stale_bars: int = 6
    giveback_bps: float = 300.0
    momentum_floor_bps: float = 0.0
    use_participation_confirmation: bool = False


def _policies() -> tuple[DynamicPolicy, ...]:
    return tuple(
        DynamicPolicy(
            name=f"dynamic_{'context' if context else 'price'}_ext{extension}_stale{stale}_gb{giveback}",
            family="context_confirmed_state_machine" if context else "price_state_machine",
            maximum_extension_bars=extension,
            stale_bars=stale,
            giveback_bps=float(giveback),
            use_participation_confirmation=context,
        )
        for context in (False, True)
        for extension in (18, 24, 36)
        for stale in (4, 6, 9)
        for giveback in (250, 400)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dynamic_frame(symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame, price_meta = _load_1h(symbol)
    frame = frame.copy()
    close = pd.to_numeric(frame["close"], errors="coerce")
    quote = pd.to_numeric(frame.get("quote_volume"), errors="coerce")
    delta_quote = pd.to_numeric(frame.get("taker_buy_quote_volume"), errors="coerce") - pd.to_numeric(
        frame.get("taker_sell_quote_volume"), errors="coerce"
    )
    frame["flow3"] = delta_quote.rolling(3, min_periods=3).sum() / quote.rolling(3, min_periods=3).sum().replace(0.0, np.nan)
    frame["momentum6_bps"] = close.pct_change(6) * 10000.0

    metrics_path = ROOT / "data/futures_context" / f"{symbol}USDT_metrics_5m.parquet"
    metrics = pd.read_parquet(metrics_path, columns=["create_time", "sum_open_interest_value"])
    metrics["timestamp"] = pd.to_datetime(metrics["create_time"], utc=True, errors="coerce")
    metrics["oi"] = pd.to_numeric(metrics["sum_open_interest_value"], errors="coerce")
    hourly = metrics.dropna(subset=["timestamp", "oi"]).set_index("timestamp")[["oi"]].sort_index().resample("1h").last()
    hourly["oi6_bps"] = hourly["oi"].pct_change(6) * 10000.0
    frame = frame.join(hourly[["oi6_bps"]], how="left")
    return frame, {
        "price": price_meta,
        "metrics_path": str(metrics_path.relative_to(ROOT)).replace("\\", "/"),
        "metrics_sha256": _sha256(metrics_path),
        "metrics_rows": int(len(metrics)),
        "oi_start": hourly.index.min().isoformat(),
        "oi_end": hourly.index.max().isoformat(),
    }


def _path_state(
    frame: pd.DataFrame,
    *,
    start: int,
    index: int,
    entry: float,
    policy: DynamicPolicy,
) -> dict[str, Any]:
    highs = frame["high"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    favorable = highs[start : index + 1]
    peak_offset = int(np.flatnonzero(np.isclose(favorable, np.nanmax(favorable), rtol=0.0, atol=1e-12))[-1])
    bars_since_high = index - start - peak_offset
    current_bps = _gross("LONG", entry, float(closes[index]))
    peak_bps = _gross("LONG", entry, float(np.nanmax(favorable)))
    giveback_bps = peak_bps - current_bps
    lookback = min(6, index - start)
    momentum_bps = _gross("LONG", float(closes[index - lookback]), float(closes[index])) if lookback else 0.0
    ema20 = float(frame.iloc[index]["ema20"])
    structure_broken = bool(np.isfinite(ema20) and closes[index] < ema20)
    flow3 = float(frame.iloc[index]["flow3"])
    oi6 = float(frame.iloc[index]["oi6_bps"])
    participation_available = bool(np.isfinite(flow3) and np.isfinite(oi6))
    participation_broken = bool(participation_available and flow3 < 0.0 and oi6 < 0.0)
    price_votes = {
        "stale": bars_since_high >= policy.stale_bars,
        "momentum": momentum_bps < policy.momentum_floor_bps,
        "giveback": giveback_bps >= policy.giveback_bps,
        "structure": structure_broken,
    }
    vote_count = int(sum(price_votes.values()))
    invalidated = vote_count >= 3
    if policy.use_participation_confirmation:
        # Context may confirm a two-vote price warning, but missing context may
        # never manufacture an exit.
        invalidated = bool(invalidated or (vote_count >= 2 and participation_broken))
    state = "EXPANDING"
    if invalidated:
        state = "INVALIDATED"
    elif vote_count >= 2:
        state = "DECAYING"
    elif vote_count == 1:
        state = "PAUSING"
    return {
        "state": state,
        "current_bps": current_bps,
        "peak_bps": peak_bps,
        "giveback_bps": giveback_bps,
        "bars_since_high": bars_since_high,
        "momentum_bps": momentum_bps,
        "flow3": flow3 if np.isfinite(flow3) else None,
        "oi6_bps": oi6 if np.isfinite(oi6) else None,
        "participation_available": participation_available,
        "participation_broken": participation_broken,
        "price_votes": price_votes,
        "price_vote_count": vote_count,
        "invalidated": invalidated,
    }


def _simulate(
    row: Mapping[str, Any],
    frame: pd.DataFrame,
    funding: tuple[np.ndarray, np.ndarray, dict[str, Any]],
    policy: DynamicPolicy,
    static_row: Mapping[str, Any],
) -> dict[str, Any]:
    entry = float(row["entry_price"])
    entry_time = pd.Timestamp(row["entry_time"])
    source_exit_time = pd.Timestamp(row["scheduled_exit_time"])
    start = int(frame.index.get_loc(entry_time))
    source_deadline = int(frame.index.get_loc(source_exit_time))
    final_deadline = min(len(frame) - 1, source_deadline + policy.maximum_extension_bars)
    stop = float(row["initial_stop_price"])
    activation = False
    pending_exit = False
    state_counts = {state: 0 for state in ("EXPANDING", "PAUSING", "DECAYING", "INVALIDATED")}
    exit_reason = "SOURCE_MAX_TIME"
    exit_price = float(frame.iloc[source_deadline]["close"])
    exit_index = source_deadline
    activation_state: dict[str, Any] | None = None
    final_state: dict[str, Any] | None = None

    for index in range(start, final_deadline + 1):
        bar = frame.iloc[index]
        opening, low, close = map(float, (bar["open"], bar["low"], bar["close"]))
        if pending_exit:
            exit_price, exit_index, exit_reason = opening, index, "DYNAMIC_INVALIDATION_NEXT_OPEN"
            break
        if low <= stop:
            exit_price = opening if opening < stop else stop
            exit_index, exit_reason = index, "PROTECTIVE_STOP"
            break
        if index < source_deadline:
            continue
        state = _path_state(frame, start=start, index=index, entry=entry, policy=policy)
        final_state = state
        if index == source_deadline:
            activation = bool(
                state["current_bps"] >= policy.activation_min_return_bps
                and state["momentum_bps"] >= 0.0
                and state["bars_since_high"] <= policy.activation_max_bars_since_high
            )
            activation_state = state
            if not activation:
                exit_price, exit_index, exit_reason = close, index, "SOURCE_MAX_TIME"
                break
        if activation:
            state_counts[str(state["state"])] += 1
            if bool(state["invalidated"]) and index < final_deadline:
                pending_exit = True
                continue
        if index == final_deadline:
            exit_price, exit_index, exit_reason = close, index, "DYNAMIC_MAX_EXTENSION"
            break

    exit_time = pd.Timestamp(frame.index[exit_index])
    net = _gross("LONG", entry, exit_price) + _funding_pnl_bps("LONG", entry_time, exit_time, funding) - BASE_COST_BPS
    guard_net = float(row["net_return_bps"])
    static_net = float(static_row["net_return_bps"])
    return {
        "candidate_id": CANDIDATE_ID,
        "policy": policy.name,
        "family": policy.family,
        "symbol": row["symbol"],
        "side": "LONG",
        "entry_time": entry_time.isoformat(),
        "entry_price": entry,
        "source_exit_time": source_exit_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "initial_stop_distance_bps": float(row["initial_stop_distance_bps"]),
        "guard_hypothesis": GUARD,
        "guard_net_bps": guard_net,
        "static_net_bps": static_net,
        "net_return_bps": float(net),
        "alpha_vs_guard_bps": float(net - guard_net),
        "alpha_vs_static_bps": float(net - static_net),
        "activated": activation,
        "bars_extended": max(0, exit_index - source_deadline),
        "state_counts": json.dumps(state_counts, separators=(",", ":")),
        "activation_state": json.dumps(activation_state, separators=(",", ":"), default=str) if activation_state else None,
        "final_state": json.dumps(final_state, separators=(",", ":"), default=str) if final_state else None,
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values(["entry_time", "symbol"], kind="stable").reset_index(drop=True)
    times = pd.to_datetime(ordered["entry_time"], utc=True)
    cutoff = times.min() + (times.max() - times.min()) * 0.70
    train = ordered[times < cutoff]
    holdout = ordered[times >= cutoff]
    fold_alpha = [float(ordered.iloc[indexes]["alpha_vs_static_bps"].sum()) for indexes in np.array_split(np.arange(len(ordered)), 6)]
    positive = ordered.loc[ordered["alpha_vs_static_bps"] > 0.0, "alpha_vs_static_bps"].sort_values(ascending=False)
    positive_total = float(positive.sum())
    return {
        "full": _summary(ordered.rename(columns={"net_return_bps": "net_return_bps"})),
        "train": _summary(train),
        "holdout": _summary(holdout),
        "alpha_vs_guard_bps": float(ordered["alpha_vs_guard_bps"].sum()),
        "alpha_vs_static_bps": float(ordered["alpha_vs_static_bps"].sum()),
        "train_alpha_vs_static_bps": float(train["alpha_vs_static_bps"].sum()),
        "holdout_alpha_vs_static_bps": float(holdout["alpha_vs_static_bps"].sum()),
        "positive_alpha_folds": int(sum(value > 1.0 for value in fold_alpha)),
        "fold_alpha_bps": fold_alpha,
        "activation_count": int(ordered["activated"].sum()),
        "dynamic_exit_count": int((ordered["exit_reason"] == "DYNAMIC_INVALIDATION_NEXT_OPEN").sum()),
        "average_bars_extended": float(ordered.loc[ordered["activated"], "bars_extended"].mean()) if ordered["activated"].any() else 0.0,
        "top1_positive_contribution_pct": 100.0 * float(positive.iloc[:1].sum()) / positive_total if positive_total > 0 else None,
        "top3_positive_contribution_pct": 100.0 * float(positive.iloc[:3].sum()) / positive_total if positive_total > 0 else None,
    }


def run() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, str]:
    exits = pd.read_csv(EXIT_LEDGER)
    source = exits[(exits["candidate_id"] == CANDIDATE_ID) & (exits["hypothesis"] == GUARD)].copy()
    source["entry_time"] = pd.to_datetime(source["entry_time"], utc=True)
    source["scheduled_exit_time"] = pd.to_datetime(source["scheduled_exit_time"], utc=True)
    profit = pd.read_csv(PROFIT_LEDGER)
    static = profit[(profit["candidate_id"] == CANDIDATE_ID) & (profit["policy"] == STATIC_POLICY)].copy()
    static["entry_time"] = pd.to_datetime(static["entry_time"], utc=True)
    static_lookup = {(str(row.symbol), pd.Timestamp(row.entry_time)): row._asdict() for row in static.itertuples(index=False)}
    frames: dict[str, pd.DataFrame] = {}
    frame_meta: dict[str, Any] = {}
    funding = {}
    for symbol in ("BTC", "ETH", "SOL"):
        frames[symbol], frame_meta[symbol] = _load_dynamic_frame(symbol)
        funding[symbol] = _funding_lookup(symbol)

    result_rows = []
    trade_frames = []
    policies = _policies()
    records = source.to_dict("records")
    for policy in policies:
        ledger = pd.DataFrame(
            [
                _simulate(
                    row,
                    frames[str(row["symbol"])],
                    funding[str(row["symbol"])],
                    policy,
                    static_lookup[(str(row["symbol"]), pd.Timestamp(row["entry_time"]))],
                )
                for row in records
            ]
        )
        metrics = _evaluate(ledger)
        gate = bool(
            metrics["train_alpha_vs_static_bps"] > 1.0
            and metrics["holdout_alpha_vs_static_bps"] > 1.0
            and metrics["positive_alpha_folds"] >= 4
            and metrics["dynamic_exit_count"] >= 5
            and (metrics["top1_positive_contribution_pct"] or 100.0) <= 50.0
        )
        result_rows.append({"policy": asdict(policy), "metrics": metrics, "strict_pass": gate})
        ledger["strict_pass"] = gate
        trade_frames.append(ledger)

    for row in result_rows:
        policy = row["policy"]
        neighbors = 0
        if row["strict_pass"]:
            for other in result_rows:
                candidate = other["policy"]
                if candidate["name"] == policy["name"] or candidate["family"] != policy["family"]:
                    continue
                distance = int(candidate["maximum_extension_bars"] != policy["maximum_extension_bars"])
                distance += int(candidate["stale_bars"] != policy["stale_bars"])
                distance += int(candidate["giveback_bps"] != policy["giveback_bps"])
                if distance == 1 and other["metrics"]["train_alpha_vs_static_bps"] > 1.0 and other["metrics"]["holdout_alpha_vs_static_bps"] > 1.0:
                    neighbors += 1
        row["neighborhood_support"] = neighbors
        row["robust_pass"] = bool(row["strict_pass"] and neighbors >= 1)
    robust = [row for row in result_rows if row["robust_pass"]]
    selected = max(robust, key=lambda item: item["metrics"]["train_alpha_vs_static_bps"]) if robust else None
    report = {
        "schema_version": VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "candidate_id": CANDIDATE_ID,
        "contract": {
            "entry": "frozen",
            "risk_guard": GUARD,
            "risk_guard_mutable": False,
            "benchmark_profit_policy": STATIC_POLICY,
            "activation": "source close return>=600bps, momentum6>=0, high age<=3",
            "decision_timing": "closed 1h bar; invalidation fills next bar open",
            "intrabar_priority": "protective stop before profit state",
            "selection": "train alpha versus static ranks; holdout positive; >=4/6 folds; concentration and neighborhood gates",
        },
        "selected": selected,
        "policy_count": len(result_rows),
        "strict_pass_count": int(sum(row["strict_pass"] for row in result_rows)),
        "robust_pass_count": len(robust),
        "decision": "DYNAMIC_PROFIT_EXIT_CANDIDATE" if selected else "KEEP_STATIC_EXTENSION",
        "results": result_rows,
        "data": frame_meta,
        "inputs": {
            "exit_ledger": str(EXIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "exit_ledger_sha256": _sha256(EXIT_LEDGER),
            "profit_ledger": str(PROFIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "profit_ledger_sha256": _sha256(PROFIT_LEDGER),
        },
        "artifacts": {},
    }
    summary = pd.DataFrame(
        [
            {
                "policy": row["policy"]["name"],
                "family": row["policy"]["family"],
                "strict_pass": row["strict_pass"],
                "neighborhood_support": row["neighborhood_support"],
                "robust_pass": row["robust_pass"],
                **{key: value for key, value in row["metrics"].items() if not isinstance(value, (dict, list))},
            }
            for row in result_rows
        ]
    )
    lines = [
        "# Sideways LONG dynamic profit exit",
        "",
        f"Decision: **{report['decision']}**",
        "",
        "Frozen benchmark: `side_long_hard650 + extend18_ret600_stale3`.",
        "",
    ]
    if selected:
        metrics = selected["metrics"]
        lines.extend(
            [
                f"Selected: **`{selected['policy']['name']}`**",
                "",
                f"- Alpha versus static: **{metrics['alpha_vs_static_bps']:,.1f} bps**",
                f"- Train / holdout: **{metrics['train_alpha_vs_static_bps']:,.1f} / {metrics['holdout_alpha_vs_static_bps']:,.1f} bps**",
                f"- Positive folds: **{metrics['positive_alpha_folds']}/6**",
                f"- Dynamic exits: **{metrics['dynamic_exit_count']}**",
                f"- Neighborhood support: **{selected['neighborhood_support']}**",
            ]
        )
    lines.extend(["", "Sleeve pass is not portfolio pass and performs no promotion.", ""])
    return report, summary, pd.concat(trade_frames, ignore_index=True), "\n".join(lines)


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
