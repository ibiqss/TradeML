# -*- coding: utf-8 -*-
"""Retired same-symbol rotation experiment for the five-strategy portfolio.

When a new same-symbol signal arrives while another sleeve is open, the lab
compares train-calibrated expected new-trade edge with the incumbent's expected
remaining edge.  It never uses the eventual outcome in the decision.  The
first 50% of entry time calibrates lookup tables, the next 20% selects a policy
and the final 30% is locked holdout evidence.  The experiment is retained only
for audit: the real portfolio contract permits independent sleeves to hold the
same symbol concurrently, so its same-symbol baseline is not deployable.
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

from analysis.strategy_factory.candidate_exit_engine_lab import BASE_COST_BPS, _funding_lookup, _funding_pnl_bps, _gross, _load_1h, _summary  # noqa: E402
from analysis.strategy_factory.profit_portfolio_ablation_lab import _source_for_choices  # noqa: E402
from analysis.strategy_factory.risk_leverage_portfolio_pareto_lab import CANDIDATE_PRIORITY, PROFIT_LEDGER, _replay as _risk_replay  # noqa: E402


VERSION = "opportunity_aware_rotation_lab_v2"
POLICY_REPORT = ROOT / "analysis/reports/five_strategy_profit_portfolio_policy_search_20260904.json"
DEFAULT_JSON = ROOT / "analysis/reports/five_strategy_opportunity_aware_rotation_20260904.json"
DEFAULT_CSV = ROOT / "analysis/reports/five_strategy_opportunity_aware_rotation_summary_20260904.csv"
DEFAULT_LEDGER = ROOT / "analysis/reports/five_strategy_opportunity_aware_rotation_trade_ledger_20260904.csv"
DEFAULT_DECISIONS = ROOT / "analysis/reports/five_strategy_opportunity_aware_rotation_decisions_20260904.csv"
DEFAULT_MD = ROOT / "analysis/reports/five_strategy_opportunity_aware_rotation_20260904.md"


@dataclass(frozen=True)
class RotationPolicy:
    name: str
    eligibility: str
    minimum_age_hours: int
    advantage_buffer_bps: float


def _policies() -> tuple[RotationPolicy, ...]:
    return tuple(
        RotationPolicy(
            name=f"rotate_{eligibility}_age{age}_buffer{buffer}",
            eligibility=eligibility,
            minimum_age_hours=age,
            advantage_buffer_bps=float(buffer),
        )
        for eligibility in ("opposite_only", "priority_or_opposite", "any")
        for age in (6, 12)
        for buffer in (0, 100, 200)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _final_price(row: Mapping[str, Any]) -> float:
    realizations = json.loads(str(row["realizations"]))
    # Current selected policies are full-position exits.  Keep a defensive
    # weighted price for any future partial policy.
    return float(sum(float(item["fraction"]) * float(item["price"]) for item in realizations))


def _pnl_bucket(value: float) -> str:
    if value < 0.0:
        return "NEG"
    if value < 200.0:
        return "P0_200"
    if value < 600.0:
        return "P200_600"
    return "P600_PLUS"


def _state(frame: pd.DataFrame, row: Mapping[str, Any], timestamp: pd.Timestamp, mark_price: float) -> dict[str, Any]:
    entry_time = pd.Timestamp(row["entry_time"])
    entry_price = float(row["entry_price"])
    side = str(row["side"])
    age_hours = max(0.0, (timestamp - entry_time).total_seconds() / 3600.0)
    # Decisions are made at the incoming trade's bar open.  The current bar's
    # close is not known yet, so momentum/state must stop at the prior closed
    # candle.  The executable mark itself is supplied separately (the open).
    position = int(frame.index.searchsorted(timestamp, side="left")) - 1
    entry_position = int(frame.index.searchsorted(entry_time, side="left"))
    position = max(entry_position, min(position, len(frame) - 1))
    closes = frame["close"].to_numpy(dtype=float)
    lookback = min(6, position - entry_position)
    momentum = _gross(side, float(closes[position - lookback]), float(closes[position])) if lookback else 0.0
    current = _gross(side, entry_price, mark_price)
    return {
        "age_hours": age_hours,
        "age_bucket": int(age_hours // 12),
        "pnl_bucket": _pnl_bucket(current),
        "momentum_sign": "POS" if momentum >= 0.0 else "NEG",
        "current_return_bps": current,
        "momentum6_bps": momentum,
    }


def _build_expectancy(
    calibration: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    funding: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]],
) -> dict[str, Any]:
    signal_stats = calibration.groupby(["candidate_id", "symbol"])["net_return_bps"].agg(["mean", "count"])
    candidate_stats = calibration.groupby("candidate_id")["net_return_bps"].agg(["mean", "count"])
    samples = []
    for row in calibration.to_dict("records"):
        symbol = str(row["symbol"])
        side = str(row["side"])
        frame = frames[symbol]
        entry_time = pd.Timestamp(row["entry_time"])
        exit_time = pd.Timestamp(row["exit_time"])
        entry_pos = int(frame.index.searchsorted(entry_time, side="left"))
        exit_pos = int(frame.index.searchsorted(exit_time, side="right")) - 1
        final_price = float(row["final_price"])
        for age in range(6, int((exit_time - entry_time).total_seconds() // 3600), 6):
            timestamp = entry_time + pd.Timedelta(hours=age)
            position = int(frame.index.searchsorted(timestamp, side="left")) - 1
            if position <= entry_pos or position >= exit_pos:
                continue
            mark = float(frame.iloc[position]["close"])
            state = _state(frame, row, timestamp, mark)
            remaining = _gross(side, mark, final_price) + _funding_pnl_bps(side, timestamp, exit_time, funding[symbol])
            samples.append({"candidate_id": row["candidate_id"], "symbol": symbol, **state, "remaining_edge_bps": remaining})
    remaining = pd.DataFrame(samples)
    levels = []
    keys = ["candidate_id", "symbol", "age_bucket", "pnl_bucket", "momentum_sign"]
    for width in (5, 4, 3, 2, 1):
        use = keys[:width]
        table = remaining.groupby(use)["remaining_edge_bps"].agg(["mean", "count"]).reset_index()
        lookup = {
            tuple(str(row[key]) for key in use): (float(row["mean"]), int(row["count"]))
            for row in table.to_dict("records")
        }
        levels.append((use, lookup))
    return {"signal_stats": signal_stats, "candidate_stats": candidate_stats, "remaining_levels": levels, "remaining_samples": int(len(remaining))}


def _new_edge(model: dict[str, Any], candidate_id: str, symbol: str) -> tuple[float, int, str]:
    key = (candidate_id, symbol)
    if key in model["signal_stats"].index:
        row = model["signal_stats"].loc[key]
        if int(row["count"]) >= 10:
            return float(row["mean"]), int(row["count"]), "candidate_symbol"
    row = model["candidate_stats"].loc[candidate_id]
    return float(row["mean"]), int(row["count"]), "candidate"


def _remaining_edge(model: dict[str, Any], candidate_id: str, symbol: str, state: Mapping[str, Any]) -> tuple[float, int, str]:
    values = {
        "candidate_id": candidate_id,
        "symbol": symbol,
        "age_bucket": state["age_bucket"],
        "pnl_bucket": state["pnl_bucket"],
        "momentum_sign": state["momentum_sign"],
    }
    for keys, lookup in model["remaining_levels"]:
        match = lookup.get(tuple(str(values[key]) for key in keys))
        if match is not None and int(match[1]) >= (8 if len(keys) >= 3 else 15):
            return float(match[0]), int(match[1]), "+".join(keys)
    return 0.0, 0, "fallback_zero"


def _eligible(policy: RotationPolicy, incumbent: Mapping[str, Any], incoming: Mapping[str, Any], age_hours: float) -> bool:
    if age_hours < policy.minimum_age_hours:
        return False
    opposite = str(incumbent["side"]) != str(incoming["side"])
    if policy.eligibility == "opposite_only":
        return opposite
    if policy.eligibility == "priority_or_opposite":
        return opposite or int(incoming["priority"]) < int(incumbent["priority"])
    return True


def _early_net(
    incumbent: Mapping[str, Any],
    timestamp: pd.Timestamp,
    mark_price: float,
    funding: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]],
) -> float:
    side, symbol = str(incumbent["side"]), str(incumbent["symbol"])
    return _gross(side, float(incumbent["entry_price"]), mark_price) + _funding_pnl_bps(
        side, pd.Timestamp(incumbent["entry_time"]), timestamp, funding[symbol]
    ) - BASE_COST_BPS


def _replay_rotation(
    source: pd.DataFrame,
    model: dict[str, Any],
    policy: RotationPolicy | None,
    frames: dict[str, pd.DataFrame],
    funding: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = source.sort_values(["entry_time", "priority", "candidate_id", "symbol"], kind="stable")
    open_by_symbol: dict[str, dict[str, Any]] = {}
    closed, decisions = [], []

    def settle_before(timestamp: pd.Timestamp) -> None:
        for symbol, incumbent in list(open_by_symbol.items()):
            if pd.Timestamp(incumbent["exit_time"]) <= timestamp:
                closed.append({**incumbent, "realized_net_bps": float(incumbent["net_return_bps"]), "rotation_exit": False})
                del open_by_symbol[symbol]

    for timestamp, group in ordered.groupby("entry_time", sort=True):
        timestamp = pd.Timestamp(timestamp)
        settle_before(timestamp)
        for incoming in group.to_dict("records"):
            symbol = str(incoming["symbol"])
            incumbent = open_by_symbol.get(symbol)
            if incumbent is None:
                open_by_symbol[symbol] = dict(incoming)
                continue
            mark_price = float(incoming["entry_price"])
            state = _state(frames[symbol], incumbent, timestamp, mark_price)
            new_edge, new_count, new_level = _new_edge(model, str(incoming["candidate_id"]), symbol)
            remaining_edge, remaining_count, remaining_level = _remaining_edge(
                model, str(incumbent["candidate_id"]), symbol, state
            )
            advantage = new_edge - remaining_edge
            can_rotate = bool(policy is not None and _eligible(policy, incumbent, incoming, state["age_hours"]))
            rotate = bool(can_rotate and advantage > float(policy.advantage_buffer_bps))
            decisions.append(
                {
                    "decision_time": timestamp.isoformat(),
                    "symbol": symbol,
                    "incumbent_candidate_id": incumbent["candidate_id"],
                    "incoming_candidate_id": incoming["candidate_id"],
                    "incumbent_side": incumbent["side"],
                    "incoming_side": incoming["side"],
                    **state,
                    "expected_new_edge_bps": new_edge,
                    "expected_new_edge_count": new_count,
                    "expected_new_edge_level": new_level,
                    "expected_remaining_edge_bps": remaining_edge,
                    "expected_remaining_edge_count": remaining_count,
                    "expected_remaining_edge_level": remaining_level,
                    "expected_advantage_bps": advantage,
                    "eligible": can_rotate,
                    "rotate": rotate,
                    "policy": policy.name if policy else "hold_control",
                }
            )
            if not rotate:
                continue
            early_net = _early_net(incumbent, timestamp, mark_price, funding)
            closed.append(
                {
                    **incumbent,
                    "exit_time": timestamp,
                    "net_return_bps": early_net,
                    "realized_net_bps": early_net,
                    "rotation_exit": True,
                    "rotated_to_candidate_id": incoming["candidate_id"],
                }
            )
            open_by_symbol[symbol] = dict(incoming)
    for incumbent in open_by_symbol.values():
        closed.append({**incumbent, "realized_net_bps": float(incumbent["net_return_bps"]), "rotation_exit": False})
    return pd.DataFrame(closed).sort_values(["exit_time", "candidate_id", "symbol"], kind="stable"), pd.DataFrame(decisions)


def _metrics(rotated: pd.DataFrame, control: pd.DataFrame) -> dict[str, Any]:
    alpha = float(rotated["realized_net_bps"].sum() - control["realized_net_bps"].sum())
    rotation_count = int(rotated["rotation_exit"].sum())
    contributions = rotated.loc[rotated["rotation_exit"], "realized_net_bps"].abs().sort_values(ascending=False)
    return {
        "trade_count": int(len(rotated)),
        "rotation_count": rotation_count,
        "net_return_bps": float(rotated["realized_net_bps"].sum()),
        "control_net_return_bps": float(control["realized_net_bps"].sum()),
        "rotation_alpha_bps": alpha,
        "rotation_alpha_stress10_bps": alpha - rotation_count * 10.0,
        "rotation_alpha_stress20_bps": alpha - rotation_count * 20.0,
        "profit_factor": _summary(rotated, "realized_net_bps")["profit_factor"],
        "max_drawdown_bps": _summary(rotated, "realized_net_bps")["max_drawdown_bps"],
        "top1_rotated_notional_contribution_pct": float(100.0 * contributions.iloc[0] / contributions.sum()) if len(contributions) and contributions.sum() > 0 else None,
    }


def _expanding_walk_forward(
    source: pd.DataFrame,
    policy: RotationPolicy,
    frames: dict[str, pd.DataFrame],
    funding: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]],
) -> dict[str, Any]:
    """Evaluate one already-selected policy with train-only expanding folds."""
    start, end = source["entry_time"].min(), source["entry_time"].max()
    boundaries = [start + (end - start) * (index / 6.0) for index in range(7)]
    folds: list[dict[str, Any]] = []
    for index in range(1, 6):
        train = source[source["entry_time"] < boundaries[index]].copy()
        test = source[
            (source["entry_time"] >= boundaries[index])
            & (source["entry_time"] < boundaries[index + 1])
        ].copy()
        if train.empty or test.empty:
            continue
        model = _build_expectancy(train, frames, funding)
        control = _replay_rotation(test, model, None, frames, funding)[0]
        rotated = _replay_rotation(test, model, policy, frames, funding)[0]
        metrics = _metrics(rotated, control)
        folds.append(
            {
                "fold": index,
                "train_end": boundaries[index].isoformat(),
                "test_start": boundaries[index].isoformat(),
                "test_end": boundaries[index + 1].isoformat(),
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                **metrics,
            }
        )
    positive = sum(float(row["rotation_alpha_stress20_bps"]) > 0.0 for row in folds)
    total_alpha = float(sum(float(row["rotation_alpha_bps"]) for row in folds))
    total_stress20 = float(sum(float(row["rotation_alpha_stress20_bps"]) for row in folds))
    return {
        "folds": folds,
        "positive_stress20_folds": int(positive),
        "fold_count": int(len(folds)),
        "total_alpha_bps": total_alpha,
        "total_stress20_alpha_bps": total_stress20,
        "pass": bool(len(folds) == 5 and positive >= 4 and total_stress20 > 0.0),
    }


def _compound_comparison(rotated: pd.DataFrame, control: pd.DataFrame) -> dict[str, Any]:
    """Compare economic effect under the current balanced research reference."""
    common = {
        "risk_pct": 0.04,
        "leverage": 3.0,
        "wallet_utilization": 1.0,
        "cost_buffer_pct": 0.004,
        "global_open_risk_cap_pct": 0.15,
        "symbol_lock": True,
    }
    control_result, _ = _risk_replay(control, **common)
    rotated_result, _ = _risk_replay(rotated, **common)
    stressed = rotated.copy()
    stressed.loc[stressed["rotation_exit"].astype(bool), "net_return_bps"] = (
        stressed.loc[stressed["rotation_exit"].astype(bool), "net_return_bps"].astype(float) - 20.0
    )
    stressed_result, _ = _risk_replay(stressed, **common)
    return {
        "profile": {
            "risk_per_trade_pct": 4.0,
            "leverage": 3.0,
            "global_open_risk_cap_pct": 15.0,
            "cost_buffer_pct": 0.4,
            "initial_equity_usd": 100.0,
        },
        "control": control_result,
        "rotated": rotated_result,
        "rotated_stress20": stressed_result,
        "final_equity_delta_usd": float(rotated_result["final_equity_usd"] - control_result["final_equity_usd"]),
        "stress20_final_equity_delta_usd": float(
            stressed_result["final_equity_usd"] - control_result["final_equity_usd"]
        ),
        "at_risk_dd_delta_pct": float(
            rotated_result["max_equity_at_risk_dd_pct"] - control_result["max_equity_at_risk_dd_pct"]
        ),
    }


def run() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    policy_report = json.loads(POLICY_REPORT.read_text(encoding="utf-8"))
    choices = {str(k): str(v) for k, v in policy_report["portfolio_selected_policies"].items()}
    profit_ledger = pd.read_csv(PROFIT_LEDGER)
    source = _source_for_choices(profit_ledger, choices)
    source["final_price"] = source.apply(_final_price, axis=1)
    source["priority"] = source["candidate_id"].map(CANDIDATE_PRIORITY).fillna(999).astype(int)
    start, end = source["entry_time"].min(), source["entry_time"].max()
    calibration_end = start + (end - start) * 0.50
    validation_end = start + (end - start) * 0.70
    calibration = source[source["entry_time"] < calibration_end].copy()
    validation = source[(source["entry_time"] >= calibration_end) & (source["entry_time"] < validation_end)].copy()
    holdout = source[source["entry_time"] >= validation_end].copy()
    frames = {symbol: _load_1h(symbol)[0] for symbol in ("BTC", "ETH", "SOL")}
    funding = {symbol: _funding_lookup(symbol) for symbol in ("BTC", "ETH", "SOL")}
    model = _build_expectancy(calibration, frames, funding)

    windows = {"validation": validation, "holdout": holdout, "full": source}
    controls = {window: _replay_rotation(sample, model, None, frames, funding)[0] for window, sample in windows.items()}
    summary_rows, all_ledgers, all_decisions, results = [], [], [], []
    for policy in _policies():
        metrics = {}
        ledgers = {}
        for window, sample in windows.items():
            ledger, decisions = _replay_rotation(sample, model, policy, frames, funding)
            ledgers[window] = ledger
            metrics[window] = _metrics(ledger, controls[window])
            ledger["window"] = window
            ledger["policy"] = policy.name
            decisions["window"] = window
            all_ledgers.append(ledger)
            all_decisions.append(decisions)
        validation_pass = bool(
            metrics["validation"]["rotation_alpha_stress20_bps"] > 1.0
            and metrics["validation"]["rotation_count"] >= 10
        )
        selection_eligible = policy.eligibility == "priority_or_opposite"
        result = {
            "policy": asdict(policy),
            "metrics": metrics,
            "validation_pass": validation_pass,
            "selection_eligible": selection_eligible,
        }
        results.append(result)
        summary_rows.append(
            {
                "policy": policy.name,
                "eligibility": policy.eligibility,
                "minimum_age_hours": policy.minimum_age_hours,
                "advantage_buffer_bps": policy.advantage_buffer_bps,
                "validation_pass": validation_pass,
                "selection_eligible": selection_eligible,
                **{f"{window}_{key}": value for window, values in metrics.items() for key, value in values.items()},
            }
        )
    for row in results:
        policy = row["policy"]
        neighbors = sum(
            other["validation_pass"]
            and other["policy"]["eligibility"] == policy["eligibility"]
            and other["policy"]["name"] != policy["name"]
            and (
                int(other["policy"]["minimum_age_hours"] != policy["minimum_age_hours"])
                + int(other["policy"]["advantage_buffer_bps"] != policy["advantage_buffer_bps"])
            )
            == 1
            for other in results
        )
        row["neighborhood_support"] = int(neighbors)
        row["robust_validation_pass"] = bool(
            row["selection_eligible"] and row["validation_pass"] and neighbors >= 2
        )
    passed = [row for row in results if row["robust_validation_pass"]]
    selected = max(passed, key=lambda row: row["metrics"]["validation"]["rotation_alpha_stress20_bps"]) if passed else None
    selected_ledger = pd.DataFrame()
    selected_decisions = pd.DataFrame()
    holdout_pass = False
    walk_forward: dict[str, Any] | None = None
    compound: dict[str, Any] | None = None
    if selected:
        selected_name = str(selected["policy"]["name"])
        selected_policy = next(policy for policy in _policies() if policy.name == selected_name)
        holdout_metrics = selected["metrics"]["holdout"]
        holdout_pass = bool(
            holdout_metrics["rotation_alpha_stress20_bps"] > 1.0
            and holdout_metrics["rotation_count"] >= 5
        )
        walk_forward = _expanding_walk_forward(source, selected_policy, frames, funding)
        selected_ledger = pd.concat(all_ledgers, ignore_index=True)
        selected_ledger = selected_ledger[
            (selected_ledger["policy"] == selected_name) & (selected_ledger["window"] == "full")
        ].copy()
        selected_decisions = pd.concat(all_decisions, ignore_index=True)
        selected_decisions = selected_decisions[
            (selected_decisions["policy"] == selected_name) & (selected_decisions["window"] == "full")
        ].copy()
        compound = {
            window: _compound_comparison(
                pd.concat(all_ledgers, ignore_index=True).loc[
                    lambda frame: (frame["policy"] == selected_name) & (frame["window"] == window)
                ].copy(),
                controls[window].copy(),
            )
            for window in ("validation", "holdout", "full")
        }
        selected["holdout_pass"] = holdout_pass
        selected["walk_forward"] = walk_forward
        selected["compound_comparison"] = compound
    economic_pass = bool(
        compound
        and compound["validation"]["stress20_final_equity_delta_usd"] > 0.0
        and compound["holdout"]["stress20_final_equity_delta_usd"] > 0.0
        and compound["holdout"]["rotated_stress20"]["max_equity_at_risk_dd_pct"]
        <= compound["holdout"]["control"]["max_equity_at_risk_dd_pct"] + 2.0
    )
    if selected:
        selected["economic_gate_pass"] = economic_pass
    final_pass = bool(selected and holdout_pass and walk_forward and walk_forward["pass"] and economic_pass)
    report = {
        "schema_version": VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "contract": {
            "calibration_window_pct": 50,
            "validation_window_pct": 20,
            "holdout_window_pct": 30,
            "calibration_end": calibration_end.isoformat(),
            "validation_end": validation_end.isoformat(),
            "decision": "expected incoming edge minus expected incumbent remaining edge exceeds fixed buffer",
            "same_symbol_lock_baseline": True,
            "outcome_used_in_decision": False,
            "costs": "early incumbent close retains one 20bps round trip; incoming trade includes its own cost and funding",
            "selection": "causal family is priority_or_opposite; validation stress20 alpha ranks among >=2 adjacent validation-pass policies; any/opposite-only remain ablations",
            "final_gate": "locked holdout stress20 positive with >=5 rotations; expanding WF >=4/5 stress20-positive folds and positive aggregate; stress20 compound equity beats control without >2pp holdout DD penalty",
            "research_caveat": "v2 family scope was tightened after v1 any-rotation failed compound stress; historical holdout is therefore supporting evidence, not a pristine new lockbox",
        },
        "source_rows": int(len(source)),
        "calibration_rows": int(len(calibration)),
        "validation_rows": int(len(validation)),
        "holdout_rows": int(len(holdout)),
        "remaining_expectancy_samples": model["remaining_samples"],
        "policy_count": len(results),
        "robust_validation_pass_count": len(passed),
        "selected": selected,
        "invalidated": True,
        "invalidation_reason": "portfolio lifecycle lock is sleeve+symbol, not symbol; different mechanisms may hold the same coin concurrently",
        "counterfactual_gate_result": "PASS" if final_pass else "FAIL",
        "decision": "INVALIDATED_WRONG_POSITION_LOCK_SCOPE",
        "results": results,
        "inputs": {
            "policy_report": str(POLICY_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "policy_report_sha256": _sha256(POLICY_REPORT),
            "profit_ledger": str(PROFIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "profit_ledger_sha256": _sha256(PROFIT_LEDGER),
        },
        "artifacts": {},
    }
    lines = ["# Five-strategy opportunity-aware rotation", "", f"Decision: **{report['decision']}**", ""]
    if selected:
        validation_metrics = selected["metrics"]["validation"]
        holdout_metrics = selected["metrics"]["holdout"]
        lines.extend(
            [
                f"Selected: **`{selected['policy']['name']}`**",
                "",
                f"- Validation alpha: **{validation_metrics['rotation_alpha_bps']:,.1f} bps** ({validation_metrics['rotation_count']} rotations)",
                f"- Holdout alpha: **{holdout_metrics['rotation_alpha_bps']:,.1f} bps** ({holdout_metrics['rotation_count']} rotations)",
                f"- Validation / holdout stress20: **{validation_metrics['rotation_alpha_stress20_bps']:,.1f} / {holdout_metrics['rotation_alpha_stress20_bps']:,.1f} bps**",
                f"- Full diagnostic alpha: **{selected['metrics']['full']['rotation_alpha_bps']:,.1f} bps**",
                f"- Neighborhood support: **{selected['neighborhood_support']}**",
                f"- Holdout gate: **{'PASS' if holdout_pass else 'FAIL'}**",
                f"- Expanding WF: **{walk_forward['positive_stress20_folds']}/{walk_forward['fold_count']}** stress20-positive folds; aggregate **{walk_forward['total_stress20_alpha_bps']:,.1f} bps**",
                f"- Compound holdout $100: control **${compound['holdout']['control']['final_equity_usd']:,.2f}** → rotation **${compound['holdout']['rotated']['final_equity_usd']:,.2f}**",
                f"- Compound holdout stress20: **${compound['holdout']['rotated_stress20']['final_equity_usd']:,.2f}**; economic gate **{'PASS' if economic_pass else 'FAIL'}**",
            ]
        )
    lines.extend(["", "No policy changes a runtime bundle or live configuration.", ""])
    return report, pd.DataFrame(summary_rows), selected_ledger, selected_decisions, "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--decisions", default=str(DEFAULT_DECISIONS))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report, summary, ledger, decisions, markdown = run()
    paths = {"json": Path(args.save).resolve(), "csv": Path(args.csv).resolve(), "ledger": Path(args.ledger).resolve(), "decisions": Path(args.decisions).resolve(), "markdown": Path(args.markdown).resolve()}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths["csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    ledger.to_csv(paths["ledger"], index=False, encoding="utf-8-sig", float_format="%.12g")
    decisions.to_csv(paths["decisions"], index=False, encoding="utf-8-sig", float_format="%.12g")
    paths["markdown"].write_text(markdown, encoding="utf-8")
    report["artifacts"] = {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items() if key != "json"}
    report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "selected": report["selected"] and report["selected"]["policy"]["name"], "robust_validation_pass_count": report["robust_validation_pass_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
