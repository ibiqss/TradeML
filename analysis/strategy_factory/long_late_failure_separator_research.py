# -*- coding: utf-8 -*-
"""Chronological research for late, persistent LONG failure exits.

This follows the risk-state deep dive: signal-time context barely separates
winners from losers, while causal path separation becomes strong after bars
30-36.  Rules are ranked on development/validation only and evaluated on an
untouched final test slice.  A trigger exits at the next bar open.

Research-only: no candidate, shadow bundle, live config, or order is written.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_path_risk_state_research import GUARD_BPS, _canonical_rows, _prepare  # noqa: E402
from analysis.strategy_factory.long_risk_state_deep_dive import _gross_pools, _path_snapshots  # noqa: E402


@dataclass(frozen=True)
class LateRule:
    checkpoint: int
    return_max: float
    stale_min: int
    range_max: float
    momentum6_max: float
    peer_max: float | None
    flow_max: float | None
    rvol_min: float | None

    @property
    def name(self) -> str:
        def part(value: float | None) -> str:
            return "any" if value is None else str(value).replace("-", "m").replace(".", "p")
        return (
            f"age{self.checkpoint}_ret{part(self.return_max)}_stale{self.stale_min}"
            f"_rp{part(self.range_max)}_mom6{part(self.momentum6_max)}"
            f"_peer{part(self.peer_max)}_flow{part(self.flow_max)}_rvol{part(self.rvol_min)}"
        )


def _rules() -> list[LateRule]:
    rules: list[LateRule] = []
    values = {
        30: {
            "return": (-100.0, -200.0, -300.0),
            "stale": (12, 16, 20, 24),
            "range": (0.30, 0.40, 0.50, 0.60),
        },
        36: {
            "return": (-100.0, -200.0, -300.0, -400.0),
            "stale": (18, 24, 30),
            "range": (0.20, 0.30, 0.40, 0.50, 0.60),
        },
    }
    for checkpoint in (30, 36):
        grid = values[checkpoint]
        for return_max, stale_min, range_max, momentum, peer, flow, rvol in product(
            grid["return"],
            grid["stale"],
            grid["range"],
            (-150.0, -100.0, -50.0, 0.0),
            (None, -0.02, -0.01, 0.0),
            (None, -0.10, -0.05, 0.0),
            (None, 0.75, 1.00, 1.25),
        ):
            rules.append(LateRule(checkpoint, return_max, stale_min, range_max, momentum, peer, flow, rvol))
    return rules


def _mask(frame: pd.DataFrame, rule: LateRule) -> np.ndarray:
    mask = (
        (frame["cp_high_then_low"].to_numpy(dtype=float) == 1.0)
        & (frame["cp_return_bps"].to_numpy(dtype=float) <= rule.return_max)
        & (frame["cp_bars_since_high"].to_numpy(dtype=float) >= rule.stale_min)
        & (frame["cp_range_position48"].to_numpy(dtype=float) <= rule.range_max)
        & (frame["cp_momentum6_bps"].to_numpy(dtype=float) <= rule.momentum6_max)
    )
    if rule.peer_max is not None:
        mask &= frame["cp_peer_basket_return_24"].to_numpy(dtype=float) <= rule.peer_max
    if rule.flow_max is not None:
        mask &= frame["cp_flow_delta"].to_numpy(dtype=float) <= rule.flow_max
    if rule.rvol_min is not None:
        mask &= frame["cp_rvol20"].to_numpy(dtype=float) >= rule.rvol_min
    return mask


def _metrics(frame: pd.DataFrame, active: np.ndarray, selector: np.ndarray) -> dict[str, Any]:
    chosen = active & selector
    delta_all = frame["exit_delta_bps"].to_numpy(dtype=float)
    baseline_all = frame["baseline_net_bps"].to_numpy(dtype=float)
    delta = delta_all[chosen]
    winners = baseline_all[chosen] > 0
    losers = ~winners
    saved = float(delta[losers & (delta > 0)].sum())
    winner_cost = float(delta[winners & (delta < 0)].sum())
    worsened_loser = float(delta[losers & (delta < 0)].sum())
    return {
        "trade_count": int(selector.sum()),
        "trigger_count": int(chosen.sum()),
        "loser_trigger_count": int(losers.sum()),
        "winner_trigger_count": int(winners.sum()),
        "loser_precision": float(losers.mean()) if len(delta) else None,
        "net_delta_bps": float(delta.sum()),
        "delta_per_scope_trade_bps": float(delta.sum() / max(1, selector.sum())),
        "loss_saved_bps": saved,
        "worsened_loser_cost_bps": worsened_loser,
        "winner_cost_bps": winner_cost,
        "loss_saved_to_winner_cost": float(saved / -winner_cost) if winner_cost < 0 else None,
    }


def _selectors(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    ordered = frame.sort_values(["signal_time", "symbol"]).index.to_numpy()
    first = int(len(ordered) * 0.60)
    second = int(len(ordered) * 0.80)
    result: dict[str, np.ndarray] = {}
    for name, indices in {
        "development": ordered[:first],
        "validation": ordered[first:second],
        "test": ordered[second:],
    }.items():
        selector = np.zeros(len(frame), dtype=bool)
        selector[indices] = True
        result[name] = selector
    return result


def _folds(frame: pd.DataFrame, active: np.ndarray) -> dict[str, Any]:
    ordered = frame.sort_values(["signal_time", "symbol"]).index.to_numpy()
    chunks = [chunk for chunk in np.array_split(ordered, 6) if len(chunk)]
    deltas = [float(frame.loc[chunk[active[chunk]], "exit_delta_bps"].sum()) for chunk in chunks]
    return {
        "window_delta_bps": deltas,
        "positive_windows": int(sum(value > 0 for value in deltas)),
        "status": "PASS" if sum(value > 0 for value in deltas) >= 5 else "FAIL",
    }


def _candidate_rows(base_rows: list[dict[str, Any]], frame: pd.DataFrame, active: np.ndarray) -> list[dict[str, Any]]:
    lookup = {
        (str(row.symbol), pd.Timestamp(row.signal_time)): row
        for row in frame.loc[active].itertuples(index=False)
    }
    rows: list[dict[str, Any]] = []
    for row in base_rows:
        output = dict(row)
        hit = lookup.get((str(row["symbol"]), pd.Timestamp(row["signal_time"])))
        if hit is not None:
            output["net_return_bps"] = float(hit.exit_next_open_net_bps)
            output["gross_return_bps"] = float(hit.exit_next_open_net_bps + 20.0)
            output["exit_reason"] = "LATE_FAILURE_NEXT_OPEN"
        rows.append(output)
    return sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"])))


def run(scope_days: int = 730) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    base_rows = _canonical_rows(frames, eligible, guard_bps=GUARD_BPS)
    snapshots = _path_snapshots(frames, base_rows)
    search_rows: list[dict[str, Any]] = []
    masks: dict[str, np.ndarray] = {}
    checkpoint_frames = {
        checkpoint: snapshots[snapshots["checkpoint"] == checkpoint].copy().sort_values(["signal_time", "symbol"]).reset_index(drop=True)
        for checkpoint in (30, 36)
    }
    selectors = {checkpoint: _selectors(frame) for checkpoint, frame in checkpoint_frames.items()}
    for rule in _rules():
        frame = checkpoint_frames[rule.checkpoint]
        active = _mask(frame, rule)
        development = _metrics(frame, active, selectors[rule.checkpoint]["development"])
        validation = _metrics(frame, active, selectors[rule.checkpoint]["validation"])
        eligible_for_rank = (
            development["trigger_count"] >= 5
            and validation["trigger_count"] >= 2
            and development["net_delta_bps"] > 0
            and validation["net_delta_bps"] > 0
            and (development["loser_precision"] or 0.0) >= 0.75
            and (validation["loser_precision"] or 0.0) >= 0.75
        )
        score = min(development["delta_per_scope_trade_bps"], validation["delta_per_scope_trade_bps"])
        search_rows.append({
            "rule": asdict(rule),
            "rule_name": rule.name,
            "eligible_for_rank": bool(eligible_for_rank),
            "robust_rank_score": float(score) if eligible_for_rank else None,
            "development": development,
            "validation": validation,
        })
        if eligible_for_rank:
            masks[rule.name] = active
    ranked = sorted(
        [row for row in search_rows if row["eligible_for_rank"]],
        key=lambda row: (float(row["robust_rank_score"]), float(row["validation"]["net_delta_bps"])),
        reverse=True,
    )
    if not ranked:
        raise RuntimeError("No late-failure rule passed development/validation gates")
    # The final slice remains excluded from ranking.  It is attached to every
    # development/validation survivor afterwards so neighborhood stability can
    # be audited without silently cherry-picking a test winner.
    for item in ranked:
        item_rule = LateRule(**item["rule"])
        item_frame = checkpoint_frames[item_rule.checkpoint]
        item_active = _mask(item_frame, item_rule)
        item["test_untouched_for_parameter_ranking"] = _metrics(
            item_frame, item_active, selectors[item_rule.checkpoint]["test"]
        )
        item["full_descriptive"] = _metrics(item_frame, item_active, np.ones(len(item_frame), dtype=bool))
    selected = ranked[0]
    rule = LateRule(**selected["rule"])
    frame = checkpoint_frames[rule.checkpoint]
    active = masks[rule.name]
    selected["delta_walk_forward"] = _folds(frame, active)
    selected["by_symbol"] = {
        symbol: _metrics(frame, active, (frame["symbol"].to_numpy() == symbol))
        for symbol in sorted(frame["symbol"].unique())
    }
    candidate_rows = _candidate_rows(base_rows, frame, active)
    selected["candidate_summary"] = _gross_pools(candidate_rows)
    status = "PASS" if (
        selected["test_untouched_for_parameter_ranking"]["net_delta_bps"] > 0
        and selected["delta_walk_forward"]["status"] == "PASS"
    ) else "FAIL"
    report = {
        "schema_version": "long_late_failure_separator_v1",
        "report": "LONG_LATE_FAILURE_SEPARATOR_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "days": int(scope_days),
            "regime": regime,
            "source": str(source.relative_to(ROOT)).replace("\\", "/"),
            "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        },
        "method": {
            "checkpoints": [30, 36],
            "action": "closed checkpoint decision; market exit at next bar open",
            "chronological_split": "60% development / 20% validation / 20% untouched test",
            "test_not_used_for_ranking": True,
            "initial_guard_bps": GUARD_BPS,
        },
        "baseline_guard730": _gross_pools(base_rows),
        "rules_tested": len(search_rows),
        "eligible_after_development_validation_gates": len(ranked),
        "eligible_test_positive_count": int(sum(row["test_untouched_for_parameter_ranking"]["net_delta_bps"] > 0 for row in ranked)),
        "eligible_test_nonnegative_count": int(sum(row["test_untouched_for_parameter_ranking"]["net_delta_bps"] >= 0 for row in ranked)),
        "selected": selected,
        "selected_status": status,
        "top_development_validation": ranked[:20],
    }
    report["report_hash"] = canonical_hash({"scope": report["scope"], "selected": selected})
    search_table = pd.DataFrame([
        {
            "rule_name": row["rule_name"],
            "eligible_for_rank": row["eligible_for_rank"],
            "robust_rank_score": row["robust_rank_score"],
            "development_delta_bps": row["development"]["net_delta_bps"],
            "validation_delta_bps": row["validation"]["net_delta_bps"],
            "development_triggers": row["development"]["trigger_count"],
            "validation_triggers": row["validation"]["trigger_count"],
        }
        for row in search_rows
    ]).sort_values(["eligible_for_rank", "robust_rank_score"], ascending=[False, False], na_position="last")
    trigger_table = frame.loc[active].copy()
    return report, search_table, trigger_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_late_failure_separator_730d_20260828.json")
    parser.add_argument("--prefix", default="analysis/reports/trade_exports/long_late_failure_separator_730d_20260828")
    args = parser.parse_args()
    report, search, triggers = run(max(60, int(args.scope_days)))
    output = Path(args.save)
    prefix = Path(args.prefix)
    if not output.is_absolute():
        output = ROOT / output
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    search.to_csv(f"{prefix}__grid.csv", index=False)
    triggers.to_csv(f"{prefix}__triggers.csv", index=False)
    print(json.dumps({
        "save": str(output),
        "selected": report["selected"]["rule_name"],
        "status": report["selected_status"],
        "test_delta_bps": report["selected"]["test_untouched_for_parameter_ranking"]["net_delta_bps"],
        "full_delta_bps": report["selected"]["full_descriptive"]["net_delta_bps"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
