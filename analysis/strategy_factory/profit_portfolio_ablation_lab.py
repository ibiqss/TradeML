# -*- coding: utf-8 -*-
"""Measure profit-overlay alpha after portfolio overlap and opportunity cost.

Candidate-level exit alpha is insufficient: a longer holding period can block a
later trade in the same sleeve+symbol lifecycle. This lab compares every robust new profit
overlay combination against the frozen guarded control with one common time
split and several fixed risk-capacity reference profiles.  It is research-only.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.risk_leverage_portfolio_pareto_lab import (
    CANDIDATE_PRIORITY,
    INITIAL_EQUITY_USD,
    PROFIT_LEDGER,
    PROFIT_REPORT,
    _prepare_events,
    _replay,
)


VERSION = "profit_portfolio_ablation_lab_v2"
DEFAULT_JSON = ROOT / "analysis/reports/five_strategy_profit_portfolio_ablation_20260904.json"
DEFAULT_CSV = ROOT / "analysis/reports/five_strategy_profit_portfolio_ablation_20260904.csv"
DEFAULT_MD = ROOT / "analysis/reports/five_strategy_profit_portfolio_ablation_20260904.md"
REFERENCE_PROFILES = (
    {"name": "low_risk", "risk_pct": 0.01, "leverage": 3.0, "cap_pct": 0.10},
    {"name": "balanced", "risk_pct": 0.04, "leverage": 3.0, "cap_pct": 0.15},
    {"name": "aggressive_capacity", "risk_pct": 0.05, "leverage": 5.0, "cap_pct": 0.20},
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_for_choices(ledger: pd.DataFrame, choices: dict[str, str]) -> pd.DataFrame:
    parts = []
    for candidate_id, policy in choices.items():
        sample = ledger[(ledger["candidate_id"] == candidate_id) & (ledger["policy"] == policy)].copy()
        if sample.empty:
            raise ValueError(f"missing policy ledger: {candidate_id} {policy}")
        sample["hypothesis"] = sample["guard_hypothesis"].astype(str) + "+" + policy
        parts.append(sample)
    source = pd.concat(parts, ignore_index=True)
    source["entry_time"] = pd.to_datetime(source["entry_time"], utc=True)
    source["exit_time"] = pd.to_datetime(source["exit_time"], utc=True)
    source["initial_stop_distance_bps"] = pd.to_numeric(source["initial_stop_distance_bps"], errors="raise")
    source["net_return_bps"] = pd.to_numeric(source["net_return_bps"], errors="raise")
    source["priority"] = source["candidate_id"].map(CANDIDATE_PRIORITY).fillna(999).astype(int)
    source = source.sort_values(["entry_time", "symbol", "side", "priority"], kind="stable")
    return source.drop_duplicates(
        ["candidate_id", "entry_time", "symbol", "side"], keep="first"
    ).reset_index(drop=True)


def _one_replay(
    source: pd.DataFrame,
    profile: dict[str, Any],
    *,
    prepared_events: list[tuple[pd.Timestamp, list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    result, _ = _replay(
        source,
        risk_pct=float(profile["risk_pct"]),
        leverage=float(profile["leverage"]),
        wallet_utilization=0.70,
        cost_buffer_pct=0.004,
        global_open_risk_cap_pct=float(profile["cap_pct"]),
        symbol_lock=True,
        position_lock_scope="sleeve_symbol",
        prepared_events=prepared_events if prepared_events is not None else _prepare_events(source),
    )
    return result


def run() -> tuple[dict[str, Any], pd.DataFrame, str]:
    profit_report = json.loads(PROFIT_REPORT.read_text(encoding="utf-8"))
    ledger = pd.read_csv(PROFIT_LEDGER)
    all_candidates = list(profit_report["candidates"])
    robust = {
        candidate_id: item["selected"]["policy"]["name"]
        for candidate_id, item in profit_report["candidates"].items()
        if item.get("selected") is not None
    }
    # Upstream/inherited engines are already embedded in each control ledger.
    combinations = []
    robust_ids = sorted(robust)
    for enabled_count in range(len(robust_ids) + 1):
        for enabled in itertools.combinations(robust_ids, enabled_count):
            enabled_set = set(enabled)
            choices = {candidate_id: robust[candidate_id] if candidate_id in enabled_set else "control" for candidate_id in all_candidates}
            name = "control" if not enabled else "+".join(enabled)
            combinations.append((name, choices, _source_for_choices(ledger, choices)))

    common_start = min(source["entry_time"].min() for _, _, source in combinations)
    common_end = max(source["entry_time"].max() for _, _, source in combinations)
    cutoff = common_start + (common_end - common_start) * 0.70
    rows: list[dict[str, Any]] = []
    for name, choices, source in combinations:
        windows = {
            "full": source,
            "train": source[source["entry_time"] < cutoff].copy(),
            "holdout": source[source["entry_time"] >= cutoff].copy(),
        }
        for profile in REFERENCE_PROFILES:
            summaries = {window: _one_replay(sample, profile) for window, sample in windows.items()}
            rows.append(
                {
                    "combination": name,
                    "enabled_overlays": ",".join(candidate_id for candidate_id in robust_ids if choices[candidate_id] != "control"),
                    "profile": profile["name"],
                    "risk_pct": 100.0 * profile["risk_pct"],
                    "leverage": profile["leverage"],
                    "cap_pct": 100.0 * profile["cap_pct"],
                    **{
                        f"{window}_{field}": summary[field]
                        for window, summary in summaries.items()
                        for field in (
                            "final_equity_usd",
                            "return_pct",
                            "max_equity_at_risk_dd_pct",
                            "accepted_trades",
                            "skipped_trades",
                            "candidate_coverage_count",
                            "liquidation_buffer_skips",
                        )
                    },
                }
            )
    matrix = pd.DataFrame(rows)
    control = matrix[matrix["combination"] == "control"].set_index("profile")
    for index, row in matrix.iterrows():
        baseline = control.loc[row["profile"]]
        matrix.loc[index, "train_equity_delta_vs_control_usd"] = row["train_final_equity_usd"] - baseline["train_final_equity_usd"]
        matrix.loc[index, "holdout_equity_delta_vs_control_usd"] = row["holdout_final_equity_usd"] - baseline["holdout_final_equity_usd"]
        matrix.loc[index, "full_equity_delta_vs_control_usd"] = row["full_final_equity_usd"] - baseline["full_final_equity_usd"]

    aggregate = (
        matrix.groupby("combination", sort=False)
        .agg(
            positive_train_profiles=("train_equity_delta_vs_control_usd", lambda values: int((values > 0.0).sum())),
            positive_holdout_profiles=("holdout_equity_delta_vs_control_usd", lambda values: int((values > 0.0).sum())),
            mean_train_delta_usd=("train_equity_delta_vs_control_usd", "mean"),
            mean_holdout_delta_usd=("holdout_equity_delta_vs_control_usd", "mean"),
            mean_full_delta_usd=("full_equity_delta_vs_control_usd", "mean"),
        )
        .reset_index()
    )
    eligible = aggregate[
        (aggregate["positive_train_profiles"] == len(REFERENCE_PROFILES))
        & (aggregate["positive_holdout_profiles"] == len(REFERENCE_PROFILES))
    ]
    selected = None
    if not eligible.empty:
        selected = str(eligible.sort_values(["mean_train_delta_usd", "mean_holdout_delta_usd"], ascending=False).iloc[0]["combination"])
        if selected == "control":
            selected = None
    selected_choices = next((choices for name, choices, _ in combinations if name == selected), {candidate_id: "control" for candidate_id in all_candidates})
    report = {
        "schema_version": VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "contract": {
            "common_cutoff": cutoff.isoformat(),
            "selection": "overlay combination must beat control in train and holdout under every fixed reference profile; rank by mean train equity delta",
            "risk_guards": "frozen; inherited profit engines are embedded in control",
            "portfolio_constraints": "independent sleeve+symbol lifecycle lock; different strategies may hold the same symbol concurrently; global exposure cap remains shared",
        },
        "robust_candidate_overlays": robust,
        "selected_combination": selected,
        "portfolio_selected_policies": selected_choices,
        "decision": "PORTFOLIO_PROFIT_OVERLAY_SELECTED" if selected else "KEEP_GUARDED_CONTROL",
        "aggregate": aggregate.to_dict("records"),
        "inputs": {
            "profit_report": str(PROFIT_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "profit_report_sha256": _sha256(PROFIT_REPORT),
            "profit_ledger": str(PROFIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "profit_ledger_sha256": _sha256(PROFIT_LEDGER),
        },
        "artifacts": {},
    }
    lines = [
        "# Profit-overlay portfolio ablation",
        "",
        f"Decision: **{report['decision']}**",
        "",
        "Risk guards are frozen. Candidate-level alpha is charged for blocked later trades.",
        "",
        "| Combination | Train-positive profiles | Holdout-positive profiles | Mean train delta | Mean holdout delta | Mean full delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate.to_dict("records"):
        lines.append(
            f"| `{row['combination']}` | {row['positive_train_profiles']}/{len(REFERENCE_PROFILES)} | "
            f"{row['positive_holdout_profiles']}/{len(REFERENCE_PROFILES)} | {row['mean_train_delta_usd']:,.2f} | "
            f"{row['mean_holdout_delta_usd']:,.2f} | {row['mean_full_delta_usd']:,.2f} |"
        )
    lines.extend(["", "No portfolio policy is executable or shadow-promoted by this report.", ""])
    return report, matrix, "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report, matrix, markdown = run()
    paths = {"json": Path(args.save).resolve(), "csv": Path(args.csv).resolve(), "markdown": Path(args.markdown).resolve()}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(paths["csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    paths["markdown"].write_text(markdown, encoding="utf-8")
    report["artifacts"] = {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items() if key != "json"}
    report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "selected_combination": report["selected_combination"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
