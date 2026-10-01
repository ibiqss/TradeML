# -*- coding: utf-8 -*-
"""Train-first portfolio search across robust candidate profit policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.profit_portfolio_ablation_lab import (  # noqa: E402
    PROFIT_LEDGER,
    PROFIT_REPORT,
    REFERENCE_PROFILES,
    _one_replay,
    _source_for_choices,
)
from analysis.strategy_factory.risk_leverage_portfolio_pareto_lab import _prepare_events  # noqa: E402


VERSION = "profit_portfolio_policy_search_lab_v2"
DEFAULT_JSON = ROOT / "analysis/reports/five_strategy_profit_portfolio_policy_search_20260904.json"
DEFAULT_CSV = ROOT / "analysis/reports/five_strategy_profit_portfolio_policy_search_20260904.csv"
DEFAULT_MD = ROOT / "analysis/reports/five_strategy_profit_portfolio_policy_search_20260904.md"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluate_choices(
    ledger: pd.DataFrame,
    choices: dict[str, str],
    cutoff: pd.Timestamp,
    label: str,
) -> list[dict[str, Any]]:
    source = _source_for_choices(ledger, choices)
    windows = {
        "full": source,
        "train": source[source["entry_time"] < cutoff].copy(),
        "holdout": source[source["entry_time"] >= cutoff].copy(),
    }
    prepared = {window: _prepare_events(sample) for window, sample in windows.items()}
    rows = []
    for profile in REFERENCE_PROFILES:
        summaries = {
            window: _one_replay(sample, profile, prepared_events=prepared[window])
            for window, sample in windows.items()
        }
        rows.append(
            {
                "combination": label,
                "choices": json.dumps(choices, sort_keys=True, separators=(",", ":")),
                "profile": profile["name"],
                **{
                    f"{window}_{field}": summary[field]
                    for window, summary in summaries.items()
                    for field in (
                        "final_equity_usd",
                        "max_equity_at_risk_dd_pct",
                        "accepted_trades",
                        "skipped_trades",
                    )
                },
            }
        )
    return rows


def _aggregate(matrix: pd.DataFrame) -> pd.DataFrame:
    return (
        matrix.groupby(["combination", "choices"], sort=False)
        .agg(
            positive_train_profiles=("train_delta_usd", lambda values: int((values > 1e-9).sum())),
            positive_holdout_profiles=("holdout_delta_usd", lambda values: int((values > 1e-9).sum())),
            nonnegative_holdout_profiles=("holdout_delta_usd", lambda values: int((values >= -1e-9).sum())),
            mean_train_delta_usd=("train_delta_usd", "mean"),
            mean_holdout_delta_usd=("holdout_delta_usd", "mean"),
            mean_full_delta_usd=("full_delta_usd", "mean"),
            min_train_delta_usd=("train_delta_usd", "min"),
            min_holdout_delta_usd=("holdout_delta_usd", "min"),
        )
        .reset_index()
    )


def run() -> tuple[dict[str, Any], pd.DataFrame, str]:
    report = json.loads(PROFIT_REPORT.read_text(encoding="utf-8"))
    ledger = pd.read_csv(PROFIT_LEDGER)
    candidate_ids = list(report["candidates"])
    control_choices = {candidate_id: "control" for candidate_id in candidate_ids}
    control_source = _source_for_choices(ledger, control_choices)
    start, end = control_source["entry_time"].min(), control_source["entry_time"].max()
    cutoff = start + (end - start) * 0.70

    robust: dict[str, list[str]] = {}
    for candidate_id, item in report["candidates"].items():
        robust[candidate_id] = [row["policy"]["name"] for row in item["results"] if row.get("robust_profit_alpha_pass")]

    rows = _evaluate_choices(ledger, control_choices, cutoff, "control")
    for candidate_id, policies in robust.items():
        for policy in policies:
            choices = dict(control_choices)
            choices[candidate_id] = policy
            rows.extend(_evaluate_choices(ledger, choices, cutoff, f"{candidate_id}::{policy}"))
    matrix = pd.DataFrame(rows)
    control = matrix[matrix["combination"] == "control"].set_index("profile")
    for index, row in matrix.iterrows():
        baseline = control.loc[row["profile"]]
        for window in ("full", "train", "holdout"):
            matrix.loc[index, f"{window}_delta_usd"] = row[f"{window}_final_equity_usd"] - baseline[f"{window}_final_equity_usd"]
    aggregate = _aggregate(matrix)
    eligible = aggregate[
        (aggregate["positive_train_profiles"] == len(REFERENCE_PROFILES))
        & (aggregate["nonnegative_holdout_profiles"] == len(REFERENCE_PROFILES))
        & (aggregate["combination"] != "control")
    ].copy()

    # One train-selected replacement per candidate, then verify their joint
    # interaction.  This prevents a large full-sample combinatorial mine.
    selected_choices = dict(control_choices)
    selected_individuals = []
    if not eligible.empty:
        eligible["candidate_id"] = eligible["combination"].str.split("::").str[0]
        for candidate_id, group in eligible.groupby("candidate_id", sort=True):
            row = group.sort_values(["mean_train_delta_usd", "mean_holdout_delta_usd"], ascending=False).iloc[0]
            policy = str(row["combination"]).split("::", 1)[1]
            selected_choices[str(candidate_id)] = policy
            selected_individuals.append(str(row["combination"]))

    joint_rows = _evaluate_choices(ledger, selected_choices, cutoff, "joint_train_selected")
    joint = pd.DataFrame(joint_rows)
    for index, row in joint.iterrows():
        baseline = control.loc[row["profile"]]
        for window in ("full", "train", "holdout"):
            joint.loc[index, f"{window}_delta_usd"] = row[f"{window}_final_equity_usd"] - baseline[f"{window}_final_equity_usd"]
    matrix = pd.concat([matrix, joint], ignore_index=True)
    joint_pass = bool(
        (joint["train_delta_usd"] > 1e-9).all()
        and (joint["holdout_delta_usd"] >= -1e-9).all()
        and any(policy != "control" for policy in selected_choices.values())
    )
    portfolio_choices = selected_choices if joint_pass else control_choices
    report_out = {
        "schema_version": VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "contract": {
            "common_cutoff": cutoff.isoformat(),
            "search": "one candidate overlay at a time; train ranks; all reference profiles train-positive and holdout-nonnegative",
            "joint_validation": "train-selected per-candidate policies must jointly pass the same profile gates",
            "risk_guards": "frozen",
            "position_lock_scope": "sleeve_symbol",
            "cross_sleeve_same_symbol_concurrency": True,
        },
        "robust_policy_count": int(sum(map(len, robust.values()))),
        "individually_selected": selected_individuals,
        "joint_pass": joint_pass,
        "portfolio_selected_policies": portfolio_choices,
        "decision": "PORTFOLIO_PROFIT_POLICY_PASS" if joint_pass else "KEEP_GUARDED_CONTROL",
        "individual_aggregate": aggregate.to_dict("records"),
        "joint_results": joint.to_dict("records"),
        "inputs": {
            "profit_report": str(PROFIT_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "profit_report_sha256": _sha256(PROFIT_REPORT),
            "profit_ledger": str(PROFIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "profit_ledger_sha256": _sha256(PROFIT_LEDGER),
        },
        "artifacts": {},
    }
    lines = [
        "# Profit policy portfolio search",
        "",
        f"Decision: **{report_out['decision']}**",
        "",
        f"Robust candidate policies screened: **{report_out['robust_policy_count']}**",
        "",
        f"Individually selected: `{', '.join(selected_individuals) if selected_individuals else 'none'}`",
        "",
        f"Portfolio policies: `{json.dumps(portfolio_choices, sort_keys=True)}`",
        "",
        "Risk guards remain frozen; this report performs no promotion.",
        "",
    ]
    return report_out, matrix, "\n".join(lines)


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
    print(json.dumps({"decision": report["decision"], "selected": report["portfolio_selected_policies"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
