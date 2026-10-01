"""Assemble the end-to-end free catalyst research decision report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analysis.equity_research.evidence import artifact_metadata, write_json


SCHEMA_VERSION = "equity_catalyst_final_decision_v1"


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"report is not a JSON object: {path}")
    return payload


def build_final_report(
    *,
    sec_report_path: Path,
    daily_report_path: Path,
    eligibility_report_path: Path,
    intraday_report_path: Path,
    reaction_report_path: Path,
    cohort_report_path: Path | None,
    diagnostics_report_path: Path | None,
    output_path: Path,
) -> dict[str, Any]:
    sec = _read(sec_report_path)
    daily = _read(daily_report_path)
    eligibility = _read(eligibility_report_path)
    intraday = _read(intraday_report_path)
    reaction = _read(reaction_report_path)
    cohort = _read(cohort_report_path) if cohort_report_path else {}
    diagnostics = _read(diagnostics_report_path) if diagnostics_report_path else {}
    stage_checks = {
        "sec_enrichment_complete": sec.get("status") == "COMPLETE" and sec.get("ciks_remaining") == 0,
        "daily_history_complete": daily.get("status") == "COMPLETE" and not daily.get("missing_sessions"),
        "market_eligibility_complete": eligibility.get("status") == "COMPLETE",
        "intraday_backfill_complete": intraday.get("status") == "COMPLETE" and intraday.get("tickers_remaining") == 0,
        "reaction_study_has_events": int(reaction.get("events", 0)) > 0,
        "robust_diagnostics_complete": diagnostics.get("status") == "COMPLETE",
    }
    if not all(stage_checks.values()):
        final_status = "INCOMPLETE"
        final_decision = "NO_DECISION_INCOMPLETE_PIPELINE"
    else:
        final_status = "COMPLETE"
        final_decision = str(diagnostics.get("decision", reaction.get("decision")))
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "monthly_data_budget_usd": 0,
                "decision_timeframe": "15m",
                "entry_reference": "09:45_after_closed_first_15m_bar",
                "result_scope": "gross_price_path_opportunity_not_executable_pnl",
            },
            source_paths=[path for path in [
                sec_report_path, daily_report_path, eligibility_report_path,
                intraday_report_path, reaction_report_path, cohort_report_path,
                diagnostics_report_path,
            ] if path is not None],
        ),
        "status": final_status,
        "decision": final_decision,
        "stage_checks": stage_checks,
        "funnel": {
            "sec_candidate_rows": sec.get("candidate_rows"),
            "sec_enriched_unique_accessions": sec.get("enriched_unique_accessions"),
            "sec_target_timing_rows_pending_market": sec.get("pending_market_history_rows"),
            "market_eligible_rows": eligibility.get("eligible_rows"),
            "market_eligible_accessions": eligibility.get("eligible_unique_accessions"),
            "market_eligible_tickers": eligibility.get("eligible_unique_tickers"),
            "intraday_complete_events": intraday.get("coverage_complete_events"),
            "reaction_study_events": reaction.get("events"),
            "reaction_study_tickers": reaction.get("unique_tickers"),
            "pilot_selected_events": cohort.get("selected_events"),
            "pilot_selected_tickers": cohort.get("selected_tickers"),
            "pilot_quarters": cohort.get("calendar_quarters_covered"),
        },
        "opportunity_groups": diagnostics.get("opportunity_groups", []),
        "event_specific_opportunity_groups": diagnostics.get("event_specific_opportunity_groups", []),
        "continuation_groups": diagnostics.get("continuation_groups", []),
        "exploratory_long_setup": diagnostics.get("exploratory_long_setup"),
        "robust_diagnostics": diagnostics.get("diagnostics", []),
        "reaction_summary": reaction.get("summary", []),
        "limitations": [
            "Free two-year moving history left-censors early events.",
            "Provider-native 15m bars measure opportunity paths but not bid/ask spread or executable fills.",
            "No borrow, options, social data, LLM price prediction, paper trading or live promotion is included.",
            "Any promising subgroup requires a separate 1m and quote-aware execution validation.",
            "The displayed long setup was selected after inspecting this pilot and is not confirmatory holdout evidence.",
        ],
        "promotion_allowed": False,
    }
    write_json(output_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sec-report", type=Path, required=True)
    parser.add_argument("--daily-report", type=Path, required=True)
    parser.add_argument("--eligibility-report", type=Path, required=True)
    parser.add_argument("--intraday-report", type=Path, required=True)
    parser.add_argument("--reaction-report", type=Path, required=True)
    parser.add_argument("--cohort-report", type=Path)
    parser.add_argument("--diagnostics-report", type=Path)
    parser.add_argument(
        "--output", type=Path,
        default=Path("analysis/equity_research/reports/catalyst_reaction/final_decision.json"),
    )
    args = parser.parse_args()
    report = build_final_report(
        sec_report_path=args.sec_report,
        daily_report_path=args.daily_report,
        eligibility_report_path=args.eligibility_report,
        intraday_report_path=args.intraday_report,
        reaction_report_path=args.reaction_report,
        cohort_report_path=args.cohort_report,
        diagnostics_report_path=args.diagnostics_report,
        output_path=args.output,
    )
    print(json.dumps({
        "status": report["status"], "decision": report["decision"],
        "output": str(args.output),
    }, indent=2))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
