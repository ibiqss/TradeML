"""Register the bounded v1 execution-overlay timing experiments.

This command only creates immutable governance registrations.  It does not run
a strategy, select a timing variant, create a bundle, or touch the shadow
registry.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from analysis.strategy_factory import research_governance as governance


ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "analysis/strategy_factory/templates/execution_overlay.execution_profile.json"
PLAN_VERSION = "20260910_v3"
OVERLAY_CODE = (
    ROOT / "analysis/pipeline_contracts.py",
    ROOT / "analysis/strategy_factory/three_reference_runtime_prepare.py",
    ROOT / "analysis/strategy_factory/three_reference_strategy_backtrader.py",
    ROOT / "live_trading/strategies/three_reference.py",
    ROOT / "analysis/strategy_factory/execution_overlay_contract.py",
    ROOT / "analysis/strategy_factory/execution_overlay_runner.py",
    ROOT / "live_trading/core/reference_quotes.py",
)
PARENTS = {
    "LONG_FROZEN_CORE_69K": ROOT / "analysis/reports/three_reference_runtime_prepare_20260908_v1/long_frozen_core_69k/plan.json",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": ROOT / "analysis/reports/three_reference_runtime_prepare_20260908_v1/short_causal_ranker_sideways_h96/plan.json",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": ROOT / "analysis/reports/three_reference_runtime_prepare_20260908_v1/short_causal_ranker_transition_h96/plan.json",
}


def _ref(path: Path, role: str) -> dict[str, str]:
    return {"role": role, "path": path.resolve().relative_to(ROOT).as_posix(), "sha256": governance.file_hash(path)}


def build_plan(candidate_id: str, parent_path: Path) -> dict[str, Any]:
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    plan = deepcopy(parent)
    slug = candidate_id.lower()
    plan["experiment_id"] = f"execution_overlay_contract_{slug}_{PLAN_VERSION}"
    plan["question"] = "Does a bounded closed-5m timing path preserve the frozen hourly parent under causal next-open and quote contracts?"
    plan["hypothesis"] = "The frozen hourly parent remains reproducible when entry timing is represented as a separate 12-bar 5m execution overlay; this run is a contract/timing study, not an alpha selection."
    plan["falsification"] = "Any future-data use, planned/actual timestamp drift, missing-bar interpolation, duplicate lifecycle, invalid horizon re-anchoring, or quote absence presented as executable fill falsifies the overlay contract."
    plan["change_scope"] = ["validation", "entry"]
    plan["candidate_version"] = str(parent["candidate_version"])
    # Rebuild the input list from current files rather than copying the
    # historical preparation plan's giant dirty-worktree code inventory.
    # Stale hashes in that inventory must not be smuggled into a new
    # authoritative registration.
    plan["inputs"] = []
    for symbol in ("BTC", "ETH", "SOL"):
        plan["inputs"].append(_ref(ROOT / f"data/historical/{symbol}USDT_1h.parquet", "data"))
        plan["inputs"].append(_ref(ROOT / f"data/historical/{symbol}USDT_5m.parquet", "data"))
        for context_path in (
            ROOT / f"data/microstructure/{symbol}USDT_aggtrades_1h.parquet",
            ROOT / f"data/futures_context/{symbol}USDT_metrics_5m.parquet",
            ROOT / f"data/futures_context/{symbol}USDT_open_interest_1h.parquet",
            ROOT / f"data/futures_context/{symbol}USDT_funding.parquet",
        ):
            if context_path.is_file():
                plan["inputs"].append(_ref(context_path, "context"))
    parent_dir = parent_path.parent
    parent_ledger = parent_dir / "trades.parquet"
    plan["inputs"].append(_ref(parent_ledger, "data"))
    plan["inputs"].append(_ref(PROFILE, "execution"))
    for code_path in OVERLAY_CODE:
        plan["inputs"].append(_ref(code_path, "code"))
    plan["inputs"].append(_ref(ROOT / "analysis/reports/three_reference_runtime_prepare_20260908_v1/recipes.json", "context"))
    plan["inputs"].append(_ref(ROOT / "analysis/reports/strategy_surface_20260903.json", "catalog"))
    plan["execution"] = {
        "profile_id": "five_minute_execution_overlay_v1",
        "profile_hash": governance.file_hash(PROFILE),
        "max_label_horizon_bars": 1152,
        "entry_latency_bars": int(parent["execution"].get("entry_latency_bars", 0)),
        "fee_model": "fixed_20bps_roundtrip_attribution_only",
        "slippage_model": "quote_mode_or_non_comparable_without_quote_archive",
        "funding_model": "not_applied_without_settlement_archive",
        "return_basis": "unlevered_fixed_notional_bps",
    }
    plan["split"]["purge_bars"] = max(int(plan["split"].get("purge_bars", 0)), 1152 + int(plan["execution"]["entry_latency_bars"]))
    plan["selection"] = {
        "objective": "contract_only_no_timing_variant_selection; parent_schedule_control_is_report_reference",
        "threshold_source": "train_only",
        "max_trials": 6,
        "parameter_hash": governance.digest({"overlay_id": "five_minute_execution_overlay_v1", "timing_offsets": [0, 1, 3, 6, 12]}),
    }
    plan["seed"] = 20260910
    return plan


def main() -> None:
    destination = ROOT / "analysis/research_protocol/plans"
    destination.mkdir(parents=True, exist_ok=True)
    for candidate_id, parent_path in PARENTS.items():
        plan = build_plan(candidate_id, parent_path)
        path = destination / f"{plan['experiment_id']}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if governance.digest(existing) != governance.digest(plan):
                raise RuntimeError(f"immutable plan already exists with different content: {path}")
        else:
            path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        registration = governance.register(plan)
        print(json.dumps({"candidate_id": candidate_id, "plan": str(path), "registration": str(registration)}))


if __name__ == "__main__":
    main()
