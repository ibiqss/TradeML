"""Create a NEW immutable LONG risk experiment; never modify a legacy receipt.

This is configuration/registration orchestration, not a research or fill engine.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from datetime import timedelta

from analysis.pipeline_contracts import canonical_hash, strategy_definition_inputs
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_long_economic_execution import VERSION, REQUIRED_SOURCES
from research.execution.economic_backtrader import PROFILE_SCHEMA


def risk_profile(symbols, evaluation_start, *, strict=False):
    return dict(schema_version=PROFILE_SCHEMA, initial_equity_usdt=200., margin_per_trade_usdt=10.,
        leverage=5., stop_fraction=.02, fee_bps_per_side=5., slippage_bps_per_side=5.,
        cost_reserve_usdt=1., max_total_drawdown_pct=10., max_daily_drawdown_pct=3.,
        max_weekly_drawdown_pct=6., max_gross_exposure_pct=30., max_margin_pct=6.,
        max_maintenance_utilization_pct=50., max_funding_debit_pct=2.,
        exchange_rules_mode="dated_rules_required" if strict else "continuous_quantity_diagnostic_only",
        stop_fill_model="mark_cross_adverse_trade_range_v1", symbol_priority=list(symbols), portfolio_start=evaluation_start)


def build_risk_plan(root, parent, experiment_id, evaluation_start, *, strict=False):
    root = Path(root)
    plan = copy.deepcopy(parent)
    if parent["candidate_id"] != "LONG_FROZEN_CORE_69K":
        raise ValueError("risk migration requires the explicit frozen LONG identity")
    if len(parent.get("trial_specs", [])) != 1:
        raise ValueError("fixed risk migration must not silently discard a trial roster")
    plan.update(experiment_id=experiment_id, candidate_version=VERSION, change_scope=["exit", "risk", "validation"],
        question="Does the frozen LONG survive a separately registered 200-USDT wallet, 10-USDT margin/5x, mark stop and actual funding?",
        hypothesis="Fixed rules and fixed risk parameters execute from raw data, without selecting them on evaluation PnL.",
        falsification="Any source drift, missing raw decisions, inconsistent stop/funding cashflows or wallet ledger rejects execution; unavailable historical market facts block acceptance.")
    plan.pop("walk_forward_schedule", None)
    plan.pop("raw_control_replay", None)
    plan["split"]["evaluation_start"] = evaluation_start
    plan["split"]["train_end"] = (gov.instant(evaluation_start) - timedelta(hours=plan["split"]["purge_bars"] + plan["split"]["embargo_bars"])).isoformat()
    if gov.instant(plan["split"]["holdout_start"]) <= gov.instant(evaluation_start):
        raise ValueError("risk evaluation must begin before its held-out window")
    base = Path("analysis/research_protocol/plans") / experiment_id
    profile = risk_profile(plan["scope"]["symbols"], evaluation_start, strict=strict)
    profile_ref = runner._publish_json_artifact(root, (base / "economic_profile.json").as_posix(), profile)
    blueprint = gov._read_verified_json(root, parent["blueprint"])
    blueprint = {**blueprint, "exit_model": "Original timed exit plus 2% adverse mark stop; entry-bar protection, gap open/adverse intrabar trade range fill.",
        "risk_model": "200 USDT shared wallet; fixed 10 USDT margin at 5x; one total position; actual event-time funding; no assumed dated exchange filters or liquidation proof."}
    blueprint_ref = runner._publish_json_artifact(root, (base / "blueprint.json").as_posix(), blueprint)
    plan["blueprint"] = blueprint_ref
    old_profile_path = parent["execution"].get("profile_artifact", {}).get("path")
    plan["inputs"] = [ref for ref in plan["inputs"] if ref.get("role") != "code" and ref["path"] != old_profile_path]
    plan["inputs"].append({**profile_ref, "role": "execution"})
    for symbol in plan["scope"]["symbols"]:
        if not any(ref.get("input_kind") == "mark_price_1h" and ref.get("symbol") == symbol for ref in plan["inputs"]):
            relative = f"data/futures_context/{symbol}USDT_mark_price_1h.parquet"
            plan["inputs"].append(dict(path=relative, sha256=gov.file_hash(root / relative), role="context",
                symbol=symbol, input_kind="mark_price_1h", timestamp_column="timestamp"))
    for relative in sorted(REQUIRED_SOURCES):
        plan["inputs"].append(dict(path=relative, sha256=gov.file_hash(root / relative), role="code"))
    source_refs = {ref["path"]: {k: ref[k] for k in ("path", "sha256")} for ref in plan["inputs"] if ref["role"] == "code"}
    plan["executable_source_artifacts"] = {"signal": source_refs["research/strategies/long_core.py"], **{
        role: source_refs["research/execution/economic_backtrader.py"] for role in ("entry", "exit", "suppression", "sizing", "risk")}}
    spec = plan["trial_specs"][0]
    spec["parameters"]["economic_profile"] = profile
    spec["parameters"]["execution_contract"]["funding_model"] = "actual_timestamped_events"
    spec["trial_id"] = "fixed_risk_raw_rules"
    plan["seed"] = spec["seed"] = 20261002
    spec["trial_config_hash"] = gov.digest({"parameters": spec["parameters"], "seed": spec["seed"]})
    plan["trial_specs"] = [spec]
    plan["selection"]["parameter_hash"] = gov.digest(spec["parameters"])
    plan["selection"]["max_trials"] = 1
    execution = plan["execution"]
    execution.pop("walk_forward_lifecycle", None)
    execution.update(profile_encoding="registered_economic_profile_v1", profile_artifact=profile_ref,
        profile_hash=gov.digest(profile), profile_id="long_200usdt_10margin_5x_mark_stop_v1",
        funding_model="actual_timestamped_events", return_basis="unlevered_fixed_notional_bps",
        wallet_return_basis="funded_cash_and_mark_equity_usdt",
        initial_equity_usdt=200., monte_carlo_runs=1000, monte_carlo_block_length_bars=168,
        monte_carlo_path_length_bars=int((gov.instant(plan["scope"]["end"]) - gov.instant(evaluation_start)).total_seconds() / 3600),
        monte_carlo_source_window_id="evaluation", monte_carlo_max_drawdown_p95_bps=1000.)
    identity = plan["strategy_identity"]
    identity.update(candidate_version=VERSION, blueprint_hash=gov.digest(blueprint),
        execution_profile_hash=execution["profile_hash"], parameter_hash=plan["selection"]["parameter_hash"],
        executable_sources={role: ref["sha256"] for role, ref in plan["executable_source_artifacts"].items()},
        definition_inputs=strategy_definition_inputs(plan["inputs"]))
    identity.pop("identity_hash", None)
    identity["identity_hash"] = canonical_hash(identity)
    gov.validate_plan(plan, root)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_plan")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--evaluation-start", required=True)
    parser.add_argument("--strict-exchange-rules", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = gov.ROOT
    plan = build_risk_plan(root, gov.read(Path(args.base_plan)), args.experiment_id, args.evaluation_start, strict=args.strict_exchange_rules)
    plan_ref = runner._publish_json_artifact(root, f"analysis/research_protocol/plans/{args.experiment_id}/research_plan.json", plan)
    registration_path = gov.register(plan, root)
    registration_ref = dict(path=registration_path.relative_to(root).as_posix(), sha256=gov.file_hash(registration_path))
    response = dict(plan_artifact=plan_ref, registration=registration_ref)
    if args.execute:
        response["execution"] = runner.run_registered_trial(root, registration_ref, plan["trial_specs"][0]["trial_id"])
    print(json.dumps(response, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
