"""Bind a complete v2 plan to the maintained declarative execution capability.

Does not register, run, search, reseal, modify old identities, or promote.
"""
import copy
from pathlib import Path

from analysis.strategy_factory import research_governance as gov
from analysis.pipeline_contracts import StrategyIdentity, strategy_definition_inputs
from research.execution.rule_execution import CORE_SOURCES, required_rule_sources, engine_config, validate_rule_plan, study_signal_end
from research.strategies.rule_program import ADAPTER, VERSION, adapter_version, validate_program
from research.execution.economic_backtrader import RELEASE_PROFILE_SCHEMAS


def bind_rule_plan(plan, project_root, program_artifact, profile_artifact, *, trial_id="fixed_rules"):
    root = Path(project_root).resolve(strict=True)
    result = copy.deepcopy(plan)
    if (root / gov.STORE / str(result["experiment_id"]) / "registration.json").exists():
        raise ValueError("immutable experiment already exists; use a new experiment/version")
    program = gov._read_verified_json(root, program_artifact)
    profile = gov._read_verified_json(root, profile_artifact)
    validate_program(program)
    released = profile.get("schema_version") in RELEASE_PROFILE_SCHEMAS
    # Governance's compatibility imports are part of the captured closure,
    # not alternate signal producers. The new adapter never invokes old rules.
    from analysis.strategy_factory.registered_long_economic_execution import REQUIRED_SOURCES
    paths = REQUIRED_SOURCES | required_rule_sources(program) | {"research/validation/rule_reference.py"}
    if profile.get("stop_fill_model") == "mark_cross_first_5m_close_diagnostic_v1":
        paths = paths | {"research/execution/subbar_stops.py"}
    if "research_feasibility" in result or "mechanism" in result["change_scope"]:
        from research.validation.research_feasibility import SOURCE, STATISTICS_SOURCE
        paths = paths | {SOURCE, STATISTICS_SOURCE}
    # A preregistered portfolio test (blueprint) or its power plan binds its own computation source.
    blueprint = gov._read_verified_json(root, result["blueprint"])
    if "portfolio_hypothesis" in blueprint or (result.get("research_feasibility") or {}).get("method") == "portfolio_daily_sharpe_power_v1":
        from research.validation.portfolio_hypothesis import SOURCE as PORTFOLIO_SOURCE
        paths = paths | {PORTFOLIO_SOURCE}
    codes = [dict(path=path, sha256=gov.file_hash(root / path), role="code") for path in sorted(paths)]
    result["inputs"] = [ref for ref in result["inputs"] if ref.get("role") != "code"
        and ref.get("input_kind") not in {"strategy_program", "long_signal_source", "long_exit_gates", "short_signal_source"}
        and ref.get("path") not in {program_artifact["path"], profile_artifact["path"]}]
    result["inputs"] += codes + [dict(program_artifact, role="execution", input_kind="strategy_program"), dict(profile_artifact, role="execution")]
    from research.strategies.rule_program import LIFECYCLE_SCHEMAS
    max_horizon = program["exit"]["horizon_bars"]
    if program["schema_version"] in LIFECYCLE_SCHEMAS:
        from research.strategies.rule_lifecycle_contract import maximum_horizon
        max_horizon = maximum_horizon(program)
    result["execution"].update(adapter=ADAPTER, adapter_version=adapter_version(program, released),
        profile_encoding=profile["schema_version"] if released else "registered_rule_economic_profile_v1",
        program_artifact=dict(program_artifact), profile_artifact=dict(profile_artifact), profile_hash=gov.digest(profile),
        entry_latency_bars=program["entry"]["latency_bars"],
        max_label_horizon_bars=max_horizon + program["entry"]["latency_bars"] + int(program["entry"]["max_receipt_delay_seconds"] > 0),
        funding_model="actual_timestamped_events")
    result["execution"]["cohort_policy"] = "continuous_wallet_signal_cohorts_v1"
    time_policy = copy.deepcopy(result.get("input_time_policy", {}))
    if time_policy.get("naive_timezone") not in (None, "UTC"):
        raise ValueError("CAPABILITY_REQUIRED: only explicitly declared historical UTC compatibility is supported")
    time_policy["decision_clock_policy"] = "observed_receipt_next_open_v1"
    result["input_time_policy"] = time_policy
    roles = {"signal": "research/strategies/rule_program.py", **{key: "research/execution/economic_backtrader.py"
        for key in ("entry", "exit", "suppression", "sizing", "risk")}}
    sources = {role: {"path": path, "sha256": gov.file_hash(root / path)} for role, path in roles.items()}
    result["executable_source_artifacts"] = sources
    from research.execution.rule_release import parameters as build_parameters, RUNTIME_SOURCES
    from research.execution.rule_execution import LIFECYCLE_SOURCES
    parameters = build_parameters(program, profile, engine_config(program, profile,
        portfolio_wallet_policy=result["execution"].get("portfolio_wallet_policy")), program_artifact, sources, result["scope"]["start"],
        runtime_sources={ref["path"]:ref["sha256"] for ref in codes if ref["path"] in RUNTIME_SOURCES},
        forward_policy=result["execution"].get("forward_observation_policy"),
        lifecycle_sources={ref["path"]:ref["sha256"] for ref in codes if ref["path"] in LIFECYCLE_SOURCES})
    result["selection"].update(parameter_hash=gov.digest(parameters), max_trials=1)
    result["trial_specs"] = [dict(trial_id=trial_id, parameters=parameters, seed=result["seed"],
        trial_config_hash=gov.digest(dict(parameters=parameters, seed=result["seed"])))]
    result["strategy_identity"] = StrategyIdentity(candidate_id=result["candidate_id"], candidate_version=result["candidate_version"],
        blueprint_hash=gov.digest(gov._read_verified_json(root, result["blueprint"])), execution_profile_hash=gov.digest(profile),
        parameter_hash=gov.digest(parameters), executable_sources={role: ref["sha256"] for role, ref in sources.items()},
        definition_inputs=strategy_definition_inputs(result["inputs"])).to_dict()
    gov.validate_plan(result, root)
    return result


def preflight(plan, root):
    """Control-plane validation; never load market tables/fit before a claim."""
    gov.validate_plan(plan, Path(root))
    validate_rule_plan(plan, Path(root))
    from research.validation.research_feasibility import assess
    feasibility = assess(plan, Path(root))
    return dict(status="RULE_CAPABILITY_VALID", adapter=ADAPTER, candidate_id=plan["candidate_id"],
        identity_hash=plan["strategy_identity"]["identity_hash"], shadow_allowed=False, live_allowed=False,
        execution_ready=True, admission_ready=False, content_validating_gate_adapters=True,
        research_feasibility=feasibility, alpha_search_ready=feasibility["status"] == "FEASIBLE_ASSUMPTIONS",
        funded_runtime_contract="HASH_EXACT_REGISTERED" if plan["execution"]["profile_encoding"] in RELEASE_PROFILE_SCHEMAS else "DIAGNOSTIC_ONLY",
        conditional_funded_runtime_replay=plan["execution"]["profile_encoding"] in RELEASE_PROFILE_SCHEMAS,
        exchange_fill_execution_capability="OBSERVED_BOOK_CONDITIONAL_REPLAY" if
            gov._read_verified_json(Path(root), plan["execution"]["profile_artifact"])["stop_fill_model"] == "observed_depth_mark_events_v1"
            else ("DELAYED_5M_MARK_TRADE_DIAGNOSTIC_ONLY" if
                gov._read_verified_json(Path(root), plan["execution"]["profile_artifact"])["stop_fill_model"] == "mark_cross_first_5m_close_diagnostic_v1"
                else "HOURLY_ADVERSE_RANGE_DIAGNOSTIC_ONLY"),
        portfolio_wallet_policy=plan["execution"].get("portfolio_wallet_policy", "versioned_profile"),
        study_signal_end=study_signal_end(plan).isoformat() if study_signal_end(plan) is not None else None,
        terminal_lifecycle_policy="preregistered_signal_cutoff_with_runoff" if study_signal_end(plan) is not None else "unfinished_positions_remain_non_comparable",
        prerequisites_after_claim=["raw_continuity_and_receipt_clock", "funding_schedule_completeness",
            "separate_signal_oracle", "registered_forward_random_timing_stress_mc_runs",
            "intrabar_quotes_depth_capacity_and_historical_liquidation_facts"],
        reason="Static capability is valid, not a scientific PASS or shadow permission.")


def lock_rule_controls(plan, root, *, random_runs=1000, monte_carlo_runs=1000, controls_version=2,
                       batch_runs=30, bootstrap_runs=10000, mean_block_days=7):
    """Add the fixed validation roster before registration, never amend it.

    controls_version 3 (docs/PIPELINE_SPEED_ARCHITECTURE_20261011.md): sequential random null
    (``random_runs`` is the cap) and a daily-MTM risk bootstrap instead of price-path Monte Carlo.
    """
    from research.validation.rule_controls import protocol, protocol_v3, SOURCE, BLOCK_SOURCE
    from research.validation import rule_controls_v3 as v3
    if controls_version not in (2, 3):
        raise ValueError("controls_version must be 2 or 3")
    root = Path(root).resolve(strict=True)
    if (root / gov.STORE / plan["experiment_id"] / "registration.json").exists():
        raise ValueError("cannot append controls to an immutable registration")
    result = copy.deepcopy(plan)
    result["rule_gate_protocol"] = (protocol(result, random_runs=random_runs, monte_carlo_runs=monte_carlo_runs) if controls_version == 2 else
        protocol_v3(result, random_runs=random_runs, batch_runs=batch_runs, bootstrap_runs=bootstrap_runs, mean_block_days=mean_block_days))
    extra = (v3.SOURCE, "research/validation/portfolio_hypothesis.py") if controls_version == 3 else ()
    for relative in (SOURCE, BLOCK_SOURCE, "research/validation/context_blocks.py", "research/validation/economic_assessment.py",
                     "analysis/strategy_factory/registered_control_replay.py", *extra):
        if not any(ref.get("role") == "code" and ref["path"] == relative for ref in result["inputs"]):
            result["inputs"].append(dict(path=relative, sha256=gov.file_hash(root / relative), role="code"))
    gov.validate_plan(result, root)
    return result
