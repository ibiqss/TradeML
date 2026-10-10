"""Run one registered rule trial's whole evidence chain in a single process.

execute -> terminal report -> independent signal -> (controls) -> gates
-> (blueprint portfolio test). Every step is the existing governed entry point
with its own validation; running them in one process only lets the existing
in-process verified-replay cache (rehash-on-hit, ``_VERIFIED_REPLAYS``) serve
the identical raw re-execution each validation step would otherwise repeat.
It adds no authority, skips no check and never registers, seals or promotes.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from analysis.strategy_factory import research_governance as gov


def run_chain(root: str | Path, registration_ref: dict[str, str], trial_id: str, *,
              controls: bool = False, workers: int = 1) -> dict[str, Any]:
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.rule_evidence import publish as publish_independent
    from research.validation.rule_gates import publish as publish_gates
    root = Path(root).resolve(strict=True)
    if type(controls) is not bool or type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("rule-chain controls must be boolean and workers an integer in 1..16")
    timings, started = {}, time.time()

    def step(name, fn):
        begin = time.time()
        value = fn()
        timings[name] = round(time.time() - begin, 1)
        return value

    executed = step("execute", lambda: runner.run_registered_trial(root, registration_ref, trial_id))
    report = step("report", lambda: publish_terminal_report(root, registration_ref))
    independent = step("independent_signal", lambda: publish_independent(root, report["report_artifact"]))
    parent = independent["report_artifact"]
    controls_ref = None
    if controls:
        from research.validation.rule_controls import execute as run_controls
        controls_ref = step("controls", lambda: run_controls(root, parent, workers=workers))
    gated = step("gates", lambda: publish_gates(root, parent, controls_ref=controls_ref, workers=workers))
    portfolio = None
    registration = runner._canonical_registration(root, registration_ref)
    blueprint = gov._read_verified_json(root, registration["plan"]["blueprint"])
    if "portfolio_hypothesis" in blueprint:
        from research.validation.portfolio_hypothesis import publish as publish_portfolio
        portfolio = step("portfolio_test", lambda: publish_portfolio(root, gated["report_artifact"]))
    return dict(schema_version="rule_evidence_chain_v1", trial_status=executed["outcome"]["status"] if "outcome" in executed else executed.get("status"),
                result_artifact=executed.get("result_artifact"), terminal_report=report["report_artifact"],
                independent_signal=dict(status=independent.get("status"), report=parent), controls_artifact=controls_ref,
                gates=dict(report=gated["report_artifact"], validation=gated["validation"].get("status"),
                           checks={name: value["status"] for name, value in gated["checks"].items()}),
                portfolio_test=portfolio, timings_seconds=dict(timings, total=round(time.time() - started, 1)),
                shadow_allowed=False, live_allowed=False)
