"""Expensive registered-result replays must not run while the receipt-store lock is held.

Every concurrent reader/claimer of the same store (control workers, gates, reports) would otherwise
time out on the 30 s lock while one process replays a trial for minutes.
"""
from tests.test_rule_program_pipeline import rule_plan


def test_sealed_reads_replay_results_outside_the_store_lock(tmp_path, monkeypatch):
    from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner, trial_receipts
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    plan = rule_plan(tmp_path)
    path = gov.register(plan, tmp_path)
    reference = dict(path=path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(path))
    runner.run_registered_trial(tmp_path, reference, "fixed_rules")
    publish_terminal_report(tmp_path, reference)  # seals the store
    registration = runner._canonical_registration(tmp_path, reference)
    directory = trial_receipts._store_directory(tmp_path, registration["plan"]["experiment_id"], create=False)
    lock = trial_receipts._local_lock_for(directory / trial_receipts.LOCK_NAME)
    real = gov.validate_registered_trial_result
    observed = []

    def spy(root, result, receipt, plan):
        observed.append(lock.locked())
        return real(root, result, receipt, plan)

    monkeypatch.setattr(gov, "validate_registered_trial_result", spy)
    receipt = trial_receipts.get_sealed_trial_receipts(tmp_path, registration)["receipts"][0]
    trial_receipts.verify_trial_receipt(tmp_path, registration, receipt)
    assert observed and not any(observed)  # replays ran, and never under the store lock
