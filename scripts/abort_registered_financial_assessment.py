"""Record cancellation/invalidation without deleting or rewriting trial evidence."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner


def abort(root, registration_path, reason):
    root = Path(root).resolve(strict=True)
    registration_path = Path(registration_path)
    registration = runner._canonical_registration(root, dict(path=registration_path.as_posix(), sha256=gov.file_hash(root/registration_path)))
    base = Path("analysis/research_protocol/financial_validation_replays_v2") / registration["registration_hash"]
    completed, canceled = {}, {}
    now = datetime.now(timezone.utc).isoformat()
    for case in registration["plan"]["financial_validation_schedule"]["cases"]:
        claim_path = base / case["case_id"] / "claim.json"
        if not (root/claim_path).exists():
            continue
        claim = gov.read(root/claim_path)
        if claim["case"] != case or claim["binding"]["registration_hash"] != registration["registration_hash"]:
            raise ValueError("cancel refuses an unrelated case claim")
        result_path = base / case["case_id"] / "result.json"
        if (root/result_path).exists():
            completed[case["case_id"]] = dict(path=result_path.as_posix(), sha256=gov.file_hash(root/result_path))
            continue
        payload = dict(status="ERROR", binding=claim["binding"], case=case,
            claim=dict(path=claim_path.as_posix(), sha256=gov.file_hash(root/claim_path)),
            started_at=claim["claimed_at"], finished_at=now,
            reason="INTERRUPTED_INVALID_EXECUTION_MODEL: " + reason)
        canceled[case["case_id"]] = runner._publish_json_artifact(root, result_path.as_posix(), payload)
    value = dict(schema_version="financial_assessment_invalidation_v1", registration_hash=registration["registration_hash"],
        invalidated_at=now, reason=reason, scientific_status="INVALID_EXECUTION_MODEL",
        completed_artifacts_preserved_but_not_authoritative=completed, interrupted_claims_consumed=canceled,
        retry_requires_new_strategy_version_and_registration=True)
    return runner._publish_json_artifact(root, (base/"invalidation.json").as_posix(), value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    print(json.dumps(abort(gov.ROOT, args.registration, args.reason), indent=2))
