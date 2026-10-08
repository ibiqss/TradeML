"""Preserve consumed MC claims when its conditional sampling model is rejected."""
from datetime import datetime,timezone
import json
from pathlib import Path

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner


def abort(root,experiment_id):
    root = Path(root)
    path = root/f"analysis/research_protocol/registrations/{experiment_id}/registration.json"
    reg_ref = dict(path=path.relative_to(root).as_posix(),sha256=gov.file_hash(path))
    registration = runner._canonical_registration(root,reg_ref)
    receipts = list((root/"analysis/research_protocol/trial_results_v2"/experiment_id).glob("*/result.json"))
    if len(receipts) != 1:
        raise ValueError("MC invalidation requires one exact selected receipt")
    result = gov.read(receipts[0])
    base = Path("analysis/research_protocol/financial_portfolio_blocks_v3")/result["receipt_hash"]
    completed,canceled = {},{}
    now = datetime.now(timezone.utc).isoformat()
    for i in range(registration["plan"]["execution"]["monte_carlo_runs"]):
        claim_path = base/f"run_{i:04d}/claim.json"
        if not (root/claim_path).exists():
            continue
        claim = gov.read(root/claim_path)
        if claim["registration"] != reg_ref or claim["run_index"] != i:
            raise ValueError("refuses unrelated portfolio MC claim")
        target = base/f"run_{i:04d}/result.json"
        if (root/target).exists():
            completed[str(i)] = dict(path=target.as_posix(),sha256=gov.file_hash(root/target))
        else:
            canceled[str(i)] = runner._publish_json_artifact(root,target.as_posix(),dict(status="ERROR",run_index=i,
                claim=dict(path=claim_path.as_posix(),sha256=gov.file_hash(root/claim_path)),finished_at=now,
                reason="INTERRUPTED_NON_COMPARABLE_CALENDAR_PHASE: week/hour funding/risk phase must be preserved in the successor protocol"))
    return runner._publish_json_artifact(root,(base/"invalidation.json").as_posix(),dict(registration=reg_ref,
        invalidated_at=now,reason="Unconstrained block offsets change UTC funding and day/week-risk phase; successor locks calendar phase before sampling.",
        status="NON_COMPARABLE",completed_artifacts_preserved=completed,interrupted_claims_consumed=canceled))


if __name__ == "__main__":
    import sys
    print(json.dumps(abort(gov.ROOT,sys.argv[1]),indent=2))
