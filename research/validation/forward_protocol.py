"""Preregistered forward lockbox: binds a later forward registration to its source.

The source registration pins a ``preregistered_forward_lockbox_v1`` document as
a catalog input BEFORE any forward data exists. When the data has arrived, a
new forward registration is bound to the identical program, profile and code
bytes, and its blueprint's portfolio test covers exactly the checkpoint window
derived from the source registration time. Nothing here runs a backtest,
registers, or admits shadow/live.
"""
import pandas as pd

SCHEMA = "preregistered_forward_lockbox_v1"
SOURCE = "research/validation/forward_protocol.py"
FIELDS = {"schema_version", "source_experiment_id", "start_rule", "checkpoints", "data_policy"}
START_RULE = "first_full_utc_day_after_source_registration"
CHECKPOINT_FIELDS = {"checkpoint_id", "days", "role", "rule"}
ROLES = {"early_stop", "decision"}


def validate_protocol(protocol):
    if not isinstance(protocol, dict) or set(protocol) != FIELDS or protocol["schema_version"] != SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: exact preregistered_forward_lockbox_v1 document required")
    if not isinstance(protocol["source_experiment_id"], str) or not protocol["source_experiment_id"]:
        raise ValueError("forward protocol names its source experiment")
    if protocol["start_rule"] != START_RULE:
        raise ValueError("unsupported forward start rule")
    if not isinstance(protocol["data_policy"], str) or not protocol["data_policy"].strip():
        raise ValueError("forward data policy must be stated")
    checkpoints = protocol["checkpoints"]
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("forward checkpoints required")
    ids, last = set(), 0
    for point in checkpoints:
        if not isinstance(point, dict) or set(point) != CHECKPOINT_FIELDS:
            raise ValueError("checkpoint requires checkpoint_id/days/role/rule")
        if not isinstance(point["checkpoint_id"], str) or not point["checkpoint_id"] or point["checkpoint_id"] in ids:
            raise ValueError("unique checkpoint IDs required")
        if type(point["days"]) is not int or not last < point["days"] <= 3660:
            raise ValueError("checkpoint days must increase")
        if point["role"] not in ROLES or not isinstance(point["rule"], str) or not point["rule"].strip():
            raise ValueError("checkpoint role/rule required")
        ids.add(point["checkpoint_id"])
        last = point["days"]
    if checkpoints[-1]["role"] != "decision" or sum(p["role"] == "decision" for p in checkpoints) != 1:
        raise ValueError("exactly one final decision checkpoint required")
    return protocol


def checkpoint_window(protocol, registered_at, checkpoint_id):
    """[start, end) of a checkpoint, fixed by the source registration time alone."""
    stamp = pd.Timestamp(registered_at)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("source registration time must be explicit UTC")
    start = stamp.tz_convert("UTC").floor("D") + pd.Timedelta(days=1)
    point = next((p for p in protocol["checkpoints"] if p["checkpoint_id"] == checkpoint_id), None)
    if point is None:
        raise ValueError("unknown forward checkpoint")
    return start, start + pd.Timedelta(days=point["days"])


def _codes(plan):
    return {ref["path"]: ref["sha256"] for ref in plan["inputs"] if ref.get("role") == "code"}


def verify_forward_plan(root, forward_plan, source_registration_ref, checkpoint_id):
    """Fail closed unless the forward plan is the source strategy on the checkpoint window."""
    from analysis.strategy_factory import research_governance as gov
    source = gov._read_verified_json(root, source_registration_ref)
    if source.get("schema_version") != "research_registration_v2" or source.get("plan_hash") != gov.digest(source["plan"]):
        raise ValueError("authentic source registration required")
    plan = source["plan"]
    documents = [gov._read_verified_json(root, ref) for ref in plan["inputs"] if ref.get("role") == "catalog"]
    protocols = [doc for doc in documents if isinstance(doc, dict) and doc.get("schema_version") == SCHEMA]
    if len(protocols) != 1:
        raise ValueError("source registration must pin exactly one forward protocol")
    protocol = validate_protocol(protocols[0])
    if protocol["source_experiment_id"] != plan["experiment_id"]:
        raise ValueError("forward protocol belongs to another experiment")
    if forward_plan["experiment_id"] == plan["experiment_id"]:
        raise ValueError("a forward checkpoint is a new registration")
    for key in ("program_artifact", "profile_artifact", "profile_hash"):
        if forward_plan["execution"].get(key) != plan["execution"].get(key):
            raise ValueError(f"forward plan changed the registered {key}")
    # The blueprint hash differs by the checkpoint window; its strategy fields are compared below.
    for key in ("candidate_id", "candidate_version", "execution_profile_hash", "executable_sources", "definition_inputs"):
        if forward_plan["strategy_identity"].get(key) != plan["strategy_identity"].get(key):
            raise ValueError(f"forward identity differs in {key}")
    source_codes, forward_codes = _codes(plan), _codes(forward_plan)
    drift = sorted(path for path, digest in source_codes.items() if forward_codes.get(path) != digest)
    if drift:
        raise ValueError("forward plan code differs from the source registration: " + ", ".join(drift))
    source_blueprint = gov._read_verified_json(root, plan["blueprint"])
    forward_blueprint = gov._read_verified_json(root, forward_plan["blueprint"])
    if {k: v for k, v in forward_blueprint.items() if k != "portfolio_hypothesis"} != {k: v for k, v in source_blueprint.items() if k != "portfolio_hypothesis"}:
        raise ValueError("forward blueprint may change only the portfolio test window")
    start, end = checkpoint_window(protocol, source["registered_at"], checkpoint_id)
    spec = forward_blueprint.get("portfolio_hypothesis") or {}
    expected = [dict(period_id=checkpoint_id, start=start.isoformat(), end=end.isoformat(), previously_seen=False)]
    if [{k: (pd.Timestamp(v).isoformat() if k in ("start", "end") else v) for k, v in p.items()} for p in spec.get("periods", [])] != expected:
        raise ValueError("forward portfolio test must cover exactly the preregistered checkpoint window")
    source_spec = source_blueprint.get("portfolio_hypothesis") or {}
    if {k: spec.get(k) for k in ("schema_version", "alpha", "decision_rule")} != {k: source_spec.get(k) for k in ("schema_version", "alpha", "decision_rule")}:
        raise ValueError("forward portfolio test must keep the source rule and alpha")
    scope_end = pd.Timestamp(forward_plan["scope"]["end"])
    horizon = forward_plan["execution"]["max_label_horizon_bars"]
    if scope_end < end + pd.Timedelta(hours=horizon + 1):
        raise ValueError("forward scope must leave lifecycle runoff after the checkpoint window")
    if pd.Timestamp(forward_plan["split"]["evaluation_start"]) > start:
        raise ValueError("forward evaluation must include the whole checkpoint window")
    return dict(status="FORWARD_BINDING_VALID", checkpoint_id=checkpoint_id, start=start.isoformat(), end=end.isoformat(),
                source_experiment_id=plan["experiment_id"], compared_code_files=len(source_codes),
                shadow_allowed=False, live_allowed=False)
