from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _require_artifact(root: Path, ref: str, label: str) -> Path:
    path = root / ref
    if not path.exists():
        raise SystemExit(f"missing required {label}: {path}")
    return path


def _validate_candidate(root: Path, src: Path, allow_unproven_live: bool) -> dict:
    payload = _read_json(src)
    combo = payload.get("combo")
    if not isinstance(combo, dict):
        raise SystemExit("candidate missing combo payload")

    meta = payload.get("meta") or {}
    deploy_ref = meta.get("deploy_gate_report")
    validation_ref = meta.get("validation_report")
    graduation_ref = meta.get("graduation_report")

    if deploy_ref:
        deploy_gate = _read_json(
            _require_artifact(root, deploy_ref, "deploy gate report")
        )
        if not bool(deploy_gate.get("go_candidate")):
            raise SystemExit(
                "candidate blocked: deploy gate report is not go_candidate"
            )

    if validation_ref:
        validation = _read_json(
            _require_artifact(root, validation_ref, "validation report")
        )
        if validation.get("verdict") != "PASS ✅":
            raise SystemExit(
                f"candidate blocked: validation verdict={validation.get('verdict')}"
            )
    else:
        raise SystemExit("candidate blocked: validation_report missing from meta")

    if graduation_ref:
        graduation = _read_json(
            _require_artifact(root, graduation_ref, "graduation report")
        )
        if not bool(graduation.get("promotion_ready")):
            raise SystemExit("candidate blocked: graduation report not promotion_ready")
    else:
        raise SystemExit("candidate blocked: graduation_report missing from meta")

    if not allow_unproven_live:
        shadow_ref = meta.get("shadow_report")
        parity_ref = meta.get("parity_report")
        replay_ref = meta.get("replay_report")
        if not shadow_ref or not parity_ref or not replay_ref:
            raise SystemExit(
                "candidate blocked: missing live graduation artifacts (shadow/parity/replay)"
            )
        shadow = _read_json(_require_artifact(root, shadow_ref, "shadow report"))
        parity = _read_json(_require_artifact(root, parity_ref, "parity report"))
        replay = _read_json(_require_artifact(root, replay_ref, "replay report"))
        if shadow.get("status") != "PASS":
            raise SystemExit(
                f"candidate blocked: shadow report status={shadow.get('status')}"
            )
        if parity.get("status") != "PASS":
            raise SystemExit(
                f"candidate blocked: parity report status={parity.get('status')}"
            )
        replay_status = str((parity.get("replay") or {}).get("status", "WARN"))
        if replay_status != "PASS":
            raise SystemExit(f"candidate blocked: replay status={replay_status}")
        if replay.get("replayed", 0) < 30 or replay.get("match_rate", 0.0) < 0.90:
            raise SystemExit(
                "candidate blocked: replay report below SOL graduation threshold"
            )

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote candidate strategy to active")
    parser.add_argument("candidate", type=str, help="Path to candidate strategy json")
    parser.add_argument(
        "--allow-unproven-live",
        action="store_true",
        help="Allow promotion before shadow/parity reports exist",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    approved_dir = root / "strategies" / "approved"
    active_dir = root / "strategies" / "active"
    approved_dir.mkdir(parents=True, exist_ok=True)
    active_dir.mkdir(parents=True, exist_ok=True)

    src = Path(args.candidate)
    if not src.exists():
        raise SystemExit(f"candidate not found: {src}")
    payload = _validate_candidate(
        root, src, allow_unproven_live=args.allow_unproven_live
    )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    approved_path = approved_dir / f"strategy_{ts}.json"
    approved_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    promoted_at = datetime.now(timezone.utc).isoformat()
    active_ptr = {
        "active_strategy": str(approved_path.relative_to(root)).replace("\\", "/"),
        "promoted_at": promoted_at,
        "source_candidate": str(src),
    }
    (active_dir / "active.json").write_text(
        json.dumps(active_ptr, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    audit_dir = root / "analysis" / "strategy_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_log = audit_dir / "lifecycle.log"
    with open(audit_log, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "event": "promote",
                    "at": promoted_at,
                    "candidate": str(src),
                    "approved": str(approved_path),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    print(f"[OK] promoted -> {approved_path}")
    print(f"[OK] active pointer -> {active_dir / 'active.json'}")


if __name__ == "__main__":
    main()
