from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote candidate strategy to active")
    parser.add_argument("candidate", type=str, help="Path to candidate strategy json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    approved_dir = root / "strategies" / "approved"
    active_dir = root / "strategies" / "active"
    approved_dir.mkdir(parents=True, exist_ok=True)
    active_dir.mkdir(parents=True, exist_ok=True)

    src = Path(args.candidate)
    if not src.exists():
        raise SystemExit(f"candidate not found: {src}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    approved_path = approved_dir / f"strategy_{ts}.json"
    approved_path.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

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
        f.write(json.dumps({
            "event": "promote",
            "at": promoted_at,
            "candidate": str(src),
            "approved": str(approved_path),
        }, ensure_ascii=False) + "\n")

    print(f"[OK] promoted -> {approved_path}")
    print(f"[OK] active pointer -> {active_dir / 'active.json'}")


if __name__ == "__main__":
    main()
