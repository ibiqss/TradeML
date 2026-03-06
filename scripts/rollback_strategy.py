from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Rollback active strategy pointer")
    parser.add_argument("approved", type=str, help="Path to approved strategy json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    active_dir = root / "strategies" / "active"
    active_dir.mkdir(parents=True, exist_ok=True)

    target = Path(args.approved)
    if not target.exists():
        raise SystemExit(f"approved strategy not found: {target}")

    rolled_back_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "active_strategy": str(target.relative_to(root)).replace("\\", "/"),
        "rolled_back_at": rolled_back_at,
    }

    (active_dir / "active.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    audit_dir = root / "analysis" / "strategy_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_log = audit_dir / "lifecycle.log"
    with open(audit_log, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "event": "rollback",
            "at": rolled_back_at,
            "approved": str(target),
        }, ensure_ascii=False) + "\n")

    print(f"[OK] rollback pointer -> {active_dir / 'active.json'}")


if __name__ == "__main__":
    main()
