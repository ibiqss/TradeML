from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    legacy = ROOT / "strategies" / "active.json"
    active_dir = ROOT / "strategies" / "active"
    approved_dir = ROOT / "strategies" / "approved"
    active_dir.mkdir(parents=True, exist_ok=True)
    approved_dir.mkdir(parents=True, exist_ok=True)

    if not legacy.exists():
        print(f"[INFO] legacy file not found: {legacy}")
        return 0

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    approved = approved_dir / f"strategy_migrated_{ts}.json"
    approved.write_text(legacy.read_text(encoding="utf-8"), encoding="utf-8")

    ptr = {
        "active_strategy": str(approved.relative_to(ROOT)).replace("\\", "/"),
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "source_candidate": str(legacy),
        "migration": "legacy_active_json_to_pointer_v1",
    }
    ptr_path = active_dir / "active.json"
    ptr_path.write_text(json.dumps(ptr, indent=2, ensure_ascii=False), encoding="utf-8")

    audit_dir = ROOT / "analysis" / "strategy_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    with open(audit_dir / "lifecycle.log", "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "migration", "at": datetime.now(timezone.utc).isoformat(), "from": str(legacy), "to": str(ptr_path), "approved": str(approved)}, ensure_ascii=False) + "\n")

    print(f"[OK] migrated legacy strategy -> {approved}")
    print(f"[OK] active pointer -> {ptr_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
