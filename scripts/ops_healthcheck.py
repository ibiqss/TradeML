from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_exists(path: Path, label: str, errors: list[str]) -> None:
    if not path.exists():
        errors.append(f"missing: {label} -> {path}")


def main() -> int:
    errors: list[str] = []
    warns: list[str] = []

    required_paths = [
        (ROOT / "analysis" / "strategy_factory" / "research_orchestrator.py", "research-to-shadow orchestrator"),
        (ROOT / "live_trading" / "core" / "bot.py", "live bot core"),
        (ROOT / "live_trading" / "core" / "shadow_bundle.py", "shadow bundle loader"),
        (ROOT / "config" / "settings.yaml", "runtime settings"),
        (ROOT / "config" / "risk.yaml", "risk config"),
        (ROOT / "config" / "pipeline_freeze.json", "pipeline safety manifest"),
        (ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json", "shadow candidate registry"),
        (ROOT / "analysis" / "runs", "immutable research runs dir"),
        (ROOT / "analysis" / "runs" / "latest_shadow_bundle.json", "latest shadow bundle pointer"),
    ]

    for p, label in required_paths:
        check_exists(p, label, errors)

    registry_path = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
    if registry_path.exists():
        try:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from live_trading.core.shadow_bundle import load_shadow_bundle, validate_shadow_registry

            entries = validate_shadow_registry(registry_path)
            if len(entries) != 4:
                errors.append(f"shadow registry must contain four sleeves, got {len(entries)}")
            if any(item["bundle"].get("live_execution_enabled") is not False for item in entries):
                errors.append("shadow registry contains a live-enabled bundle")
            else:
                print(f"[INFO] validated {len(entries)} immutable shadow bundles")
            for item in entries:
                for warning in item["bundle"].get("lineage_warnings", []) or []:
                    warns.append(f"{item['registry'].get('candidate_id')}: {warning}")
            pointer = ROOT / "analysis" / "runs" / "latest_shadow_bundle.json"
            load_shadow_bundle(pointer, require_unfrozen=False, verify_manifest=True)
            print("[INFO] validated latest shadow bundle pointer")
        except Exception as exc:
            errors.append(f"shadow registry/bundle validation failed: {exc}")

    freeze_path = ROOT / "config" / "pipeline_freeze.json"
    if freeze_path.exists():
        try:
            freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
            if not isinstance(freeze, dict) or freeze.get("allow_live_orders") is not False:
                errors.append("pipeline safety manifest does not explicitly disable live orders")
            if freeze.get("allow_new_shadow_signals") is not True:
                warns.append("new shadow signals are currently frozen")
        except Exception as exc:
            errors.append(f"pipeline safety manifest unreadable: {exc}")

    run_root = ROOT / "analysis" / "runs"
    if run_root.exists():
        latest_runs = [p for p in run_root.iterdir() if p.is_dir()]
        if not latest_runs:
            warns.append("no immutable research run directories found under analysis/runs")

    temp_files = list(ROOT.glob("tmp_*.*"))
    if temp_files:
        warns.append(
            "temporary files present: " + ", ".join(p.name for p in temp_files[:5])
        )

    optimized = list((ROOT / "analysis").glob("strategy_optimized*.json"))
    if optimized:
        warns.append(
            "generated optimized strategy snapshots present under analysis/: "
            + ", ".join(p.name for p in optimized[:5])
        )

    if errors:
        print("[FAIL] ops healthcheck")
        for e in errors:
            print(f"  - {e}")
        if warns:
            print("[WARN]")
            for w in warns:
                print(f"  - {w}")
        return 1

    print("[OK] ops healthcheck")
    if warns:
        print("[WARN]")
        for w in warns:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
