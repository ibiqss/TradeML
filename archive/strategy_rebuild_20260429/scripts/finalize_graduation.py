from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trading.core.decision_ledger import summarize_runtime_artifacts  # noqa: E402
from analysis.replay_runtime_session import replay_runtime  # noqa: E402


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Finalize live graduation artifacts for a candidate"
    )
    parser.add_argument("candidate", type=str, help="Candidate strategy json path")
    parser.add_argument(
        "--runtime-dir",
        type=str,
        default=str(ROOT / "logs" / "runtime"),
        help="Runtime artifact directory",
    )
    args = parser.parse_args()

    candidate_path = Path(args.candidate)
    if not candidate_path.exists():
        raise SystemExit(f"candidate not found: {candidate_path}")

    payload = _load_json(candidate_path)
    meta = dict(payload.get("meta") or {})
    run_id = meta.get("run_id")
    if not run_id:
        raise SystemExit("candidate missing meta.run_id")

    run_dir = ROOT / "analysis" / "pipeline_runs" / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_runtime_artifacts(Path(args.runtime_dir))
    replay_report = replay_runtime(Path(args.runtime_dir), candidate_path)
    replay_status = (
        "PASS"
        if replay_report.get("replayed", 0) >= 30
        and replay_report.get("match_rate", 0.0) >= 0.90
        else "WARN"
    )

    shadow_report = {
        **summary.get("shadow", {}),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_dir": str(Path(args.runtime_dir)),
    }
    parity_report = {
        **summary.get("parity", {}),
        "replay": {
            "events": replay_report.get("replayed", 0),
            "matches": replay_report.get("matches", 0),
            "divergences": replay_report.get("divergences", 0),
            "match_rate": replay_report.get("match_rate", 0.0),
            "status": replay_status,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_dir": str(Path(args.runtime_dir)),
    }

    shadow_path = run_dir / "shadow_report.json"
    parity_path = run_dir / "parity_report.json"
    replay_path = run_dir / "replay_report.json"
    shadow_path.write_text(
        json.dumps(shadow_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    parity_path.write_text(
        json.dumps(parity_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    replay_path.write_text(
        json.dumps(replay_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    meta["shadow_report"] = str(shadow_path.relative_to(ROOT)).replace("\\", "/")
    meta["parity_report"] = str(parity_path.relative_to(ROOT)).replace("\\", "/")
    meta["replay_report"] = str(replay_path.relative_to(ROOT)).replace("\\", "/")
    meta["promotion_ready"] = bool(
        meta.get("promotion_ready")
        and shadow_report.get("status") == "PASS"
        and parity_report.get("status") == "PASS"
        and replay_status == "PASS"
    )
    payload["meta"] = meta
    candidate_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    graduation_ref = meta.get("graduation_report")
    if graduation_ref:
        graduation_path = ROOT / graduation_ref
        if graduation_path.exists():
            graduation = _load_json(graduation_path)
            graduation["shadow_report"] = meta["shadow_report"]
            graduation["parity_report"] = meta["parity_report"]
            graduation["replay_report"] = meta["replay_report"]
            graduation["promotion_ready"] = meta["promotion_ready"]
            graduation["live_artifacts_status"] = {
                "shadow": shadow_report.get("status"),
                "parity": parity_report.get("status"),
                "replay": replay_status,
            }
            graduation_path.write_text(
                json.dumps(graduation, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    print(f"[OK] shadow report -> {shadow_path}")
    print(f"[OK] parity report -> {parity_path}")
    print(f"[OK] replay report -> {replay_path}")
    print(f"[OK] candidate updated -> {candidate_path}")


if __name__ == "__main__":
    main()
