"""Run the registered raw-signal replays for active candidates.

This command is research-only.  It writes a separate, versioned replay report
and a small manifest for each candidate; it never overwrites the source
research report, creates a strategy bundle, starts shadow, or places orders.
The strategy gate consumes the manifest only when the command completed and
the declared output hash still matches.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.strategy_gate_audit import RAW_REPLAY_ARTIFACTS, REPLAY_COMMANDS, SOURCE_REPORTS  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _output_path(candidate_id: str, output_dir: Path) -> Path:
    return output_dir / f"{candidate_id.lower()}_report.json"


def _manifest_path(candidate_id: str) -> Path:
    return ROOT / RAW_REPLAY_ARTIFACTS[candidate_id]


def _input_signature() -> list[dict[str, Any]]:
    """Record a lightweight immutable signature of the replay input files."""

    records: list[dict[str, Any]] = []
    roots = (ROOT / "data" / "historical", ROOT / "data" / "microstructure", ROOT / "data" / "futures_context")
    symbols = ("BTC", "ETH", "SOL")
    for directory in roots:
        if not directory.is_dir():
            continue
        for symbol in symbols:
            for path in sorted(directory.glob(f"{symbol}*")):
                if path.is_file():
                    records.append({"path": _relative(path), "size": path.stat().st_size, "sha256": _sha256(path)})
    return records


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _trades(payload: dict[str, Any]) -> list[dict[str, Any]]:
    result = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    rows = result.get("trades", []) if isinstance(result, dict) else []
    return [row for row in rows if isinstance(row, dict)]


def _normalized_trade(row: dict[str, Any]) -> tuple[Any, ...]:
    def number(name: str) -> float | None:
        try:
            value = float(row.get(name))
            return round(value, 8)
        except (TypeError, ValueError):
            return None

    return (
        str(row.get("symbol") or "").upper(),
        str(row.get("side") or "").upper(),
        str(row.get("signal_time") or ""),
        str(row.get("entry_time") or ""),
        str(row.get("exit_time") or ""),
        number("entry_price"),
        number("exit_price"),
        number("net_return_bps"),
    )


def _trade_parity(candidate_id: str, generated: dict[str, Any], source_path: Path) -> dict[str, Any]:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    expected = sorted((_normalized_trade(row) for row in _trades(source)))
    actual = sorted((_normalized_trade(row) for row in _trades(generated)))
    mismatches = []
    for index in range(max(len(expected), len(actual))):
        left = expected[index] if index < len(expected) else None
        right = actual[index] if index < len(actual) else None
        if left != right:
            mismatches.append({"index": index, "expected": left, "actual": right})
            if len(mismatches) >= 20:
                break
    passed = len(expected) > 0 and not mismatches and len(expected) == len(actual)
    return {
        "status": "PASS" if passed else "FAIL",
        "source_path": _relative(source_path),
        "source_sha256": _sha256(source_path),
        "expected_trade_count": len(expected),
        "actual_trade_count": len(actual),
        "mismatch_count_capped": len(mismatches),
        "mismatches": mismatches,
    }


def _run_candidate(candidate_id: str, *, output_dir: Path, reference_dir: Path, python: str, freeze_reference: bool) -> dict[str, Any]:
    report_path = _output_path(candidate_id, output_dir)
    manifest_path = _manifest_path(candidate_id)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    command = [python, *shlex.split(REPLAY_COMMANDS[candidate_id]), "--save", str(report_path)]
    started = _now()
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False, env=None)
    finished = _now()
    artifact_hash = _sha256(report_path)
    output_json: dict[str, Any] = {}
    parse_error: str | None = None
    if report_path.is_file():
        try:
            parsed = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                output_json = parsed
            else:
                parse_error = "replay output is not a JSON object"
        except Exception as exc:  # pragma: no cover - malformed runner output
            parse_error = f"{type(exc).__name__}: {exc}"
    historical_parity: dict[str, Any] = {"status": "NOT_RUN"}
    reproducibility: dict[str, Any] = {"status": "NOT_RUN"}
    if output_json and not parse_error:
        try:
            historical_parity = _trade_parity(candidate_id, output_json, ROOT / SOURCE_REPORTS[candidate_id])
        except Exception as exc:
            historical_parity = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
        reference_path = reference_dir / f"{candidate_id.lower()}_reference.json"
        if freeze_reference:
            if reference_path.exists():
                reproducibility = {"status": "ERROR", "reason": "immutable_reference_already_exists", "reference_path": _relative(reference_path)}
            else:
                reference_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(report_path, reference_path)
                reproducibility = {"status": "REFERENCE_CREATED", "reference_path": _relative(reference_path), "reference_sha256": _sha256(reference_path)}
        elif reference_path.is_file():
            try:
                reproducibility = _trade_parity(candidate_id, output_json, reference_path)
            except Exception as exc:
                reproducibility = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
        else:
            reproducibility = {"status": "MISSING_REFERENCE", "reference_path": _relative(reference_path)}
    inputs = _input_signature()
    result_payload = output_json.get("result") if isinstance(output_json.get("result"), dict) else output_json
    spec = result_payload.get("spec") if isinstance(result_payload, dict) and isinstance(result_payload.get("spec"), dict) else {}
    # The archived discovery report is diagnostic provenance, not a mutable
    # golden file: later data/code repairs can legitimately expose drift.  A
    # candidate version is accepted only when a second raw-data run exactly
    # reproduces a deliberately frozen reference from the same input snapshot.
    ok = completed.returncode == 0 and report_path.is_file() and artifact_hash is not None and not parse_error and reproducibility.get("status") == "PASS"
    manifest = {
        "schema_version": "independent_raw_signal_replay_manifest_v1",
        "evidence_kind": "same_implementation_reproducibility",
        "independent_signal_implementation": False,
        "warning": "Matching a replay to its own frozen output does not independently validate signal correctness or alpha.",
        "status": "PASS" if ok else "ERROR",
        "candidate_id": candidate_id,
        "research_only": True,
        "live_promotion": False,
        "started_at": started,
        "finished_at": finished,
        "python": python,
        "command": " ".join(shlex.quote(item) for item in command),
        "artifact_path": _relative(report_path) if report_path.is_file() else None,
        "artifact_sha256": artifact_hash,
        "artifact_size_bytes": report_path.stat().st_size if report_path.is_file() else None,
        "input_signature": inputs,
        "input_snapshot_hash": _canonical_hash(inputs),
        "data_snapshot_id": spec.get("data_snapshot_id"),
        "feature_snapshot_hash": spec.get("context_snapshot_id"),
        "execution_profile_hash": (spec.get("execution_profile") or {}).get("profile_hash") if isinstance(spec.get("execution_profile"), dict) else None,
        "historical_source_parity": historical_parity,
        "reproducibility": reproducibility,
        "return_code": completed.returncode,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
        "parse_error": parse_error,
        "result_status": output_json.get("status") or (output_json.get("result") or {}).get("status"),
        "generated_at": _now(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"candidate_id": candidate_id, "status": manifest["status"], "return_code": completed.returncode, "manifest": _relative(manifest_path), "artifact": manifest["artifact_path"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=tuple(RAW_REPLAY_ARTIFACTS), action="append", help="run only this candidate; repeat for multiple candidates")
    parser.add_argument("--output-dir", default="analysis/reports/independent_signal_replays")
    parser.add_argument("--reference-dir", default="analysis/reports/independent_signal_replays/references")
    parser.add_argument("--freeze-reference", action="store_true", help="create the immutable reference for a new candidate version; fails if it already exists")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="validate dependencies and print commands without running them")
    args = parser.parse_args()
    selected = args.candidate or list(RAW_REPLAY_ARTIFACTS)
    # Raw-signal reconstruction depends on the research model only.  Importing
    # VectorBT and Backtrader here made this command wait on unrelated fill-
    # parity engines before it could even print a dry-run.  Those engines have
    # their own gate; keep this runner scoped to the dependency it executes.
    missing: list[str] = []
    try:
        importlib.import_module("sklearn")
    except Exception:
        missing.append("scikit_learn")
    if missing:
        print(json.dumps({"status": "BLOCKED_DEPENDENCY", "missing": missing, "install_hint": "python -m pip install scikit-learn", "candidates": selected}, ensure_ascii=False))
        return 2
    if args.dry_run:
        for candidate_id in selected:
            print(f"{candidate_id}: {REPLAY_COMMANDS[candidate_id]} --save {_output_path(candidate_id, ROOT / args.output_dir)}")
        return 0
    output_dir = (ROOT / args.output_dir).resolve()
    reference_dir = (ROOT / args.reference_dir).resolve()
    results = [_run_candidate(candidate_id, output_dir=output_dir, reference_dir=reference_dir, python=args.python, freeze_reference=args.freeze_reference) for candidate_id in selected]
    if args.freeze_reference:
        created = all((ROOT / RAW_REPLAY_ARTIFACTS[item["candidate_id"]]).is_file() for item in results)
        print(json.dumps({"status": "REFERENCES_CREATED" if created else "ERROR", "results": results}, ensure_ascii=False))
        return 0 if created else 1
    print(json.dumps({"status": "PASS" if all(item["status"] == "PASS" for item in results) else "ERROR", "results": results}, ensure_ascii=False))
    return 0 if all(item["status"] == "PASS" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
